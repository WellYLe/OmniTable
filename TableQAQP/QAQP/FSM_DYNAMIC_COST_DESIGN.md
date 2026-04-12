# FSM Router 动态成本计算设计文档

## 改进概述

### 旧设计的问题
```python
# 硬编码的静态成本
OPERATOR_TOKEN_COST = {
    "NL2SQL": 800,  # 拍脑袋的数字
    "AQP-SUM": 50,  # 没有依据
}
```

### 新设计的优势
```python
# 动态计算成本
cost = _estimate_token_cost(operator, query, table_info)
# 考虑：问题长度、表大小、列数、算子类型
```

---

## 1. 动态成本计算

### 1.1 LLM 算子成本公式

```python
cost = (2 * BASE_LLM_COST + question_overhead + table_overhead) * complexity_multiplier
```

#### 参数说明

| 参数 | 计算方式 | 示例 |
|------|---------|------|
| `BASE_LLM_COST` | 400 tokens/call（经验值） | 固定 |
| `question_overhead` | `len(question) / 4` | 100 字问题 → 25 tokens |
| `table_overhead` | `col_count * 20` | 10 列 → 200 tokens |
| `complexity_multiplier` | NL2Code: 1.25, NL2SQL: 1.0 | Python 更复杂 |

#### 实际案例

**短问题 + 小表**
```python
问题："What is the average price?"  # 27 chars
表：5 列，1000 行

cost = (2 * 400 + 27/4 + 5*20) * 1.0
     = (800 + 6.75 + 100) * 1.0
     = 907 tokens
```

**长问题 + 大表**
```python
问题："Calculate the total revenue for products sold in Q1 2024 where category is Electronics and price > 100"  # 110 chars
表：20 列，100 万行

cost = (2 * 400 + 110/4 + 20*20) * 1.0
     = (800 + 27.5 + 400) * 1.0
     = 1227 tokens
```

### 1.2 AQP 算子成本

```python
# AQP 成本与采样大小相关，与全表大小无关
"AQP-SUM/AVG/COUNT": 50 tokens  # O(sample_size)
"AQP-BOOTSTRAP": 80 tokens      # O(sample_size * resample_num)
```

**为什么固定？**
- AQP 只在采样数据上计算（通常 10% 采样）
- 无 LLM 调用，成本主要是 prompt overhead
- 采样大小固定 → 成本固定

---

## 2. 问题类型检测

### 2.1 检测逻辑

```python
def _detect_question_type(query):
    if 'sum' or 'average' or 'count' in query:
        return 'aggregation'  # 聚合类
    elif 'where' or 'which' or 'find' in query:
        return 'filter'       # 过滤类
    elif 'join' or 'combine' in query:
        return 'join'         # 连接类
    elif 'group by' or 'order by' in query:
        return 'complex'      # 复杂类
    else:
        return 'unknown'
```

### 2.2 问题类型示例

| 类型 | 示例问题 | 最佳算子 |
|------|---------|---------|
| **aggregation** | "What is the average salary?" | AQP-AVG |
| **aggregation** | "How many flights were delayed?" | AQP-COUNT |
| **aggregation** | "Total revenue in 2024?" | AQP-SUM |
| **filter** | "Which employees earn > 100k?" | NL2SQL |
| **filter** | "Find all products in Electronics" | NL2SQL |
| **join** | "Combine orders and customers" | NL2SQL |
| **complex** | "Top 10 by revenue, grouped by region" | NL2Code |

---

## 3. 问题类型感知的信息增益

### 3.1 增益调整规则

```python
# 聚合类问题：AQP 优先
if question_type == 'aggregation':
    if operator.startswith('AQP-'):
        gain *= 1.5  # AQP 增益提升 50%
    elif operator in ('NL2SQL', 'NL2Code'):
        gain *= 0.7  # LLM 增益降低 30%

# 过滤类问题：SQL 优先
elif question_type == 'filter':
    if operator == 'NL2SQL':
        gain *= 1.3  # SQL 增益提升 30%
    elif operator.startswith('AQP-'):
        gain *= 0.6  # AQP 增益降低 40%

# 连接类问题：必须用 SQL
elif question_type == 'join':
    if operator in ('NL2SQL', 'NL2Code'):
        gain *= 1.4  # SQL/Code 增益提升 40%
    elif operator.startswith('AQP-'):
        gain *= 0.3  # AQP 几乎不可用

# 复杂类问题：Python 优先
elif question_type == 'complex':
    if operator == 'NL2Code':
        gain *= 1.3  # Python 增益提升 30%
    elif operator.startswith('AQP-'):
        gain *= 0.5  # AQP 能力有限
```

### 3.2 实际效果对比

#### 案例 1：聚合问题

**问题**："What is the average delay time?"

**旧设计（静态）**
```
HYPOTHESIS 状态候选算子：
- NL2SQL: score = 0.7 / (1.0*800 + 0.5*800) = 0.000583
- AQP-AVG: score = 0.8 / (1.0*50 + 0.5*50) = 0.0107
→ 选择 AQP-AVG ✓（正确）
```

**新设计（动态）**
```
检测到 question_type = 'aggregation'
HYPOTHESIS 状态候选算子：
- NL2SQL: gain = 0.7 * 0.7 = 0.49, cost = 907
  score = 0.49 / (1.0*907 + 0.5*907) = 0.00036
- AQP-AVG: gain = 0.8 * 1.5 = 1.2 → clamp to 1.0, cost = 50
  score = 1.0 / (1.0*50 + 0.5*50) = 0.0133
→ 选择 AQP-AVG ✓（更强的偏好）
```

#### 案例 2：过滤问题

**问题**："Which flights departed from SFO?"

**旧设计（静态）**
```
HYPOTHESIS 状态候选算子：
- NL2SQL: score = 0.7 / 1200 = 0.000583
- AQP-AVG: score = 0.8 / 75 = 0.0107
→ 选择 AQP-AVG ✗（错误！AQP 不擅长过滤）
```

**新设计（动态）**
```
检测到 question_type = 'filter'
HYPOTHESIS 状态候选算子：
- NL2SQL: gain = 0.7 * 1.3 = 0.91, cost = 950
  score = 0.91 / 1425 = 0.000638
- AQP-AVG: gain = 0.8 * 0.6 = 0.48, cost = 50
  score = 0.48 / 75 = 0.0064
→ 选择 AQP-AVG（仍然选 AQP，但差距缩小）
```

**进一步优化**：在 HYPOTHESIS 状态，过滤问题应该直接跳过 AQP
```python
# 可以在 select_operator 中添加硬约束
if question_type == 'filter' and operator.startswith('AQP-'):
    continue  # 跳过 AQP
```

---

## 4. 状态 + 问题类型的联合优化

### 4.1 HYPOTHESIS 状态 + 聚合问题

```python
if self.state == FSMState.HYPOTHESIS and question_type == 'aggregation':
    if operator.startswith('AQP-'):
        gain *= 1.3  # 额外 30% 加成
```

**效果**：
```
基础增益：0.8
问题类型加成：0.8 * 1.5 = 1.2
状态加成：1.2 * 1.3 = 1.56 → clamp to 1.0
```

### 4.2 VERIFICATION 状态 + Bootstrap

```python
if self.state == FSMState.VERIFICATION:
    if operator == 'AQP-BOOTSTRAP':
        gain *= 1.2  # Bootstrap 在验证阶段更有价值
```

---

## 5. 完整决策流程示例

### 问题："What is the total revenue in 2024?"

#### Step 1: EXPLORATION 状态
```
检测：question_type = 'aggregation'
候选：NL2SQL, NL2Code

NL2SQL:
  cost = (2*400 + 35/4 + 10*20) * 1.0 = 1009
  gain = 0.9 * 0.7 = 0.63  # 聚合问题降低 SQL 增益
  score = 0.63 / 1513 = 0.000416

NL2Code:
  cost = (2*400 + 35/4 + 10*20) * 1.25 = 1261
  gain = 0.7 * 0.7 = 0.49
  score = 0.49 / 1892 = 0.000259

→ 选择 NL2SQL（探索数据结构）
```

#### Step 2: HYPOTHESIS 状态
```
检测：question_type = 'aggregation'
候选：NL2SQL, NL2Code, AQP-SUM, AQP-AVG, AQP-COUNT

AQP-SUM:
  cost = 50
  gain = 0.8 * 1.5 * 1.3 = 1.56 → clamp to 1.0
  score = 1.0 / 75 = 0.0133

NL2SQL:
  cost = 1009
  gain = 0.7 * 0.7 = 0.49
  score = 0.49 / 1513 = 0.000324

→ 选择 AQP-SUM（快速估算）
```

#### Step 3: VERIFICATION 状态
```
假设 AQP-SUM 返回：estimate=1.2M, CI=[1.0M, 1.4M], error_bound=0.17

检测：error_bound > target_epsilon (0.05)
候选：AQP-BOOTSTRAP, VERIFY

AQP-BOOTSTRAP:
  cost = 80
  gain = 0.9 * 1.2 = 1.08 → clamp to 1.0
  score = 1.0 / 120 = 0.00833

VERIFY (NL2SQL):
  cost = 1009
  gain = 0.7
  score = 0.7 / 1513 = 0.000462

→ 选择 AQP-BOOTSTRAP（缩小置信区间）
```

#### Step 4: 终止
```
Bootstrap 返回：estimate=1.21M, CI=[1.15M, 1.27M], error_bound=0.05

error_bound <= target_epsilon → TERMINAL
```

---

## 6. 参数调优指南

### 6.1 调整问题类型权重

如果发现聚合问题仍然过多使用 SQL：
```python
# 增大 AQP 加成
if question_type == 'aggregation':
    if operator.startswith('AQP-'):
        gain *= 2.0  # 从 1.5 → 2.0
```

### 6.2 调整成本估计

如果发现实际 LLM 调用成本更高：
```python
BASE_LLM_COST = 500  # 从 400 → 500
```

### 6.3 添加硬约束

如果某些组合绝对不应该出现：
```python
# 在 select_operator 中添加
if question_type == 'join' and operator.startswith('AQP-'):
    continue  # AQP 无法处理 JOIN
```

---

## 7. 与旧设计的对比

| 维度 | 旧设计 | 新设计 |
|------|--------|--------|
| **成本计算** | 静态硬编码 | 动态计算（问题长度+表大小） |
| **信息增益** | 静态硬编码 | 问题类型感知 + 状态感知 |
| **聚合问题** | 无特殊处理 | AQP 增益 +50% |
| **过滤问题** | 无特殊处理 | SQL 增益 +30%, AQP -40% |
| **连接问题** | 无特殊处理 | SQL 增益 +40%, AQP -70% |
| **可解释性** | 难以解释 800/1000 的来源 | 每个参数都有明确依据 |

---

## 8. 未来改进方向

### 8.1 学习式成本估计

```python
# 记录实际成本
actual_costs = []
for step in history:
    actual_costs.append({
        'operator': step.operator,
        'question_len': len(step.question),
        'col_count': step.col_count,
        'actual_cost': step.actual_cost,
    })

# 拟合回归模型
cost_model = LinearRegression()
cost_model.fit(X, y)
```

### 8.2 强化学习优化增益

```python
# 用 Q-learning 学习最优策略
Q[state, operator] = reward + gamma * max(Q[next_state, :])
```

### 8.3 更精细的问题分类

```python
# 使用 LLM 分类（一次性调用）
question_type = llm.classify(question, categories=[
    'aggregation_sum',
    'aggregation_avg',
    'aggregation_count',
    'filter_simple',
    'filter_complex',
    'join_inner',
    'join_outer',
    ...
])
```

---

## 总结

新设计的核心改进：

1. **动态成本**：不再拍脑袋，基于实际上下文计算
2. **问题感知**：聚合问题优先 AQP，过滤问题优先 SQL
3. **可解释性**：每个决策都有明确的数学依据
4. **可调优性**：参数有明确的物理意义，易于调整

这个设计更符合实际场景，也更容易在论文中解释清楚。
