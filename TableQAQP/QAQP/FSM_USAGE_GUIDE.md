# FSM Router 使用指南

## 概述

QAQP Executor 现在支持两种算子选择模式：
1. **FSM 模式**（默认）：使用有限状态机 + 收益-代价模型选择算子
2. **原始模式**：使用 LLM 生成 plan 并通过关键词匹配选择算子

## 如何切换模式

### 方法 1：通过代码参数切换

在调用 `executor.process()` 时传入 `use_fsm` 参数：

```python
# 使用 FSM 模式（默认）
execution_result = executor.process(
    sampling_package=sampling_package,
    question=question,
    reasoning_plan=reasoning_plan,
    choices=choices,
    use_fsm=True,  # 启用 FSM
    token_budget=10000,
)

# 使用原始 LLM 驱动模式
execution_result = executor.process(
    sampling_package=sampling_package,
    question=question,
    reasoning_plan=reasoning_plan,
    choices=choices,
    use_fsm=False,  # 禁用 FSM
)
```

### 方法 2：修改 qaqp.py 全局切换

编辑 `TableQAQP/QAQP/qaqp.py`，在调用 executor 的地方添加参数：

```python
# 找到这一行（约 186 行）
execution_result = self.executor.process(
    sampling_package=sampling_package,
    question=question,
    reasoning_plan=reasoning_plan,
    choices=choices,
    judge=self.judge,
    answer_type=answer_type,
)

# 修改为
execution_result = self.executor.process(
    sampling_package=sampling_package,
    question=question,
    reasoning_plan=reasoning_plan,
    choices=choices,
    judge=self.judge,
    answer_type=answer_type,
    use_fsm=False,  # 改为 False 禁用 FSM
)
```

### 方法 3：通过实验脚本切换

如果使用 `experiment_multi.py`，可以添加命令行参数：

```bash
# 使用 FSM 模式（默认）
python experiment_multi.py --benchmark databench --samples 50

# 使用原始模式
python experiment_multi.py --benchmark databench --samples 50 --no-fsm
```

需要在 `experiment_multi.py` 中添加参数支持（见下方代码）。

---

## 两种模式的区别

| 特性 | FSM 模式 | 原始模式 |
|------|---------|---------|
| **算子选择** | 状态机 + 收益-代价评分 | LLM 生成 plan + 关键词匹配 |
| **Token 消耗** | 低（AQP 算子无 LLM 调用） | 高（每步 2 次 LLM 调用） |
| **预算控制** | 硬约束剪枝 + 降级 | 无 |
| **误差反馈** | error_bound 驱动状态转移 | 无 |
| **状态管理** | 4 状态 FSM | 无显式状态 |
| **日志字段** | 包含 `fsm_state`, `error_bound`, `token_cost` | 无这些字段 |

---

## FSM 模式工作流

```
EXPLORATION (初始)
    ↓ 正常
HYPOTHESIS (生成假设)
    ↓ 正常
VERIFICATION (验证)
    ↓ 正常
TERMINAL (结束)

任何状态遇到错误 → REFINEMENT → VERIFICATION
任何状态 error_bound ≤ 0.05 → TERMINAL
任何状态 budget ≤ 0 → TERMINAL
```

---

## 调整 FSM 参数

编辑 `TableQAQP/QAQP/agent/fsm_router.py`：

### 1. Token 成本（第 22-32 行）
```python
OPERATOR_TOKEN_COST = {
    "NL2SQL": 800,      # 调整 SQL 算子成本
    "AQP-SUM": 50,      # 调整 AQP 算子成本
    ...
}
```

### 2. 信息增益（第 36-52 行）
```python
INFO_GAIN = {
    FSMState.EXPLORATION: {
        "NL2SQL": 0.9,  # 调整探索阶段 SQL 优先级
    },
    FSMState.HYPOTHESIS: {
        "AQP-SUM": 0.8,  # 调整假设阶段 AQP 优先级
    },
    ...
}
```

### 3. 代价权重（第 81-82 行）
```python
ALPHA = 1.0   # token cost 权重
BETA = 0.5    # latency 权重
```

### 4. 目标误差阈值（executor.py 第 326 行）
```python
router = FSMRouter(
    token_budget=token_budget,
    target_epsilon=0.05,  # 调整误差阈值（默认 5%）
    ...
)
```

---

## 完全移除 FSM（回退到原始版本）

如果想完全移除 FSM 功能：

```bash
cd "C:/Users/11326/Desktop/Data agent/TableQAQP/QAQP/agent"

# 方法 1：Git 回滚
git checkout be38777 -- executor.py
rm fsm_router.py

# 方法 2：手动删除
# 1. 删除 executor.py 第 25 行的 import
# 2. 删除 fsm_router.py 文件
# 3. 删除所有 use_fsm 相关代码
```

---

## 实验对比建议

运行对比实验：

```bash
# FSM 模式
python experiment_multi.py --benchmark databench --samples 50 --output_dir experiments/fsm_mode

# 原始模式（需要修改 qaqp.py 设置 use_fsm=False）
python experiment_multi.py --benchmark databench --samples 50 --output_dir experiments/original_mode
```

对比指标：
- 准确率（Overall accuracy）
- Token 消耗（从日志中统计）
- 执行时间（elapsed_seconds）
- 每个问题类型的表现

---

## 故障排查

### 问题 1：`ImportError: cannot import name 'FSMRouter'`
**原因**：`fsm_router.py` 文件缺失或路径错误  
**解决**：确保 `TableQAQP/QAQP/agent/fsm_router.py` 存在

### 问题 2：FSM 模式下准确率下降
**原因**：信息增益或成本参数设置不合理  
**解决**：调整 `fsm_router.py` 中的 `INFO_GAIN` 和 `OPERATOR_TOKEN_COST`

### 问题 3：预算耗尽过快
**原因**：`token_budget` 设置过小  
**解决**：增大 `token_budget` 参数（默认 10000）

---

## 文件清单

本次修改涉及的文件：

1. **新建**：`TableQAQP/QAQP/agent/fsm_router.py` (5.7KB)
2. **修改**：`TableQAQP/QAQP/agent/executor.py` (37KB)
   - 添加 `use_fsm` 参数
   - 添加 FSM 路由逻辑
   - 保留原始 LLM 驱动逻辑

---

## 联系与反馈

如有问题，请检查：
- 日志文件：`TableQAQP/QAQP/experiments/qaqp_multi/logs/`
- 结果文件：`TableQAQP/QAQP/experiments/qaqp_multi/*.jsonl`
