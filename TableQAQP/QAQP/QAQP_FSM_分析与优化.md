# QAQP FSM 分析与优化记录

> 记录日期：2026-04-13

---

## 一、QAQP 整体工作流程

### 5 阶段流水线

```
experiment.py
  └─ QAQP.process(db_path, question, choices, answer_type)
        │
        ├─ Phase 1: Sampler  → 分析问题 → 列统计 → 采样行 → 构建 AQP artifacts
        ├─ Phase 2: Judge    → 规则+LLM 双重评分 → 不通过则重采样（最多 2 次）
        ├─ Phase 3: Reasoner → 生成带 operator 标签的执行计划
        ├─ Phase 4: Executor → ReAct 循环执行（NL2SQL / NL2Code / AQP 算子）
        └─ Phase 5: Reasoner.should_finalize() → 检查 CI 宽度 → 结束或回 Phase 3（最多 4 轮）
```

### 关键文件

| 文件 | 作用 |
|------|------|
| `experiment.py` | 命令行入口，批量运行 QAQP，输出 JSONL 结果 |
| `qaqp.py` | 主流水线编排器，`QAQP.process()` 是核心入口 |
| `agent/base_agent.py` | Logger、GPTPOOL、Agent 基类 |
| `agent/sampler.py` | Phase 1：问题分析、列统计、行采样、AQP artifact 构建 |
| `agent/judge.py` | Phase 2 & 中间质检：规则+LLM 双重评分 |
| `agent/reasoner.py` | Phase 3 & 5：生成/修改执行计划，判断 CI 终止条件 |
| `agent/executor.py` | Phase 4：ReAct 循环，执行各算子 |
| `agent/aqp_ops.py` | AQP 算子实现（近似聚合、CI 计算、选项匹配） |
| `agent/fsm_router.py` | 有限状态机，管理 Executor 的执行状态转移 |

---

## 二、日志系统

- **库**：标准库 `logging`，封装在 `agent/base_agent.py` 的 `Logger` 类
- **格式**：`[timestamp] [File: xxx.py] [Func: xxx] <message>`，每条前有分隔线
- **存储**：`experiments/qaqp/logs/qaqp_{task_id}.log`（每任务一文件），同时输出到控制台
- **开关**：`global_values.py` 中 `debug=False` 时不记录
- **截断**：长消息保留前 2 行 + 后 10 行，表格内容会被压缩

---

## 三、FSM 状态机详解

### 状态与转移

```
EXPLORATION → HYPOTHESIS → VERIFICATION → TERMINAL
                                ↑
              REFINEMENT ───────┘
```

### 各状态允许的算子

| 状态 | 可用算子 |
|------|---------|
| EXPLORATION | NL2SQL, NL2Code |
| HYPOTHESIS | NL2SQL, NL2Code, AQP-SUM/AVG/COUNT |
| VERIFICATION | AQP-SUM/AVG/COUNT, AQP-BOOTSTRAP, VERIFY, CHOICE-MATCH |
| REFINEMENT | NL2SQL, NL2Code |

### 算子评分公式

```
Score(op) = InformationGain / (α×TokenCost + β×Latency)
α=1.0, β=0.5
```

### 信息增益计算

**基础分（按状态）：**

| 状态 | NL2SQL | NL2Code | AQP-* | AQP-BOOTSTRAP | VERIFY | CHOICE-MATCH |
|------|--------|---------|-------|---------------|--------|--------------|
| EXPLORATION | 0.9 | 0.7 | - | - | - | - |
| HYPOTHESIS | 0.7 | 0.6 | 0.8 | - | - | - |
| VERIFICATION | - | - | 0.6 | 0.9 | 0.7 | 0.5 |
| REFINEMENT | 0.9 | 0.8 | - | - | - | - |

**问题类型调整倍率：**

| 问题类型 | AQP-* | NL2SQL | NL2Code |
|---------|-------|--------|---------|
| aggregation | ×1.5 | ×0.7 | ×0.7 |
| filter | ×0.6 | ×1.3 | - |
| join | ×0.3 | ×1.4 | ×1.4 |
| complex | ×0.5 | - | ×1.3 |

### 状态转移规则

| 条件 | 转移目标 |
|------|---------|
| error_bound ≤ 0.05 | TERMINAL（精度达标） |
| remaining_budget ≤ 0 | TERMINAL（预算耗尽） |
| is_error=True | REFINEMENT（出错修复） |
| 正常 EXPLORATION | HYPOTHESIS |
| 正常 HYPOTHESIS | VERIFICATION |
| 正常 VERIFICATION | TERMINAL |
| 正常 REFINEMENT | VERIFICATION |

### 各算子的 error_bound 和 actual_cost

| 算子 | error_bound（优化后） | actual_cost |
|------|----------------------|-------------|
| NL2SQL | 空结果→0.8 / 结果>1000行→0.2 / 正常→0.05 | cal_tokens(sql_out) |
| NL2Code | 空结果→0.8 / 结果>1000行→0.2 / 正常→0.05 | cal_tokens(code_out) |
| AQP-SUM/AVG/COUNT | (ci_hi-ci_lo)/max(est,1e-9) | 50 |
| AQP-BOOTSTRAP | (ci_hi-ci_lo)/max(est,1e-9) | 80 |
| CORRELATION | 0.1（成功）/ 1.0（失败） | 50 |
| CHOICE-MATCH | 0.0（匹配到）/ 0.5（未匹配） | 30 |
| VERIFY | 0.3 | 800 |
| 出错 | 1.0 | 100 |

---

## 四、FSM vs LLM 模式对比

FSM **只替换了 Phase 4 中"选算子"这一个决策点**，其余 4 个阶段完全不变。

| 对比点 | use_fsm=True | use_fsm=False |
|--------|-------------|---------------|
| 谁选算子 | FSMRouter 按评分公式选 | LLM 自己决定 |
| 依据 | 当前状态 + IG/Cost 评分 + 问题类型 | Reasoning Plan + 上下文 + few-shot |
| LLM 调用 | 只有 NL2SQL/NL2Code 才调用 | 每轮都调用（选算子） |
| 终止条件 | error_bound ≤ 0.05 或预算耗尽 | LLM 输出 [FINISH] |
| 预算控制 | 有 token_budget | 无 |
| 出错处理 | 自动转入 REFINEMENT | 把错误加入 prompt 让 LLM 自我修正 |
| 状态追踪 | 记录 fsm_state/error_bound/token_cost | 不记录 |

### Reasoner Plan 与 FSM 的关系

FSM 完全不管 Reasoner 的 plan——plan 只是作为背景信息塞进 Executor 的 prompt，`select_operator()` 调用时 `reasoning_plan` 原本没有传入。

**这是一个问题**：极端情况下两者可能冲突——Reasoner 说"用 AQP-SUM"，但 FSM 当前在 EXPLORATION 状态只允许 NL2SQL/NL2Code，FSM 会直接无视 plan 的建议。

---

## 五、优化方案

### 5.1 让 FSM 参考 Reasoner Plan

plan 里提到的算子给 IG 加成 ×1.2，不是强制执行，FSM 仍可因预算或状态约束否决。

```python
if reasoning_plan and op.lower() in reasoning_plan.lower():
    ig = min(1.0, ig * 1.2)
```

### 5.2 跨 case 统计积累（方案二）

每个 case 结束后，记录每个 `(state, operator)` 的实际表现，存入 JSON 文件，下次实验加载。

**统计结构：**
```python
stats[state][operator] = {
    'count': N,
    'avg_delta_error': 平均误差降幅,
    'avg_cost': 平均实际消耗,
    'avg_rounds_saved': 平均节省轮数,
}
```

**rounds_saved 折扣分配：**
```
rounds_saved(step_i) = (MAX_ROUND - total_rounds) × γ^(total_steps - i)
γ = 0.8，越靠后的步骤贡献越大
```

**历史 IG 混合：**
```python
if stats[state][op]['count'] >= 5:  # 样本够了才用
    ig = 0.6 * ig + 0.4 * historical_gain
```

### 5.3 error_bound 动态化

NL2SQL/NL2Code 原来固定为 0.0，改为根据执行结果动态计算：
- 空结果 → 0.8（很可能查错了）
- 结果 > 1000 行 → 0.2（可能没过滤好）
- 正常结果 → 0.05（认为精确）

### 5.4 综合 step_value 指标

```
step_value = w1 × Δerror_bound + w2 × round_contribution
```

---

## 六、优化后 FSM Agent 整体工作流

```
[初始化]
加载历史统计 stats.json（若存在）
↓
Phase 1-3: Sampler → Judge → Reasoner（与原来完全相同）
↓
Phase 4: Executor（FSM 接管）

  每轮循环:
  1. router.select_operator(query, table_info, reasoning_plan)
     评分 = IG(历史修正 + plan 加成) / (α×cost + β×lat)
  2. 执行算子
  3. 计算 error_bound（动态，非固定）
  4. router.transition(error_bound, actual_cost, operator)
     更新状态 + 扣预算 + 记录本步数据
  5. 若 state==TERMINAL 或 budget<=0 → break

终止后:
  router.export_stats(total_rounds) → 更新并保存 stats.json
↓
Phase 5: Reasoner.should_finalize()（与原来相同）
```

---

## 七、改动文件清单

| 文件 | 改动内容 |
|------|---------|
| `agent/fsm_stats.py` | 新增：统计数据读写、滑动平均更新、rounds_saved 折扣计算 |
| `agent/fsm_router.py` | `select_operator()` 加 plan 参考 + 历史 IG 修正；`transition()` 加 operator 参数和步骤记录；新增 `export_stats()` |
| `agent/executor.py` | import FSMStats；`process()` 加 `fsm_stats` 参数；`select_operator()` 传入 `reasoning_plan`；error_bound 动态计算；`transition()` 传入 `operator`；case 结束后调用 `export_stats()` |

---

## 八、LLM 调用点汇总

| 阶段 | 调用位置 | 用途 |
|------|---------|------|
| Sampler | `sampler.py` | 分析问题类型、识别相关列、选采样策略 |
| Judge | `judge.py` | 采样质量打分 |
| Judge | `judge.py` | 中间步骤质检 `judge_execution()` |
| Reasoner | `reasoner.py` | 生成执行计划 |
| Reasoner | `reasoner.py` | `should_finalize()` 判断终止 |
| Executor | `executor.py` | NL2SQL：生成具体 SQL |
| Executor | `executor.py` | NL2Code：生成具体 Python 代码 |
| Executor | `executor.py` | `_direct_answer()`：兜底直接回答 |
| FSMRouter | `fsm_router.py` | `LLMQuestionClassifier`：分类问题类型（可选，~200 tokens） |

use_fsm=True 时节省的调用：每轮不再调用 LLM 选算子，AQP/CHOICE-MATCH/VERIFY 完全不需要 LLM。
