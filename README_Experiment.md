# AutoTQA 结合 AQP 的实验复现说明

本项目展示了如何在 AutoTQA 框架中引入基于 AQP (Approximate Query Processing) 的采样近似查询功能，并在 TQA-Bench 数据集上进行横向对比测试。

## 目录结构
- `run_benchmark.py`: 主控实验脚本，负责加载 TQA-Bench 数据、调度基准测试与 AQP 测试，并生成报告。
- `TableQAQP/AutoPrep/src/model/autotqa/agent/aqpp_wrapper.py`: 封装了 `python_aqpp` 提供的近似查询逻辑，对 SQL 拦截并调用 `Sampling` 工具计算近似结果及误差。
- `TableQAQP/AutoPrep/src/model/autotqa/agent/executor.py`: 被修改的执行器代码，通过 `getattr(self, 'use_aqp', False)` 动态切入 AQP 分支，并记录执行耗时与轨迹。
- `TableQAQP/AutoPrep/src/model/autotqa/autotqa.py` 与 `engineer.py`: 传递 `use_aqp` 开关的修改入口。

## 复现步骤

1. **环境准备**
   请确保您已安装 `pandas`, `numpy` 并在 `c:\Users\11326\Desktop\Data agent` 目录下执行。
   必须先解压 `TQA-Bench/symDataset.zip`，使得数据集路径 `TQA-Bench/symDataset/tasks/TableQA/dataset.sqlite` 可被读取（已在开发阶段完成）。

2. **运行实验**
   执行主控脚本（建议在根目录下执行）：
   ```bash
   python run_benchmark.py --mode both --samples 50
   ```
   参数说明：
   - `--mode`: 可选 `baseline`（基准）, `aqp`（近似查询）, `both`（同时运行两者并生成对比报告）。
   - `--samples`: 测试样本数量，默认为 50。

3. **产出物解析**
   脚本运行后会自动创建并切换到 `experiments/` 目录，生成以下文件：
   - `baseline_50.jsonl` / `aqp_50.jsonl`: 结构化的 JSONL 数据，记录了每个样本的 `timestamp`, `sample_id`, `mode`, `exec_time_ms`, `accuracy`, 以及 `extra`（包含详细的 SQL 执行轨迹 `traces`）。
   - `baseline_50.log` / `aqp_50.log`: 人类可读的日志文件，直观展示每个查询的 SQL 语句、是否触发 AQP 回退（Fallback）、相对误差与耗时。
   - `summary.md`: 自动生成的 Markdown 汇总报告，包含基准与 AQP 的执行时间对比、准确率对比与下降分析、以及失败样本列表。

## 日志解读

在 `*.log` 文件中，每条查询都会记录 `Approx` 与 `Err`：
- `Approx: True` 表示成功调用了 aqpp 工具进行了采样计算，未触发原始 SQL 回退。
- `Err: X.XX%` 表示近似计算结果与精确 SQL 结果的相对误差百分比。
- 若 `Approx: False`，说明该 SQL 包含复杂语法（如 GROUP BY 或复杂的 WHERE），被安全回退到了精确计算。

这证明了在单表聚合等可近似场景下，AQP 工具能在保证极小误差的同时实现执行耗时的缩减。