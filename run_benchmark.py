# 该脚本用于对 AutoTQA 在 TQA-Bench 数据集上的表现进行基准测试。
# 主要对比两种模式：
# 1) baseline：不启用近似查询（AQP）
# 2) aqp：启用近似查询（AQP）
# 输出包括：逐样本日志、结构化 jsonl 记录、最终汇总报告。

import os
import sys
import json
import time
import random
import argparse
import sqlite3
import traceback
import pandas as pd
import numpy as np
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def _configure_utf8_io():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


_configure_utf8_io()

# 固定随机种子，保证实验可复现（如采样顺序、随机策略等）。
random.seed(42)
np.random.seed(42)

# 将 AutoPrep 工程加入 Python 搜索路径，便于直接导入内部模块。
sys.path.append(r"c:\Users\11326\Desktop\Data agent\TableQAQP\AutoPrep")
from src.data.TQAData import TQAData
from src.model.autotqa.autotqa import AutoTQA
from global_values import LLM_NAME

def load_tqabench_samples(limit=50):
    """
    从 TQA-Bench 的任务库中读取样本，并构造 AutoTQA 所需的 TQAData 列表。

    参数：
    - limit: 最多返回的样本数量。

    返回：
    - List[TQAData]

    处理逻辑：
    1) 遍历任务数据库中的所有任务表；
    2) 每个任务表筛选 scale='8k' 的样本；
    3) 根据样本定位真实 sqlite 数据库；
    4) 选择“行数最多”的表作为主表输入给 AutoTQA；
    5) 拼接多选题选项并生成标准化样本对象。
    """
    task_db_path = r"c:\Users\11326\Desktop\Data agent\TQA-Bench\symDataset\tasks\TableQA\dataset.sqlite"
    scaled_db_root = r"c:\Users\11326\Desktop\Data agent\TQA-Bench\symDataset\scaledDB"
    
    # 连接任务数据库（包含题目、选项、答案索引等元信息）。
    conn = sqlite3.connect(task_db_path)
    cur = conn.cursor()
    
    # 获取任务数据库中的所有任务表。
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cur.fetchall()]
    
    samples = []
    for tbn in tables:
        # 每个任务表中最多取 10 条 8k 规模样本，控制整体耗时。
        cur.execute(f"SELECT * FROM {tbn} WHERE scale='32k' LIMIT 10")
        rows = cur.fetchall()
        for row in rows:
            # 数据字段约定：
            # scale, dbIdx, sampleIdx, questionIdx, qtype, question, rightIdx, A, B, C, D
            scale, dbIdx, sampleIdx, questionIdx, qtype, question, rightIdx = row[0:7]
            choices = row[7:11]
            
            # 定位该样本对应的真实数据 sqlite 文件。
            dbp = os.path.join(scaled_db_root, scale, tbn, f"{dbIdx}.sqlite")
            if not os.path.exists(dbp):
                # 数据缺失时跳过，避免影响整体流程。
                continue
                
            # 打开样本数据库，准备提取主表数据。
            db_conn = sqlite3.connect(dbp)
            db_cur = db_conn.cursor()
            db_cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
            db_tables = [r[0] for r in db_cur.fetchall()]
            
            # 选择行数最多的表作为主输入表（经验策略）：
            # 对于多表数据库，较大表通常承载更多题目相关信息。
            max_len = -1
            main_df = None
            for dbt in db_tables:
                df = pd.read_sql(f'SELECT * FROM "{dbt}"', db_conn)
                if len(df) > max_len:
                    max_len = len(df)
                    main_df = df
            db_conn.close()
            
            if main_df is None:
                continue
                
            # Format choices
            choices_str = "\n".join([f"{chr(65+i)}) {choices[i]}" for i in range(4)])
            full_question = f"{question}\n\nChoices:\n{choices_str}"
            
            # True label
            right_choice = chr(65 + int(str(rightIdx)[0])) if str(rightIdx) else "A"
            
            sample_id = f"{tbn}_{scale}_{dbIdx}_{sampleIdx}_{questionIdx}"
            
            tqa_data = TQAData(
                dataset_name="tqa_bench",
                tbl=main_df,
                question=full_question,
                label=right_choice,
                id=sample_id,
                title=tbn
            )
            samples.append(tqa_data)
            
            if len(samples) >= limit:
                conn.close()
                return samples
                
    conn.close()
    return samples

def run_experiment(mode, samples):
    """
    按指定模式逐条运行样本，并输出日志与结构化结果。

    参数：
    - mode: 'baseline' 或 'aqp'
    - samples: 待评测样本列表

    返回：
    - results: 每个样本一条记录（时间、准确率、错误信息、SQL trace 等）
    """
    # 根据模式控制 AutoTQA 是否启用近似查询。
    use_aqp = (mode == 'aqp')
    log_file = f"{mode}_50.log"
    jsonl_file = f"{mode}_50.jsonl"
    
    # 每次运行前清空旧结果文件，避免历史结果混入。
    open(log_file, 'w').close()
    open(jsonl_file, 'w').close()
    
    # 保存所有样本的结构化评测结果。
    results = []
    
    progress_iter = tqdm(samples, total=len(samples), desc=f"{mode} progress", unit="sample")
    for i, data in enumerate(progress_iter, start=1):
        
        # success: 是否在重试次数内成功完成推理。
        # result_dict: AutoTQA 返回的完整结果字典。
        # error_msg: 失败时记录最后一次异常信息。
        success = False
        result_dict = None
        error_msg = ""
        
        # 最多尝试 3 次（首次 + 2 次重试），降低偶发失败对评测的影响。
        for attempt in range(3):
            try:
                autotqa = AutoTQA(llm_name=LLM_NAME, logger_root="tmp", use_aqp=use_aqp)
                res = autotqa.process(data)
                result_dict = res
                success = True
                break
            except Exception as e:
                error_msg = str(e)
                print(f"Attempt {attempt+1} failed: {e}")
                # 简单退避，避免连续高频失败。
                time.sleep(1)
                
        if not success:
            print(f"Sample {data.id} failed after 3 attempts.")

        progress_iter.set_postfix({"done": f"{i}/{len(samples)}", "id": data.id}, refresh=False)
            
        # 从 data 中提取 SQL 执行轨迹（由 AutoTQA 过程中写入）。
        traces = getattr(data, 'sql_traces', [])
        
        # 统计 SQL 总耗时，作为系统执行效率指标。
        total_sql_time = sum(t['exec_time_ms'] for t in traces) if traces else 0.0
        # 获取最终回答文本，用于与标准答案进行粗粒度匹配。
        final_answer = result_dict.get('final_answer', '') if result_dict else ''
        
        # 准确率判定（简化版本）：只要答案文本中包含标签字母即计为正确。
        # 注意：该策略较粗糙，可能高估或低估真实准确率。
        acc = 1 if final_answer and data.label in final_answer else 0
        
        # extra 字段存放调试与分析信息，便于后续做误差/性能归因。
        extra = {
            'traces': traces,
            'reasoning_rounds': len([k for k in result_dict.keys() if k.startswith('round_')]) if result_dict else 0
        }
        
        record = {
            'timestamp': datetime.now().isoformat(),
            'sample_id': data.id,
            'mode': mode,
            'query': data.question,
            'exec_time_ms': total_sql_time,
            'accuracy': acc,
            'error_msg': error_msg if not success else "",
            'extra': extra
        }
        
        # 结构化输出（jsonl）：适合程序化聚合与后处理。
        with open(jsonl_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            
        # 人类可读日志：快速查看每条样本状态与关键性能指标。
        with open(log_file, 'a', encoding='utf-8') as f:
            status = "SUCCESS" if success else "FAILED"
            f.write(f"[{record['timestamp']}] ID:{record['sample_id']} Mode:{mode} Status:{status} Acc:{acc} Time:{total_sql_time:.2f}ms\n")
            if traces:
                for t in traces:
                    f.write(f"  - SQL: {t['sql']} | Approx: {t['is_approximate']} | Err: {t['relative_error']:.2f}% | Time: {t['exec_time_ms']:.2f}ms\n")
            if error_msg:
                f.write(f"  - Error: {error_msg}\n")
                
        results.append(record)
        
    return results

def generate_summary(base_res, aqp_res):
    """汇总 baseline 与 aqp 两组结果，写入 Markdown 报告。"""
    def get_stats(res):
        # 仅统计成功样本，失败样本单独记录。
        valid = [r for r in res if not r['error_msg']]
        if not valid: return 0, 0, []
        avg_time = np.mean([r['exec_time_ms'] for r in valid])
        acc = np.mean([r['accuracy'] for r in valid])
        failed = [r['sample_id'] for r in res if r['error_msg']]
        return avg_time, acc, failed

    b_time, b_acc, b_fail = get_stats(base_res)
    a_time, a_acc, a_fail = get_stats(aqp_res)
    
    acc_drop = b_acc - a_acc
    acc_drop_rel = (acc_drop / b_acc * 100) if b_acc > 0 else 0
    
    md = f"""# Benchmark Summary

## 1. Execution Time (SQL)
- Baseline Avg Time: {b_time:.2f} ms
- AQP Avg Time: {a_time:.2f} ms

## 2. Accuracy
- Baseline Accuracy: {b_acc*100:.2f}%
- AQP Accuracy: {a_acc*100:.2f}%
- Accuracy Drop (Absolute): {acc_drop*100:.2f}%
- Accuracy Drop (Relative): {acc_drop_rel:.2f}%

## 3. Failed Samples
- Baseline Failed ({len(b_fail)}): {', '.join(b_fail) if b_fail else 'None'}
- AQP Failed ({len(a_fail)}): {', '.join(a_fail) if a_fail else 'None'}

## 4. Tuning Records
- Sample Ratio: 0.7
- CI: 95%
- Error Threshold: 1%
"""
    with open("summary.md", "w", encoding="utf-8") as f:
        f.write(md)
    print("Summary written to summary.md")

if __name__ == "__main__":
    # 命令行参数：
    # --mode: baseline / aqp / both
    # --samples: 样本数量上限
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['baseline', 'aqp', 'both'], default='both')
    parser.add_argument('--samples', type=int, default=50)
    args = parser.parse_args()
    
    # 先加载评测样本，再按模式执行。
    print(f"Loading {args.samples} samples...")
    samples = load_tqabench_samples(args.samples)
    print(f"Loaded {len(samples)} samples.")
    
    base_res = []
    aqp_res = []
    
    # 所有输出统一写入 experiments 目录，便于实验管理。
    os.makedirs('experiments', exist_ok=True)
    os.chdir('experiments')
    
    # baseline 分支：作为准确率与耗时的参考基线。
    if args.mode in ['baseline', 'both']:
        print("Running Baseline...")
        base_res = run_experiment('baseline', samples)
        
    # aqp 分支：验证近似查询在速度与精度上的权衡。
    if args.mode in ['aqp', 'both']:
        print("Running AQP...")
        aqp_res = run_experiment('aqp', samples)
        
    # 同时运行时，产出对比汇总报告。
    if args.mode == 'both':
        generate_summary(base_res, aqp_res)
