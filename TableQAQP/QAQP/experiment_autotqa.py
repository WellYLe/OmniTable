"""
AutoTQA Baseline Experiment Script — runs AutoTQA on TQA-Bench, LongTableBench, DataBench, WikiTQ.
Uses benchmark-specific few-shot examples for fair comparison with QAQP.

Usage:
    # TQA-Bench
    python experiment_autotqa.py --benchmark tqa --scale 32k --samples 50

    # LongTableBench
    python experiment_autotqa.py --benchmark ltb --ltb_root "C:/Users/11326/Desktop/Data agent/LongTableBench" --split single --scale 32k --samples 50

    # DataBench
    python experiment_autotqa.py --benchmark databench --databench_split semeval_dev --samples 50

    # WikiTQ
    python experiment_autotqa.py --benchmark wikitq --wikitq_split unseen --samples 50
"""
import os
import sys
import json
import time
import re
import argparse
import traceback
import sqlite3
import copy
from datetime import datetime

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
try:
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
AUTOPREP_PATH = os.path.join(PROJECT_ROOT, 'AutoPrep')

for _p in [AUTOPREP_PATH, PROJECT_ROOT, CURRENT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from global_values import LLM_NAME
from src.data import TQAData
from src.model.autotqa.autotqa import AutoTQA

# Reuse loaders and evaluation from experiment_multi
from experiment_multi import (
    load_tqabench_tasks, load_ltb_tasks, load_db_tasks, check_correct,
    load_wikitq4k_tasks_wrapper, load_wikitq_tasks_wrapper, check_correct_wikitq,
)
from benchmarks.answer_matcher import check_ltb_correct


# ---------------------------------------------------------------------------
# Task → TQAData conversion
# ---------------------------------------------------------------------------

def _read_all_tables(db_path):
    """Read all user tables from a SQLite file into a dict of DataFrames."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cur.fetchall()]
    dfs = {}
    for t in tables:
        try:
            df = pd.read_sql(f'SELECT * FROM "{t}"', conn)
            df.columns = [c.lower() for c in df.columns]
            dfs[t] = df
        except Exception:
            pass
    conn.close()
    return dfs


def _merge_tables(dfs):
    """Merge multiple DataFrames into one wide table via successive outer joins."""
    names = list(dfs.keys())
    if not names:
        return pd.DataFrame()
    merged = dfs[names[0]]
    for name in names[1:]:
        other = dfs[name]
        common = list(set(merged.columns) & set(other.columns))
        if common:
            merged = merged.merge(other, on=common, how='outer', suffixes=('', f'_{name}'))
        else:
            # No common columns — cross join (rare, just concat columns)
            merged = pd.concat([merged.reset_index(drop=True), other.reset_index(drop=True)], axis=1)
    return merged


def task_to_tqadata(task):
    """Convert a benchmark task dict to a TQAData object for AutoTQA."""
    db_path = task['db_path']
    benchmark = task.get('benchmark', 'tqa')
    table_name = task.get('table_name')

    # Read table(s)
    dfs = _read_all_tables(db_path)

    if table_name and table_name in dfs:
        df = dfs[table_name]
    elif 'w' in dfs:
        df = dfs['w']
    elif 'data' in dfs:
        df = dfs['data']
    elif len(dfs) == 1:
        df = list(dfs.values())[0]
    else:
        # Multi-table: use the first table for prompt display;
        # actual SQL execution uses all tables via db_path in executor
        df = list(dfs.values())[0]

    # Build question string
    question = task['question']
    choices = task.get('choices')
    if choices:
        choices_str = '  '.join(f'{chr(65+i)}) {c}' for i, c in enumerate(choices))
        question = f"{question}\nChoices: {choices_str}"

    # Build title — include all table schemas for multi-table databases
    title = task.get('db_name', task.get('dataset_id', task.get('task_id', 'Table')))
    if len(dfs) > 1:
        schema_parts = []
        for tname, tdf in dfs.items():
            cols = ', '.join(tdf.columns[:15])
            schema_parts.append(f'{tname}({tdf.shape[0]} rows): [{cols}]')
        title = f"{title} | Tables: {'; '.join(schema_parts)}"

    # Gold answer
    gold = task.get('answer', '')
    if isinstance(gold, list):
        gold = str(gold[0]) if len(gold) == 1 else str(gold)

    data = TQAData(
        dataset_name=benchmark,
        tbl=df,
        question=question,
        label=str(gold),
        task_type='tqa',
        id=task['task_id'],
        title=title,
    )
    # Attach db_path so executor can load all tables for SQL execution
    data.db_path = db_path
    return data


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_experiment(tasks, benchmark, output_dir, debug=False, max_retries=2):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    jsonl_path = os.path.join(output_dir, f'autotqa_{benchmark}_results_{timestamp}.jsonl')
    summary_path = os.path.join(output_dir, f'autotqa_{benchmark}_summary_{timestamp}.md')
    log_dir = os.path.join(output_dir, 'logs')

    autotqa = AutoTQA(
        llm_name=LLM_NAME,
        logger_root=log_dir,
        logger_file=f'autotqa_{benchmark}_{timestamp}.log',
        benchmark=benchmark,
    )

    results = []
    correct = 0
    total = 0
    errors = 0

    for task in tqdm(tasks, desc=f'Running AutoTQA on {benchmark}'):
        task_id = task['task_id']
        gold = task['answer']
        answer_type = task.get('answer_type', 'free_form')

        if debug:
            print(f'\n[{task_id}] {task["question"][:100]}')
            print(f'  gold={gold}  answer_type={answer_type}')

        pred = None
        process_log = {}
        attempt_errors = []

        for attempt in range(max_retries):
            try:
                data = task_to_tqadata(task)
                process_log = autotqa.process(data)
                pred = process_log.get('final_answer', '')
                break
            except Exception as e:
                tb = traceback.format_exc()
                attempt_errors.append(tb)
                if debug:
                    print(f'  [attempt {attempt+1} error] {e}')
                time.sleep(1)

        if pred is None:
            pred = ''
            errors += 1

        if benchmark in ('wikitq4k', 'wikitq'):
            is_correct = check_correct_wikitq(pred, gold)
        elif benchmark in ('ltb', 'longtablebench'):
            is_correct = check_ltb_correct(pred, gold, answer_type)
        else:
            is_correct = check_correct(pred, gold, answer_type)
        if is_correct:
            correct += 1
        total += 1

        record = {
            'task_id': task_id,
            'question': task['question'],
            'choices': task.get('choices'),
            'gold': gold,
            'pred': str(pred),
            'correct': is_correct,
            'answer_type': answer_type,
            'attempt_errors': attempt_errors,
            'qtype': task.get('qtype', ''),
            'elapsed_seconds': process_log.get('elapsed_seconds'),
            'usage': process_log.get('usage'),
        }
        results.append(record)

        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

        if debug:
            status = 'CORRECT' if is_correct else 'WRONG'
            print(f'  pred={repr(pred)}  gold={repr(gold)}  [{status}]')

    # Per-qtype breakdown
    qtype_stats = {}
    for r in results:
        qt = r.get('qtype') or 'all'
        qtype_stats.setdefault(qt, {'correct': 0, 'total': 0})
        qtype_stats[qt]['total'] += 1
        if r['correct']:
            qtype_stats[qt]['correct'] += 1

    overall_acc = correct / total if total > 0 else 0
    valid_total = total - errors
    valid_acc = correct / valid_total if valid_total > 0 else 0

    summary_lines = [
        f'# AutoTQA Experiment — {benchmark}',
        f'**Date**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'**LLM**: {LLM_NAME}',
        '',
        '## Overall Results',
        f'- Total tasks: {total}',
        f'- Correct: {correct}',
        f'- Errors (no pred): {errors}',
        f'- Overall accuracy: {overall_acc:.2%}',
        f'- Valid accuracy (excl. errors): {valid_acc:.2%}',
        '',
        '## Per Question-Type Breakdown',
    ]
    for qt, s in sorted(qtype_stats.items()):
        acc = s['correct'] / s['total'] if s['total'] > 0 else 0
        summary_lines.append(f'- {qt}: {s["correct"]}/{s["total"]} = {acc:.2%}')

    # ── Token & timing summary ──
    agg_usage = {
        'total_prompt_tokens': 0, 'total_completion_tokens': 0,
        'total_tokens': 0, 'total_llm_calls': 0, 'total_llm_ms': 0,
        'total_elapsed_s': 0,
        'planner': {'prompt_tokens': 0, 'completion_tokens': 0, 'llm_calls': 0, 'llm_total_ms': 0},
        'engineer': {'prompt_tokens': 0, 'completion_tokens': 0, 'llm_calls': 0, 'llm_total_ms': 0},
        'critic': {'prompt_tokens': 0, 'completion_tokens': 0, 'llm_calls': 0, 'llm_total_ms': 0},
        'user': {'prompt_tokens': 0, 'completion_tokens': 0, 'llm_calls': 0, 'llm_total_ms': 0},
    }
    for r in results:
        u = r.get('usage')
        if not u:
            continue
        for k in ('total_prompt_tokens', 'total_completion_tokens', 'total_tokens',
                  'total_llm_calls', 'total_llm_ms', 'total_elapsed_s'):
            agg_usage[k] += u.get(k, 0) or 0
        for phase in ('planner', 'engineer', 'critic', 'user'):
            pu = u.get(phase, {})
            for pk in ('prompt_tokens', 'completion_tokens', 'llm_calls', 'llm_total_ms'):
                agg_usage[phase][pk] += pu.get(pk, 0) or 0

    summary_lines.extend([
        '',
        '## Token & Timing Summary',
        f'- Total prompt tokens: {agg_usage["total_prompt_tokens"]:,}',
        f'- Total completion tokens: {agg_usage["total_completion_tokens"]:,}',
        f'- Total tokens: {agg_usage["total_tokens"]:,}',
        f'- Total LLM calls: {agg_usage["total_llm_calls"]}',
        f'- Total LLM time: {agg_usage["total_llm_ms"]/1000:.1f}s',
        f'- Total elapsed: {agg_usage["total_elapsed_s"]:.1f}s',
        '',
        '### Per-Phase Breakdown',
    ])
    for phase in ('planner', 'engineer', 'critic', 'user'):
        pu = agg_usage[phase]
        summary_lines.append(
            f'- {phase}: prompt_tok={pu["prompt_tokens"]:,}  '
            f'compl_tok={pu["completion_tokens"]:,}  '
            f'calls={pu["llm_calls"]}  '
            f'llm_time={pu["llm_total_ms"]/1000:.1f}s'
        )

    summary_text = '\n'.join(summary_lines)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)

    print('\n' + summary_text)
    print(f'\nResults saved to: {jsonl_path}')
    print(f'Summary saved to: {summary_path}')
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='AutoTQA baseline experiment runner')
    p.add_argument('--benchmark', choices=['tqa', 'ltb', 'databench', 'wikitq', 'wikitq4k'], required=True,
                   help='Which benchmark to run')
    # TQA-Bench
    p.add_argument('--scale', default='32k',
                   help='Table scale for TQA/LTB (e.g. 32k, 16k)')
    p.add_argument('--qtype', default=None,
                   help='Filter by question type (TQA only)')
    # LongTableBench
    p.add_argument('--ltb_root',
                   default=r'C:/Users/11326/Desktop/Data agent/LongTableBench',
                   help='Root directory of LongTableBench')
    p.add_argument('--split', default='single', choices=['single', 'multi'],
                   help='LongTableBench split (single/multi table)')
    # DataBench
    p.add_argument('--databench_split', default='semeval_dev',
                   choices=['train', 'semeval_train', 'semeval_dev', 'semeval_test'],
                   help='DataBench split to use')
    p.add_argument('--databench_cache', default=None,
                   help='HuggingFace cache dir (optional)')
    # Common
    p.add_argument('--samples', type=int, default=999999,
                   help='Max number of tasks to load (default: 999999 = all)')
    p.add_argument('--start_idx', '--offset', type=int, default=0,
                   help='Start index (0-based, inclusive)')
    p.add_argument('--end_idx', type=int, default=None,
                   help='End index (0-based, exclusive). Default: run all loaded tasks')
    p.add_argument('--random_sample', type=int, default=None,
                   help='Randomly sample N tasks from the full dataset (overrides start_idx/end_idx slicing)')
    p.add_argument('--seed', type=int, default=42, help='Random seed for --random_sample')
    # WikiTQ-4k
    p.add_argument('--wikitq4k_root',
                   default=r'C:/Users/11326/Desktop/Data agent/AixelAsk/dataset/WikiTQ-4k',
                   help='Root directory of WikiTQ-4k dataset')
    p.add_argument('--wikitq4k_split', default='test',
                   choices=['train', 'valid', 'test', 'test&valid', 'all'],
                   help='WikiTQ-4k split')
    # WikiTQ (full)
    p.add_argument('--wikitq_root',
                   default=r'C:/Users/11326/Desktop/Data agent/ReAcTable/dataset/WikiTableQuestions',
                   help='Root directory of WikiTableQuestions')
    p.add_argument('--wikitq_split', default='unseen',
                   choices=['unseen', 'seen'],
                   help='WikiTQ split (unseen/seen tables)')
    p.add_argument('--output_dir', default='experiments/autotqa_multi',
                   help='Output directory')
    p.add_argument('--debug', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    print(f'Method    : AutoTQA (baseline)')
    print(f'Benchmark : {args.benchmark}')
    print(f'Samples   : {args.samples}')
    if args.random_sample:
        print(f'Random    : {args.random_sample} cases, seed={args.seed}')
    print(f'Output    : {args.output_dir}')

    load_limit = 999999 if args.random_sample else (args.end_idx if args.end_idx else args.samples)

    if args.benchmark == 'tqa':
        tasks = load_tqabench_tasks(
            scale=args.scale,
            limit=load_limit,
            qtype_filter=args.qtype,
        )
    elif args.benchmark == 'ltb':
        tasks = load_ltb_tasks(
            ltb_root=args.ltb_root,
            split=args.split,
            scale=args.scale,
            limit=load_limit,
        )
    elif args.benchmark == 'databench':
        tasks = load_db_tasks(
            split=args.databench_split,
            limit=load_limit,
            cache_dir=args.databench_cache,
        )
    elif args.benchmark == 'wikitq4k':
        tasks = load_wikitq4k_tasks_wrapper(
            wikitq4k_root=args.wikitq4k_root,
            split=args.wikitq4k_split,
            limit=load_limit,
        )
    elif args.benchmark == 'wikitq':
        tasks = load_wikitq_tasks_wrapper(
            wikitq_root=args.wikitq_root,
            split=args.wikitq_split,
            limit=load_limit,
        )

    print(f'Loaded {len(tasks)} tasks.')
    if not tasks:
        print('No tasks found. Check benchmark path / HuggingFace connectivity.')
        sys.exit(1)

    # Apply random sampling or sequential slicing
    if args.random_sample:
        import random
        rng = random.Random(args.seed)
        if args.random_sample < len(tasks):
            tasks = rng.sample(tasks, args.random_sample)
        print(f'Randomly sampled {len(tasks)} tasks (seed={args.seed}).')
    else:
        tasks = tasks[args.start_idx: args.end_idx]
        print(f'Running tasks [{args.start_idx}:{args.end_idx}] → {len(tasks)} tasks.')

    from collections import Counter
    qtypes = Counter(t.get('qtype', 'N/A') for t in tasks)
    print('Question types:', dict(qtypes))

    run_experiment(
        tasks,
        benchmark=args.benchmark,
        output_dir=args.output_dir,
        debug=args.debug,
    )
