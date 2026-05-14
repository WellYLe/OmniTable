"""
QAQP Experiment Script for TQA-Bench.

Usage:
    python experiment.py --scale 32k --samples 50
    python experiment.py --scale 16k --samples 10 --qtype count
    python experiment.py --scale 32k --samples 1 --debug
"""
import os
import sys
import json
import time
import re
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

# Configure UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
try:
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Setup paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
AUTOPREP_ROOT = os.path.join(PROJECT_ROOT, 'AutoPrep')
AQPP_ROOT = os.path.join(PROJECT_ROOT, 'aqppp', 'aqppp')
TQABENCH_ROOT = os.path.join(os.path.dirname(PROJECT_ROOT), 'TQA-Bench')

for p in [AUTOPREP_ROOT, PROJECT_ROOT, AQPP_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from global_values import LLM_NAME
from QAQP.qaqp import QAQP

# Reproducibility
import random
random.seed(42)
np.random.seed(42)

# Map TQA-Bench qtype → answer_type for pipeline
QTYPE_TO_ANSWER_TYPE = {
    'count': 'number',
    'sum': 'number',
    'average': 'number',
    'difference': 'number',
    'correlation': 'bool',
    'row_match': 'free_form',
    'item_select': 'free_form',
}


def extract_answer(text):
    """Extract answer letter from text, compatible with TQA-Bench format."""
    if not isinstance(text, str):
        return ''
    patt = r'[Aa]nswer[:\s]*([A-F]+)'
    grps = re.findall(patt, text, re.IGNORECASE)
    if grps:
        return grps[-1].upper()
    # Try single letter match
    match = re.search(r'([A-D])', text)
    if match:
        return match.group(1).upper()
    return text.strip()[:1].upper() if text.strip() else ''


def load_tqabench_tasks(scale='32k', limit=50, qtype_filter=None, random_sample=False):
    """
    Load tasks from TQA-Bench symbolic dataset.

    Args:
        scale: Database scale ('8k', '16k', '32k', '64k', '128k')
        limit: Maximum number of tasks to return
        qtype_filter: Only include tasks of this question type
        random_sample: If True, load ALL matching tasks first, then randomly sample `limit` from them.
                       If False, return the first `limit` tasks in order (original behavior).

    Returns list of dicts:
        {db_name, scale, dbIdx, sampleIdx, questionIdx, qtype,
         question, rightIdx, choices, db_path}
    """
    task_db_path = os.path.join(TQABENCH_ROOT, 'symDataset', 'tasks', 'TableQA', 'dataset.sqlite')
    scaled_db_root = os.path.join(TQABENCH_ROOT, 'symDataset', 'scaledDB')

    if not os.path.exists(task_db_path):
        raise FileNotFoundError(f'Task DB not found: {task_db_path}')

    conn = sqlite3.connect(task_db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cur.fetchall()]

    tasks = []
    for db_name in tables:
        query = f"SELECT * FROM \"{db_name}\" WHERE scale=?"
        params = [scale]

        cur.execute(query, params)
        rows = cur.fetchall()

        for row in rows:
            # schema: scale, dbIdx, sampleIdx, questionIdx, qtype, question, rightIdx, A, B, C, D
            row_scale, dbIdx, sampleIdx, questionIdx, qtype, question, rightIdx = row[0:7]
            choices = list(row[7:11])

            if qtype_filter and qtype != qtype_filter:
                continue

            # Locate the actual database file
            db_path = os.path.join(scaled_db_root, row_scale, db_name, f'{dbIdx}.sqlite')
            if not os.path.exists(db_path):
                continue

            # Ground truth letter
            try:
                right_letter = chr(65 + int(str(rightIdx)[0]))
            except (ValueError, IndexError):
                right_letter = 'A'

            task_id = f'{db_name}_{row_scale}_{dbIdx}_{sampleIdx}_{questionIdx}'

            tasks.append({
                'task_id': task_id,
                'db_name': db_name,
                'scale': row_scale,
                'dbIdx': dbIdx,
                'sampleIdx': sampleIdx,
                'questionIdx': questionIdx,
                'qtype': qtype,
                'question': question,
                'rightIdx': rightIdx,
                'right_letter': right_letter,
                'choices': choices,
                'db_path': db_path,
            })

            if not random_sample and len(tasks) >= limit:
                conn.close()
                return tasks

    conn.close()

    if random_sample and len(tasks) > limit:
        tasks = random.sample(tasks, limit)

    return tasks


def run_experiment(tasks, output_dir='experiments/qaqp', max_retries=3, debug=False):
    """
    Run QAQP on all tasks.
    Outputs JSONL results, log file, and accuracy summary.
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    jsonl_path = os.path.join(output_dir, f'results_{timestamp}.jsonl')
    log_path = os.path.join(output_dir, f'log_{timestamp}.txt')
    summary_path = os.path.join(output_dir, f'summary_{timestamp}.md')

    results = []
    correct = 0
    total = 0
    errors = 0
    qtype_stats = {}  # qtype -> {correct, total}

    progress = tqdm(tasks, desc='QAQP Experiment', unit='task')

    for task in progress:
        task_id = task['task_id']
        question = task['question']
        choices = task['choices']
        right_letter = task['right_letter']
        qtype = task['qtype']
        db_path = task['db_path']

        # Format question with choices for the pipeline
        choices_str = '\n'.join([f'{chr(65+i)}) {c}' for i, c in enumerate(choices)])
        full_question = f'{question}\n\nChoices:\n{choices_str}'

        start_time = time.time()
        success = False
        process_log = None
        error_msg = ''

        answer_type = QTYPE_TO_ANSWER_TYPE.get(qtype, 'free_form')

        for attempt in range(max_retries):
            try:
                qaqp = QAQP(
                    llm_name=LLM_NAME,
                    logger_root=os.path.join(output_dir, 'logs'),
                    logger_file=f'qaqp_{task_id}.log'
                )
                process_log = qaqp.process(
                    db_path=db_path,
                    question=full_question,
                    choices=choices,
                    answer_type=answer_type,
                )
                success = True
                break
            except Exception as e:
                error_msg = str(e)
                if debug:
                    traceback.print_exc()
                time.sleep(1)

        elapsed = time.time() - start_time
        total += 1

        if success and process_log:
            pred_answer = process_log.get('final_answer', '')
            # Also try extracting from the answer text
            if not (len(pred_answer) == 1 and pred_answer in 'ABCD'):
                pred_answer = extract_answer(str(pred_answer))
        else:
            pred_answer = ''
            errors += 1

        is_correct = (pred_answer == right_letter)
        if is_correct:
            correct += 1

        # Per-type stats
        if qtype not in qtype_stats:
            qtype_stats[qtype] = {'correct': 0, 'total': 0}
        qtype_stats[qtype]['total'] += 1
        if is_correct:
            qtype_stats[qtype]['correct'] += 1

        # Record
        record = {
            'timestamp': datetime.now().isoformat(),
            'task_id': task_id,
            'db_name': task['db_name'],
            'scale': task['scale'],
            'qtype': qtype,
            'question': question,
            'choices': choices,
            'right_letter': right_letter,
            'pred_answer': pred_answer,
            'is_correct': is_correct,
            'elapsed_seconds': round(elapsed, 2),
            'error': error_msg if not success else '',
        }
        results.append(record)

        # Write JSONL
        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

        # Write log
        status = 'OK' if success else 'FAIL'
        acc = correct / total if total > 0 else 0
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(
                f'[{record["timestamp"]}] {task_id} | {qtype} | '
                f'Pred:{pred_answer} GT:{right_letter} | '
                f'{"CORRECT" if is_correct else "WRONG"} | '
                f'{elapsed:.1f}s | {status}\n'
            )

        progress.set_postfix({
            'acc': f'{acc:.2%}',
            'done': f'{total}/{len(tasks)}',
            'err': errors
        })

        if debug and total >= 3:
            print('\n[Debug mode] Stopping after 3 tasks.')
            break

    # Generate summary
    overall_acc = correct / total if total > 0 else 0
    valid_total = total - errors
    valid_acc = correct / valid_total if valid_total > 0 else 0

    summary = f"""# QAQP Experiment Summary

**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**LLM**: {LLM_NAME}
**Scale**: {tasks[0]['scale'] if tasks else 'N/A'}

## Overall Results
- Total tasks: {total}
- Correct: {correct}
- Errors: {errors}
- Overall accuracy: {overall_acc:.2%}
- Valid accuracy (excl. errors): {valid_acc:.2%}

## Per Question Type
| Type | Correct | Total | Accuracy |
|------|---------|-------|----------|
"""
    for qtype in sorted(qtype_stats.keys()):
        s = qtype_stats[qtype]
        type_acc = s['correct'] / s['total'] if s['total'] > 0 else 0
        summary += f'| {qtype} | {s["correct"]} | {s["total"]} | {type_acc:.2%} |\n'

    summary += f"""
## Files
- Results: `{jsonl_path}`
- Log: `{log_path}`
"""

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary)

    print(f'\n{summary}')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='QAQP Experiment on TQA-Bench')
    parser.add_argument('--scale', type=str, default='32k',
                        choices=['8k', '16k', '32k', '64k', '128k'],
                        help='Database scale to test')
    parser.add_argument('--samples', type=int, default=50,
                        help='Maximum number of tasks to run')
    parser.add_argument('--qtype', type=str, default=None,
                        choices=['row_match', 'item_select', 'count', 'sum',
                                 'average', 'difference', 'correlation'],
                        help='Filter by question type')
    parser.add_argument('--output_dir', type=str, default='experiments/qaqp',
                        help='Output directory for results')
    parser.add_argument('--random_sample', action='store_true',
                        help='Randomly sample tasks instead of taking first N in order')
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode: run only 3 tasks with verbose output')
    parser.add_argument('--llm', type=str, default=None,
                        help='Override LLM name')
    args = parser.parse_args()

    if args.llm:
        LLM_NAME = args.llm

    print(f'Loading TQA-Bench tasks (scale={args.scale}, limit={args.samples}, qtype={args.qtype}, random={args.random_sample})...')
    tasks = load_tqabench_tasks(
        scale=args.scale,
        limit=args.samples,
        qtype_filter=args.qtype,
        random_sample=args.random_sample,
    )
    print(f'Loaded {len(tasks)} tasks.')

    if not tasks:
        print('No tasks found. Check that TQA-Bench symDataset is available.')
        sys.exit(1)

    # Count by type
    type_counts = {}
    for t in tasks:
        type_counts[t['qtype']] = type_counts.get(t['qtype'], 0) + 1
    print(f'Question types: {json.dumps(type_counts)}')

    results = run_experiment(
        tasks,
        output_dir=args.output_dir,
        debug=args.debug
    )
