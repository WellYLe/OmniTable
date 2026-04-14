"""
TableZoomer on DataBench — using QAQP experiment framework for evaluation.

Usage:
    python experiment_tablezoomer.py --samples 50
    python experiment_tablezoomer.py --databench_split semeval_dev --samples 100
    python experiment_tablezoomer.py --databench_split semeval_dev --samples 50 --offset 20
    python experiment_tablezoomer.py --vote --vote_k 3 --samples 50
"""
import os
import sys
import json
import time
import tempfile
import argparse
import traceback
from datetime import datetime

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

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)                    # TableQAQP
AGENT_ROOT = os.path.dirname(PROJECT_ROOT)                     # Data agent
TABLEZOOMER_ROOT = os.path.join(AGENT_ROOT, 'TableZoomer')
METAGPT_PATH = os.path.join(TABLEZOOMER_ROOT, 'MetaGPT')

for _p in [TABLEZOOMER_ROOT, METAGPT_PATH, CURRENT_DIR, PROJECT_ROOT]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Reuse QAQP evaluation helpers
from experiment_multi import check_correct, normalize_answer

# TableZoomer
from table_agent import TableZoomer
from postprocess import response_format


# ---------------------------------------------------------------------------
# DataBench loader — returns tasks with CSV paths (not SQLite)
# ---------------------------------------------------------------------------

_SPLITS = {
    'train':         ('qa',       'train'),
    'semeval_train': ('semeval',  'train'),
    'semeval_dev':   ('semeval',  'dev'),
    'semeval_test':  ('semeval',  'test'),
}

_HF_REPO = 'cardiffnlp/databench'


def _infer_answer_type(answer_raw) -> str:
    if answer_raw is None:
        return 'free_form'
    s = str(answer_raw).strip()
    if s.startswith('['):
        return 'list'
    if s.lower() in ('true', 'false'):
        return 'bool'
    try:
        float(s.replace(',', ''))
        return 'number'
    except ValueError:
        pass
    return 'free_form'


def load_databench_tasks_csv(split='semeval_dev', limit=None, cache_dir=None,
                             csv_root=None):
    """
    Load DataBench tasks with CSV table paths for TableZoomer.
    Downloads parquet from HuggingFace and saves as CSV.
    """
    import pandas as pd
    from datasets import load_dataset

    assert split in _SPLITS, f'split must be one of {list(_SPLITS.keys())}'
    hf_name, hf_split = _SPLITS[split]
    qa_ds = load_dataset(_HF_REPO, name=hf_name, split=hf_split,
                         cache_dir=cache_dir)

    if csv_root is None:
        csv_root = os.path.join(tempfile.gettempdir(), 'tablezoomer_databench')
    os.makedirs(csv_root, exist_ok=True)

    csv_cache: dict = {}
    tasks = []

    for i, row in enumerate(qa_ds):
        ds_id = row['dataset']
        question = row.get('question', '')
        answer_raw = row.get('answer', None)
        answer_type = _infer_answer_type(answer_raw)

        # Build CSV if not cached
        if ds_id not in csv_cache:
            csv_dir = os.path.join(csv_root, ds_id)
            csv_path = os.path.join(csv_dir, 'all.csv')
            if not os.path.exists(csv_path):
                parquet_url = f'hf://datasets/{_HF_REPO}/data/{ds_id}/all.parquet'
                try:
                    df = pd.read_parquet(parquet_url)
                    os.makedirs(csv_dir, exist_ok=True)
                    df.to_csv(csv_path, index=False)
                except Exception as e:
                    print(f'[DataBench] Warning: could not load {parquet_url}: {e}')
                    continue
            csv_cache[ds_id] = csv_path

        tasks.append({
            'task_id':      f'DB-{split}-{i}',
            'question':     question,
            'answer':       str(answer_raw) if answer_raw is not None else '',
            'answer_type':  answer_type,
            'dataset_id':   ds_id,
            'csv_path':     csv_cache[ds_id],
            'benchmark':    'databench',
        })

        if limit and len(tasks) >= limit:
            break

    return tasks


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_experiment(tasks, output_dir, config_file, react_round=5,
                   vote=False, vote_k=1, debug=False, run_tag=''):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    vote_tag = f'_vote{vote_k}' if vote and vote_k > 1 else ''
    name = f'tablezoomer_databench_{run_tag}{vote_tag}_{timestamp}'
    jsonl_path = os.path.join(output_dir, f'{name}_results.jsonl')
    summary_path = os.path.join(output_dir, f'{name}_summary.md')

    # Table schema cache dir
    schema_dir = os.path.join(output_dir, 'table_schemas')
    os.makedirs(schema_dir, exist_ok=True)

    # Init TableZoomer — must chdir because its config uses relative paths
    original_cwd = os.getcwd()
    os.chdir(TABLEZOOMER_ROOT)
    pipe = TableZoomer(config_file=config_file, max_react_round=react_round)
    os.chdir(original_cwd)

    results = []
    correct = 0
    total = 0
    errors = 0

    for task in tqdm(tasks, desc='Running TableZoomer on DataBench'):
        task_id = task['task_id']
        question = task['question']
        gold = task['answer']
        answer_type = task['answer_type']
        csv_path = task['csv_path']
        ds_id = task['dataset_id']

        table_desc_file = os.path.join(schema_dir, f'{ds_id}.json')

        if debug:
            print(f'\n[{task_id}] {question[:100]}')
            print(f'  gold={gold}  answer_type={answer_type}')

        pred = None
        elapsed = 0
        attempt_errors = []

        try:
            t0 = time.time()
            if vote and vote_k > 1:
                response, log_item = pipe.simple_voting(
                    question, csv_path, table_desc_file, k=vote_k)
            else:
                response, log_item = pipe.execute_qa(
                    question, csv_path, table_desc_file)
            elapsed = time.time() - t0

            # Post-process answer
            try:
                pred = response_format(question, response)
            except Exception:
                pred = response
        except Exception as e:
            tb = traceback.format_exc()
            attempt_errors.append(tb)
            errors += 1
            if debug:
                print(f'  [ERROR] {e}')

        if pred is None:
            pred = ''

        is_correct = check_correct(str(pred), gold, answer_type)
        if is_correct:
            correct += 1
        total += 1

        record = {
            'task_id':        task_id,
            'dataset_id':     ds_id,
            'question':       question,
            'gold':           gold,
            'pred':           str(pred),
            'pred_raw':       response if 'response' in dir() else '',
            'correct':        is_correct,
            'answer_type':    answer_type,
            'elapsed_seconds': round(elapsed, 2),
            'attempt_errors': attempt_errors,
        }
        results.append(record)

        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

        status = 'CORRECT' if is_correct else 'WRONG'
        acc_so_far = correct / total if total > 0 else 0
        print(f'  [{task_id}] {status}  pred={repr(str(pred)[:80])}  '
              f'gold={repr(gold[:80])}  running_acc={acc_so_far:.2%}')

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    type_stats = {}
    for r in results:
        at = r['answer_type']
        type_stats.setdefault(at, {'correct': 0, 'total': 0})
        type_stats[at]['total'] += 1
        if r['correct']:
            type_stats[at]['correct'] += 1

    overall_acc = correct / total if total > 0 else 0
    valid_total = total - errors
    valid_acc = correct / valid_total if valid_total > 0 else 0

    total_time = sum(r['elapsed_seconds'] for r in results)

    lines = [
        f'# TableZoomer Experiment — DataBench',
        f'**Date**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'**Config**: {config_file}',
        f'**Vote**: {"k=" + str(vote_k) if vote else "off"}',
        '',
        '## Overall Results',
        f'- Total tasks: {total}',
        f'- Correct: {correct}',
        f'- Errors (no pred): {errors}',
        f'- Overall accuracy: {overall_acc:.2%}',
        f'- Valid accuracy (excl. errors): {valid_acc:.2%}',
        f'- Total elapsed: {total_time:.1f}s',
        '',
        '## Per Answer-Type Breakdown',
    ]
    for at, s in sorted(type_stats.items()):
        acc = s['correct'] / s['total'] if s['total'] > 0 else 0
        lines.append(f'- {at}: {s["correct"]}/{s["total"]} = {acc:.2%}')

    # Per dataset breakdown
    ds_stats = {}
    for r in results:
        ds = r['dataset_id']
        ds_stats.setdefault(ds, {'correct': 0, 'total': 0})
        ds_stats[ds]['total'] += 1
        if r['correct']:
            ds_stats[ds]['correct'] += 1

    lines.extend(['', '## Per Dataset Breakdown'])
    for ds, s in sorted(ds_stats.items()):
        acc = s['correct'] / s['total'] if s['total'] > 0 else 0
        lines.append(f'- {ds}: {s["correct"]}/{s["total"]} = {acc:.2%}')

    summary_text = '\n'.join(lines)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)

    print('\n' + summary_text)
    print(f'\nResults: {jsonl_path}')
    print(f'Summary: {summary_path}')
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='TableZoomer on DataBench (QAQP eval)')
    p.add_argument('--databench_split', default='semeval_dev',
                   choices=['train', 'semeval_train', 'semeval_dev', 'semeval_test'])
    p.add_argument('--samples', type=int, default=50)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--config', default='agent_config/example.yaml',
                   help='TableZoomer config YAML (relative to TableZoomer root)')
    p.add_argument('--react_round', type=int, default=5)
    p.add_argument('--vote', action='store_true')
    p.add_argument('--vote_k', type=int, default=3)
    p.add_argument('--output_dir', default='experiments/tablezoomer')
    p.add_argument('--databench_cache', default=None)
    p.add_argument('--csv_root', default=None,
                   help='Where to cache CSV files (default: system temp)')
    p.add_argument('--debug', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    total_needed = args.offset + args.samples
    print(f'Split     : {args.databench_split}')
    print(f'Samples   : {args.samples} (offset={args.offset})')
    print(f'Config    : {args.config}')
    print(f'Vote      : {"k=" + str(args.vote_k) if args.vote else "off"}')
    print(f'Output    : {args.output_dir}')

    tasks = load_databench_tasks_csv(
        split=args.databench_split,
        limit=total_needed,
        cache_dir=args.databench_cache,
        csv_root=args.csv_root,
    )

    tasks = tasks[args.offset:]
    if args.samples:
        tasks = tasks[:args.samples]

    run_tag = args.databench_split
    if args.offset:
        run_tag = f'{run_tag}_from{args.offset}'

    print(f'Loaded {len(tasks)} tasks.')
    if not tasks:
        print('No tasks found. Check HuggingFace connectivity.')
        sys.exit(1)

    from collections import Counter
    type_dist = Counter(t['answer_type'] for t in tasks)
    print('Answer types:', dict(type_dist))

    run_experiment(
        tasks,
        output_dir=args.output_dir,
        config_file=args.config,
        react_round=args.react_round,
        vote=args.vote,
        vote_k=args.vote_k,
        debug=args.debug,
        run_tag=run_tag,
    )
