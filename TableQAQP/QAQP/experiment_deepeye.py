"""
DeepEye-SQL Baseline Experiment Script — runs DeepEye-SQL (Schema Linking + SQL Generation
+ SQL Revision) on TQA-Bench, LongTableBench, DataBench, WikiTQ, WikiTQ-4k.

Pipeline: Schema Linking → SQL Generation → SQL Revision → Execute → Extract Answer

Usage:
    python experiment_deepeye.py --benchmark tqa --scale 32k --samples 50
    python experiment_deepeye.py --benchmark ltb --ltb_root "..." --split single --scale 32k --samples 50
    python experiment_deepeye.py --benchmark databench --databench_split semeval_dev --samples 50
    python experiment_deepeye.py --benchmark wikitq --wikitq_split unseen --samples 50
    python experiment_deepeye.py --benchmark wikitq4k --samples 50
"""
import os
import sys
import json
import time
import copy
import argparse
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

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
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
AUTOPREP_PATH = os.path.join(PROJECT_ROOT, 'AutoPrep')
DEEPEYE_ROOT = os.path.join(os.path.dirname(PROJECT_ROOT), 'DeepEye-SQL')

for _p in [DEEPEYE_ROOT, AUTOPREP_PATH, PROJECT_ROOT, CURRENT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Python 3.9 compatibility: DeepEye-SQL uses `import tomllib` (3.11+)
if sys.version_info < (3, 11):
    try:
        import tomllib  # noqa: F401
    except ModuleNotFoundError:
        import tomli as tomllib
        sys.modules['tomllib'] = tomllib

# --- QAQP imports ---
from global_values import LLM_NAME, KEY_FILE, OPENAI_BASE_URL
from experiment_multi import (
    load_tqabench_tasks, load_ltb_tasks, load_db_tasks,
    load_wikitq4k_tasks_wrapper, load_wikitq_tasks_wrapper,
    check_correct, check_correct_wikitq,
)
from benchmarks.answer_matcher import check_ltb_correct

# --- DeepEye-SQL imports ---
from app.config.config import LLMConfig
from app.llm import LLM
from app.db_utils import (
    load_database_schema_dict, execute_sql, filter_used_database_schema, SQLExecutionResult,
)
from app.services import configure_schema_service
from app.dataset import DataItem
from app.pipeline.schema_linking.linkers import DirectLinker, ReversedLinker, ValueLinker
from app.pipeline.schema_linking.utils import merge_schema_linking_results
from app.pipeline.sql_generation.generators import DCGenerator, SkeletonGenerator, ICLGenerator
from app.pipeline.sql_revision.checkers import SyntaxChecker, ResultChecker


# ---------------------------------------------------------------------------
# LLM & Pipeline initialization
# ---------------------------------------------------------------------------

def _read_api_key():
    key_path = os.path.join(CURRENT_DIR, KEY_FILE)
    if not os.path.exists(key_path):
        key_path = os.path.join(AUTOPREP_PATH, KEY_FILE)
    with open(key_path, 'r') as f:
        return f.readline().strip()


def build_pipeline(sampling_budget=3):
    """Build all DeepEye-SQL pipeline components."""
    api_key = _read_api_key()
    base_url = OPENAI_BASE_URL or 'https://api.deepseek.com/v1'

    llm_config = LLMConfig(
        model=LLM_NAME,
        base_url=base_url,
        api_key=api_key,
        max_tokens=4096,
        max_request_n=1,
        temperature=0.7,
        api_type="openai",
        max_model_len=64000,
    )
    llm = LLM(llm_config)

    configure_schema_service(max_value_example_length=100)

    linkers = {
        'direct': DirectLinker(extractor_max_retry=3),
        'reversed': ReversedLinker(extractor_max_retry=3),
        'value': ValueLinker(value_distance_threshold=0.05, extractor_max_retry=3),
    }

    # Locate few-shot examples file
    fewshot_path = os.path.join(CURRENT_DIR, 'few_shot_examples', 'wikitq_fewshot.json')
    if not os.path.exists(fewshot_path):
        fewshot_path = None

    generators = {
        'dc': DCGenerator(extractor_max_retry=3),
        'skeleton': SkeletonGenerator(extractor_max_retry=3),
        'icl': ICLGenerator(few_shot_examples_path=fewshot_path, extractor_max_retry=3),
    }
    checkers = [
        SyntaxChecker(extractor_max_retry=3),
        ResultChecker(extractor_max_retry=3),
    ]

    return llm, linkers, generators, checkers, sampling_budget


# ---------------------------------------------------------------------------
# Task → DataItem conversion
# ---------------------------------------------------------------------------

def task_to_dataitem(task, idx):
    """Convert a QAQP benchmark task dict to a DeepEye-SQL DataItem."""
    db_path = task['db_path']
    database_schema = load_database_schema_dict(db_path)

    question = task['question']
    choices = task.get('choices')
    if choices:
        choices_str = '  '.join(f'{chr(65+i)}) {c}' for i, c in enumerate(choices))
        question = f"{question}\nChoices: {choices_str}"

    data_item = DataItem(
        question_id=idx,
        question=question,
        evidence="",
        gold_sql="",
        difficulty="",
        database_id=os.path.basename(db_path).replace('.sqlite', '').replace('.db', ''),
        database_path=db_path,
        database_schema=database_schema,
    )
    # Skip Value Retrieval: set its output fields directly
    data_item.database_schema_after_value_retrieval = copy.deepcopy(database_schema)
    data_item.retrieved_values = {}
    data_item.question_keywords = []
    data_item.total_time = 0.0
    data_item.total_llm_cost = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return data_item


# ---------------------------------------------------------------------------
# Per-item pipeline execution
# ---------------------------------------------------------------------------

def run_deepeye_pipeline(data_item, llm, linkers, generators, checkers, sampling_budget, debug=False):
    """Run Schema Linking → SQL Generation → SQL Revision on one DataItem.
    Returns (exec_result, sql_used, all_candidates, token_usage).
    """
    total_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _acc_tokens(tokens):
        total_tokens["prompt_tokens"] += tokens.get("prompt_tokens", 0)
        total_tokens["completion_tokens"] += tokens.get("completion_tokens", 0)
        total_tokens["total_tokens"] += tokens.get("total_tokens", 0)

    # --- Stage 1: Schema Linking ---
    linking_results = []
    for name, linker in linkers.items():
        try:
            if name == 'value':
                result, tokens = linker.link(data_item, llm)
            else:
                result, tokens = linker.link(data_item, llm, sampling_budget)
            _acc_tokens(tokens)
            if result is not None:
                linking_results.append(result)
        except Exception as e:
            if debug:
                print(f'  [schema_linking/{name} error] {e}')

    if linking_results:
        merged = merge_schema_linking_results(linking_results)
        data_item.final_linked_tables_and_columns = merged
        data_item.database_schema_after_schema_linking = filter_used_database_schema(
            data_item.database_schema_after_value_retrieval, merged
        )
    else:
        data_item.database_schema_after_schema_linking = data_item.database_schema_after_value_retrieval

    # --- Stage 2: SQL Generation ---
    all_candidates = []
    for name, generator in generators.items():
        try:
            candidates, tokens = generator.generate(data_item, llm, sampling_budget)
            _acc_tokens(tokens)
            if candidates:
                all_candidates.extend(candidates)
        except Exception as e:
            if debug:
                print(f'  [sql_generation/{name} error] {e}')

    if not all_candidates:
        return None, None, [], total_tokens

    data_item.sql_candidates = all_candidates

    # --- Stage 3: SQL Revision ---
    revised_candidates = []
    for sql in all_candidates:
        current_sql = sql
        for checker in checkers:
            try:
                current_sql, tokens = checker.check_and_revise(
                    current_sql, data_item, llm, sampling_budget=1
                )
                _acc_tokens(tokens)
            except Exception:
                pass
        revised_candidates.append(current_sql)

    # --- Execute and pick first successful result ---
    for sql in revised_candidates:
        try:
            result = execute_sql(data_item.database_path, sql, timeout=30)
            if result.result_type == "success" and result.result_rows:
                return result, sql, revised_candidates, total_tokens
        except Exception:
            pass

    # Fallback: try unrevised candidates
    for sql in all_candidates:
        try:
            result = execute_sql(data_item.database_path, sql, timeout=30)
            if result.result_type == "success" and result.result_rows:
                return result, sql, all_candidates, total_tokens
        except Exception:
            pass

    return None, None, revised_candidates, total_tokens


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_answer(exec_result, task):
    """Convert SQLExecutionResult to a string answer for evaluation."""
    if exec_result is None or exec_result.result_type != "success":
        return ""

    rows = exec_result.result_rows
    if not rows:
        return ""

    answer_type = task.get('answer_type', 'free_form')

    if answer_type == 'choice':
        choices = task.get('choices', [])
        if rows and rows[0]:
            val = str(rows[0][0]).strip()
            val_lower = val.lower()
            # Exact match
            for i, choice in enumerate(choices):
                if val_lower == str(choice).lower().strip():
                    return chr(65 + i)
            # Substring match: SQL result contained in choice or vice versa
            for i, choice in enumerate(choices):
                choice_lower = str(choice).lower().strip()
                if val_lower and choice_lower:
                    if val_lower in choice_lower or choice_lower in val_lower:
                        return chr(65 + i)
            # Numeric match with tolerance
            try:
                val_num = float(val.replace(',', ''))
                for i, choice in enumerate(choices):
                    try:
                        choice_num = float(str(choice).replace(',', '').strip())
                        if choice_num == 0:
                            if abs(val_num) < 1e-6:
                                return chr(65 + i)
                        elif abs(val_num - choice_num) / abs(choice_num) < 0.01:
                            return chr(65 + i)
                    except (ValueError, TypeError):
                        pass
            except (ValueError, TypeError):
                pass
            return val

    if len(rows) == 1 and len(rows[0]) == 1:
        v = rows[0][0]
        return str(v) if v is not None else ""
    elif len(rows) == 1:
        vals = [str(v) for v in rows[0] if v is not None]
        return ', '.join(vals) if vals else ""
    else:
        vals = [str(row[0]) for row in rows if row and row[0] is not None]
        if len(vals) == 1:
            return vals[0]
        return ', '.join(vals)


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_experiment(tasks, benchmark, output_dir, sampling_budget=3, debug=False, max_retries=2):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    jsonl_path = os.path.join(output_dir, f'deepeye_{benchmark}_results_{timestamp}.jsonl')
    summary_path = os.path.join(output_dir, f'deepeye_{benchmark}_summary_{timestamp}.md')

    llm, linkers, generators, checkers, budget = build_pipeline(sampling_budget)

    results = []
    correct = 0
    total = 0
    errors = 0

    for idx, task in enumerate(tqdm(tasks, desc=f'Running DeepEye-SQL on {benchmark}')):
        task_id = task['task_id']
        gold = task['answer']
        answer_type = task.get('answer_type', 'free_form')

        if debug:
            print(f'\n[{task_id}] {task["question"][:100]}')
            print(f'  gold={gold}  answer_type={answer_type}')

        pred = ""
        sql_used = None
        attempt_errors = []
        token_usage = {}
        elapsed = 0.0

        for attempt in range(max_retries):
            try:
                t0 = time.time()
                data_item = task_to_dataitem(task, idx)
                exec_result, sql_used, candidates, token_usage = run_deepeye_pipeline(
                    data_item, llm, linkers, generators, checkers, budget, debug=debug
                )
                pred = extract_answer(exec_result, task)
                elapsed = time.time() - t0
                break
            except Exception as e:
                tb = traceback.format_exc()
                attempt_errors.append(tb)
                if debug:
                    print(f'  [attempt {attempt+1} error] {e}')
                time.sleep(1)

        if pred is None:
            pred = ""

        if not pred and not attempt_errors:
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
            'sql_used': sql_used,
            'correct': is_correct,
            'answer_type': answer_type,
            'qtype': task.get('qtype', ''),
            'elapsed_seconds': elapsed,
            'token_usage': token_usage,
            'attempt_errors': attempt_errors,
        }
        results.append(record)

        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

        if debug:
            status = 'CORRECT' if is_correct else 'WRONG'
            print(f'  pred={repr(pred)}  sql={sql_used}  [{status}]')

    # --- Summary ---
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

    # Aggregate tokens
    agg_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    total_elapsed = 0.0
    for r in results:
        tu = r.get('token_usage') or {}
        for k in agg_tokens:
            agg_tokens[k] += tu.get(k, 0)
        total_elapsed += r.get('elapsed_seconds', 0)

    summary_lines = [
        f'# DeepEye-SQL Experiment — {benchmark}',
        f'**Date**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'**LLM**: {LLM_NAME}',
        f'**Pipeline**: Schema Linking + SQL Generation + SQL Revision (budget={sampling_budget})',
        '',
        '## Overall Results',
        f'- Total tasks: {total}',
        f'- Correct: {correct}',
        f'- Errors (no SQL executed): {errors}',
        f'- Overall accuracy: {overall_acc:.2%}',
        f'- Valid accuracy (excl. errors): {valid_acc:.2%}',
        '',
        '## Per Question-Type Breakdown',
    ]
    for qt, s in sorted(qtype_stats.items()):
        acc = s['correct'] / s['total'] if s['total'] > 0 else 0
        summary_lines.append(f'- {qt}: {s["correct"]}/{s["total"]} = {acc:.2%}')

    summary_lines.extend([
        '',
        '## Token & Timing Summary',
        f'- Total prompt tokens: {agg_tokens["prompt_tokens"]:,}',
        f'- Total completion tokens: {agg_tokens["completion_tokens"]:,}',
        f'- Total tokens: {agg_tokens["total_tokens"]:,}',
        f'- Total elapsed: {total_elapsed:.1f}s',
        f'- Avg per task: {total_elapsed/total:.1f}s' if total > 0 else '',
    ])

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
    p = argparse.ArgumentParser(description='DeepEye-SQL baseline experiment runner')
    p.add_argument('--benchmark', choices=['tqa', 'ltb', 'databench', 'wikitq', 'wikitq4k'], required=True)
    # TQA-Bench
    p.add_argument('--scale', default='32k')
    p.add_argument('--qtype', default=None)
    # LongTableBench
    p.add_argument('--ltb_root', default=r'C:/Users/11326/Desktop/Data agent/LongTableBench')
    p.add_argument('--split', default='single', choices=['single', 'multi'])
    # DataBench
    p.add_argument('--databench_split', default='semeval_dev',
                   choices=['train', 'semeval_train', 'semeval_dev', 'semeval_test'])
    p.add_argument('--databench_cache', default=None)
    # WikiTQ-4k
    p.add_argument('--wikitq4k_root',
                   default=r'C:/Users/11326/Desktop/Data agent/AixelAsk/dataset/WikiTQ-4k')
    p.add_argument('--wikitq4k_split', default='test',
                   choices=['train', 'valid', 'test', 'test&valid', 'all'])
    # WikiTQ
    p.add_argument('--wikitq_root',
                   default=r'C:/Users/11326/Desktop/Data agent/ReAcTable/dataset/WikiTableQuestions')
    p.add_argument('--wikitq_split', default='unseen', choices=['unseen', 'seen'])
    # Common
    p.add_argument('--samples', type=int, default=999999)
    p.add_argument('--start_idx', '--offset', type=int, default=0)
    p.add_argument('--end_idx', type=int, default=None)
    p.add_argument('--random_sample', action='store_true',
                   help='Randomly sample tasks instead of taking first N in order '
                        '(loads ALL matching tasks, then samples --samples from them)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--sampling_budget', type=int, default=3,
                   help='Per-generator sampling budget (default: 3, total candidates = 3x this)')
    p.add_argument('--output_dir', default='experiments/deepeye_sql')
    p.add_argument('--debug', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    random_sample = args.random_sample
    print(f'Method    : DeepEye-SQL (text-to-sql baseline)')
    print(f'Benchmark : {args.benchmark}')
    print(f'LLM       : {LLM_NAME}')
    print(f'Budget    : {args.sampling_budget} per generator')
    print(f'Samples   : {args.samples} (offset={args.start_idx}, random={random_sample}, seed={args.seed})')
    print(f'Output    : {args.output_dir}')

    load_limit = 999999 if random_sample else (args.end_idx if args.end_idx else args.samples)

    if args.benchmark == 'tqa':
        tasks = load_tqabench_tasks(scale=args.scale, limit=load_limit, qtype_filter=args.qtype)
    elif args.benchmark == 'ltb':
        tasks = load_ltb_tasks(ltb_root=args.ltb_root, split=args.split, scale=args.scale, limit=load_limit)
    elif args.benchmark == 'databench':
        tasks = load_db_tasks(split=args.databench_split, limit=load_limit, cache_dir=args.databench_cache)
    elif args.benchmark == 'wikitq4k':
        tasks = load_wikitq4k_tasks_wrapper(
            wikitq4k_root=args.wikitq4k_root, split=args.wikitq4k_split, limit=load_limit)
    elif args.benchmark == 'wikitq':
        tasks = load_wikitq_tasks_wrapper(
            wikitq_root=args.wikitq_root, split=args.wikitq_split, limit=load_limit)

    print(f'Loaded {len(tasks)} tasks.')
    if not tasks:
        print('No tasks found. Check benchmark path / HuggingFace connectivity.')
        sys.exit(1)

    # Apply random sampling or sequential slicing
    if random_sample:
        import random
        random.seed(args.seed)
        print(f'Total available tasks: {len(tasks)}, randomly sampling {args.samples} (seed={args.seed})...')
        if len(tasks) > args.samples:
            tasks = random.sample(tasks, args.samples)
    else:
        tasks = tasks[args.start_idx: args.end_idx]
        print(f'Running tasks [{args.start_idx}:{args.end_idx}] -> {len(tasks)} tasks.')

    from collections import Counter
    qtypes = Counter(t.get('qtype', 'N/A') for t in tasks)
    print('Question types:', dict(qtypes))

    run_experiment(
        tasks,
        benchmark=args.benchmark,
        output_dir=args.output_dir,
        sampling_budget=args.sampling_budget,
        debug=args.debug,
    )
