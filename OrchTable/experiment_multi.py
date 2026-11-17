"""
Unified OrchTable experiment script for table question answering benchmarks.

Usage:
    # TQA-Bench (original)
    python experiment_multi.py --benchmark tqa --scale 32k --samples 50

    # LongTableBench
    python experiment_multi.py --benchmark ltb --ltb_root "data/LongTableBench" --split single --scale 32k --samples 50

    # DataBench (requires: pip install datasets)
    python experiment_multi.py --benchmark databench --samples 50
    python experiment_multi.py --benchmark databench --databench_split semeval_dev --samples 100

    # WikiTQ
    python experiment_multi.py --benchmark wikitq --samples 50

    # Disable FSM router
    python experiment_multi.py --benchmark tqa --scale 32k --no-fsm
"""
import os
import sys
import json
import time
import re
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

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_PARENT = os.path.dirname(CURRENT_DIR)
if PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, PACKAGE_PARENT)

from OrchTable.global_values import LLM_NAME
from OrchTable.paths import (
    LONGTABLEBENCH_ROOT, TQABENCH_ROOT, TPCH_DB, TPCH_ROOT,
    WIKITQ4K_ROOT, WIKITQ_ROOT,
)
from OrchTable.omnitable import OmniTable

# ---------------------------------------------------------------------------
# Benchmark loaders
# ---------------------------------------------------------------------------

def load_tqabench_tasks(scale='32k', limit=50, qtype_filter=None):
    """Load tasks from TQA-Bench (mirrors experiment.py exactly)."""
    import sqlite3
    task_db_path = os.path.join(str(TQABENCH_ROOT), 'symDataset', 'tasks', 'TableQA', 'dataset.sqlite')
    scaled_db_root = os.path.join(str(TQABENCH_ROOT), 'symDataset', 'scaledDB')

    if not os.path.exists(task_db_path):
        raise FileNotFoundError(f'TQA-Bench task DB not found: {task_db_path}')

    conn = sqlite3.connect(task_db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cur.fetchall()]

    tasks = []
    for db_name in tables:
        query = f'SELECT * FROM "{db_name}" WHERE scale=?'
        params = [scale]
        cur.execute(query, params)
        rows = cur.fetchall()

        for row in rows:
            # schema: scale, dbIdx, sampleIdx, questionIdx, qtype, question, rightIdx, A, B, C, D
            row_scale, dbIdx, sampleIdx, questionIdx, qtype, question, rightIdx = row[0:7]
            choices = list(row[7:11])

            if qtype_filter and qtype != qtype_filter:
                continue

            db_path = os.path.join(scaled_db_root, row_scale, db_name, f'{dbIdx}.sqlite')
            if not os.path.exists(db_path):
                continue

            try:
                right_letter = chr(65 + int(str(rightIdx)[0]))
            except (ValueError, IndexError):
                right_letter = 'A'

            task_id = f'{db_name}_{row_scale}_{dbIdx}_{sampleIdx}_{questionIdx}'
            tasks.append({
                'benchmark':    'tqa',
                'task_id':      task_id,
                'db_name':      db_name,
                'scale':        row_scale,
                'dbIdx':        dbIdx,
                'sampleIdx':    sampleIdx,
                'questionIdx':  questionIdx,
                'qtype':        qtype,
                'question':     question,
                'rightIdx':     rightIdx,
                'answer':       right_letter,
                'answer_type':  'choice',
                'choices':      choices,
                'db_path':      db_path,
                'table_name':   None,
            })

            if len(tasks) >= limit:
                conn.close()
                return tasks

    conn.close()
    return tasks


def load_ltb_tasks(ltb_root, split='single', scale='32k', limit=50):
    """Load tasks from LongTableBench.

    Args:
        split: 'single' or 'multi' (table kind)
        scale: '32k' or '16k'
    """
    sys.path.insert(0, CURRENT_DIR)
    from OrchTable.benchmarks.longtablebench_loader import load_longtablebench_tasks
    return load_longtablebench_tasks(
        ltb_root=ltb_root,
        split=scale,   # loader's 'split' param = scale (32k/16k)
        kind=split,    # loader's 'kind' param = single/multi
        limit=limit,
    )


def load_db_tasks(split='semeval_dev', limit=50, cache_dir=None):
    """Load tasks from DataBench (HuggingFace cardiffnlp/databench)."""
    sys.path.insert(0, CURRENT_DIR)
    from OrchTable.benchmarks.databench_loader import load_databench_tasks
    return load_databench_tasks(split=split, limit=limit, cache_dir=cache_dir)


def load_tpch_tasks_wrapper(tpch_root, db_path, limit=50, force_aqp=False,
                            sample_budget=2000, aqp_max_rows=500000):
    """Load tasks from TPC-H benchmark."""
    sys.path.insert(0, CURRENT_DIR)
    from OrchTable.benchmarks.tpch_loader import load_tpch_tasks
    return load_tpch_tasks(tpch_root=tpch_root, db_path=db_path, limit=limit,
                           force_aqp=force_aqp, sample_budget=sample_budget,
                           aqp_max_rows=aqp_max_rows)


def load_wikitq_tasks_wrapper(wikitq_root, split='unseen', limit=50):
    """Load tasks from WikiTableQuestions."""
    sys.path.insert(0, CURRENT_DIR)
    from OrchTable.benchmarks.wikitq_loader import load_wikitq_tasks
    return load_wikitq_tasks(wikitq_root=wikitq_root, split=split, limit=limit)


def load_wikitq4k_tasks_wrapper(wikitq4k_root, split='test', limit=50):
    """Load tasks from WikiTQ-4k (JSONL with inline table_text)."""
    sys.path.insert(0, CURRENT_DIR)
    from OrchTable.benchmarks.wikitq4k_loader import load_wikitq4k_tasks
    return load_wikitq4k_tasks(wikitq4k_root=wikitq4k_root, split=split, limit=limit)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def normalize_answer(ans):
    """Lowercase, strip, remove trailing punctuation for comparison."""
    if ans is None:
        return ''
    return str(ans).strip().lower().rstrip('.')


def _normalize_wikitq(s, is_bool=False):
    """WikiTQ-style normalization: strip list wrappers, commas, units, whitespace."""
    if s is None:
        return ''
    s = str(s).strip()
    # Unwrap single-element list: "['foo']" or "[42]" → "foo" or "42"
    import ast
    try:
        v = ast.literal_eval(s)
        if isinstance(v, (list, tuple)) and len(v) == 1:
            s = str(v[0]).strip()
    except Exception:
        pass
    s = s.strip("'\"[] ")
    # Remove commas in numbers: "100,000" → "100000"
    s = re.sub(r'(?<=\d),(?=\d)', '', s)
    # Normalize unicode dashes to ascii
    s = s.replace('\u2013', '-').replace('\u2014', '-')
    s = re.sub(r'[ \t]*[\n\r]+[ \t]*', ' ', s).strip()
    s = re.sub(r'(\d) (m|km|kg|ft|mi|cm|mm|lb|oz|mph|kph)(?=\s|$)', lambda m: m.group(1)+m.group(2), s)
    s = s.lower().strip().rstrip('.')
    # Boolean normalization (only for explicit bool strings, not digits)
    _bool_map = {'true': 'yes', 'false': 'no'}
    if is_bool:
        _bool_map.update({'1': 'yes', '0': 'no'})
    if s in _bool_map:
        s = _bool_map[s]
    return s


def check_correct_wikitq(pred, gold, answer_type="free_form"):
    """WikiTQ evaluation with relaxed matching."""
    # Handle list gold (e.g. gold=['Allegheny County', 'Columbia County'])
    if isinstance(gold, list):
        if len(gold) == 1:
            return check_correct_wikitq(pred, gold[0], answer_type)
        gold_items = sorted([_normalize_wikitq(x, answer_type == "bool") for x in gold])
        # Try pred as Python list
        pred_items = _parse_list_answer(pred)
        if pred_items is not None:
            if sorted([_normalize_wikitq(x, answer_type == "bool") for x in pred_items]) == gold_items:
                return True
        # Try pred as pipe/comma/and/dash-separated
        for sep_pat in [r'\s*\|\s*', r',\s*', r'\s+and\s+', r'\s+-\s+']:
            parts = re.split(sep_pat, str(pred).strip(), flags=re.IGNORECASE)
            parts = [_normalize_wikitq(x, answer_type == "bool") for x in parts if x.strip()]
            if sorted(parts) == gold_items:
                return True
        return False

    is_bool = answer_type == "bool"
    p = _normalize_wikitq(pred, is_bool)
    g = _normalize_wikitq(gold, is_bool)
    if p == g:
        return True
    # Numeric comparison with 1% tolerance
    try:
        pf = float(p.replace(',', ''))
        gf = float(g.replace(',', ''))
        if gf == 0:
            return abs(pf) < 1e-6
        return abs(pf - gf) / abs(gf) < 0.01
    except Exception:
        pass
    # Check if pred is contained in gold or vice versa (e.g. "17" vs "17 years")
    if p and g and (p in g or g in p):
        return True
    # WikiTQ gold uses '|' as list separator — match against Python list preds
    gold_str = str(gold).strip() if gold else ''
    if '|' in gold_str:
        gold_items = sorted([x.strip().lower() for x in gold_str.split('|')])
        pred_items = _parse_list_answer(pred)
        if pred_items is not None:
            pred_sorted = sorted([x.lower().strip() for x in pred_items])
            if pred_sorted == gold_items:
                return True
        if '|' in str(pred):
            pred_pipe = sorted([x.strip().lower() for x in str(pred).split('|')])
            if pred_pipe == gold_items:
                return True
        pred_str = str(pred).strip()
        if ',' in pred_str or ' and ' in pred_str.lower():
            pred_split = re.split(r',\s*|\s+and\s+', pred_str, flags=re.IGNORECASE)
            pred_split = sorted([x.strip().lower() for x in pred_split if x.strip()])
            if pred_split == gold_items:
                return True
    return False


def _parse_list_answer(s):
    """Try to parse a Python-list-string like "['a', 'b']". Returns list or None."""
    import ast
    try:
        v = ast.literal_eval(str(s).strip())
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v]
    except Exception:
        pass
    # Try unquoted bracket list: [A, B, C]
    text = str(s).strip()
    if text.startswith('[') and text.endswith(']'):
        inner = text[1:-1].strip()
        if inner:
            return [x.strip() for x in inner.split(',') if x.strip()]
    return None


def _normalize_list_item(x):
    """Normalize a list item for comparison: int/float equivalence + lowercase."""
    s = str(x).strip().lower()
    try:
        num = float(s.replace(',', ''))
        if abs(num - round(num)) < 1e-9:
            return str(int(round(num)))
        return f'{num:.12g}'
    except (ValueError, OverflowError):
        return s


def check_correct_tpch(pred, gold):
    """
    TPC-H evaluation: accept if either
      (a) the point estimate is within 5% of gold, OR
      (b) gold falls inside the returned CI [ci_lower, ci_upper].
    pred may be a plain number string, or a dict with keys
    'point', 'ci_lower', 'ci_upper' (as returned by AQP ops).
    """
    if isinstance(gold, list):
        return any(check_correct_tpch(pred, g) for g in gold)
    try:
        g = float(str(gold).replace(',', ''))
    except Exception:
        return False

    # pred is a dict with CI info
    if isinstance(pred, dict):
        point = pred.get('point') or pred.get('estimate')
        ci_lower = pred.get('ci_lower')
        ci_upper = pred.get('ci_upper')
        if point is not None:
            try:
                p = float(point)
                if g == 0:
                    if abs(p - g) < 1e-6:
                        return True
                elif abs(p - g) / abs(g) < 0.05:
                    return True
            except Exception:
                pass
        if ci_lower is not None and ci_upper is not None:
            try:
                if float(ci_lower) <= g <= float(ci_upper):
                    return True
            except Exception:
                pass
        return False

    # pred is a plain string/number
    try:
        p = float(str(pred).replace(',', ''))
        if g == 0:
            return abs(p - g) < 1e-6
        return abs(p - g) / abs(g) < 0.05
    except Exception:
        return False


def check_correct(pred, gold, answer_type='choice'):
    """
    Check if prediction matches gold answer.
    answer_type: 'choice' (A/B/C/D) | 'free_form' | 'bool' | 'number' | 'list'
    gold may be a list (LTB / DataBench); we accept if pred matches ANY element.
    """
    if isinstance(gold, list):
        # First try matching pred as a list against the whole gold list
        if len(gold) > 1:
            pred_list = _parse_list_answer(pred)
            if pred_list is None:
                pred_list = [x.strip() for x in str(pred).split(',') if x.strip()]
            gold_strs = [str(g) for g in gold]
            pred_norm = set(_normalize_list_item(x) for x in pred_list)
            gold_norm = set(_normalize_list_item(x) for x in gold_strs)
            # Set equality (tolerates duplicates but not extra/missing items)
            if pred_norm == gold_norm:
                return True
        return any(check_correct(pred, g, answer_type) for g in gold)
    pred_n = normalize_answer(pred)
    gold_n = normalize_answer(gold)

    if answer_type == 'choice':
        return pred_n == gold_n

    if answer_type == 'list':
        gold_list = _parse_list_answer(gold)
        pred_list = _parse_list_answer(pred)
        if pred_list is None:
            pred_list = [x.strip() for x in str(pred).split(',') if x.strip()]
        if gold_list is not None and pred_list:
            pred_norm = set(_normalize_list_item(x) for x in pred_list)
            gold_norm = set(_normalize_list_item(x) for x in gold_list)
            if pred_norm == gold_norm:
                return True
        return normalize_answer(pred) == normalize_answer(gold)

    if answer_type == 'bool':
        TRUE_SET = {'true', 'yes', '1', 'supported'}
        FALSE_SET = {'false', 'no', '0', 'unsupported'}
        pred_bool = pred_n in TRUE_SET
        gold_bool = gold_n in TRUE_SET
        if gold_n in TRUE_SET or gold_n in FALSE_SET:
            return pred_bool == gold_bool
        return pred_n == gold_n

    if answer_type == 'number':
        try:
            p = float(pred_n.replace(',', ''))
            g = float(gold_n.replace(',', ''))
            if g == 0:
                return abs(p - g) < 1e-6
            return abs(p - g) / abs(g) < 0.05
        except Exception:
            return pred_n == gold_n

    # free_form: exact string match after normalization
    if pred_n == gold_n:
        return True
    # Null equivalence: None/nan/null/'' all treated as "missing"
    _NULL_VALS = {'none', 'nan', 'null', ''}
    if pred_n in _NULL_VALS and gold_n in _NULL_VALS:
        return True
    # Dict tolerance: parse and compare semantically
    if isinstance(gold, dict) or ('{' in pred_n and ':' in pred_n):
        try:
            import ast, math, re as _re
            pred_str = str(pred).strip()
            # Normalize null/None/nan in string before parsing
            pred_str = _re.sub(r'\bnull\b', 'None', pred_str)
            pred_str = _re.sub(r'\bNaN\b', 'None', pred_str)
            pred_str = _re.sub(r'\bnan\b', 'None', pred_str)
            pred_dict = ast.literal_eval(pred_str) if not isinstance(pred, dict) else pred
            gold_dict = gold if isinstance(gold, dict) else ast.literal_eval(str(gold))
            if set(pred_dict.keys()) == set(gold_dict.keys()):
                match = True
                for k in gold_dict:
                    pv, gv = pred_dict[k], gold_dict[k]
                    # Both null-ish
                    if pv is None and (gv is None or (isinstance(gv, float) and math.isnan(gv))):
                        continue
                    if gv is None and (pv is None or (isinstance(pv, float) and math.isnan(pv))):
                        continue
                    # Numeric tolerance
                    try:
                        pf, gf = float(pv), float(gv)
                        if not (math.isnan(pf) and math.isnan(gf)):
                            if gf == 0:
                                if abs(pf - gf) > 1e-6:
                                    match = False; break
                            elif abs(pf - gf) / max(abs(gf), 1e-9) > 0.01:
                                match = False; break
                        continue
                    except (TypeError, ValueError):
                        pass
                    if str(pv).strip().lower() != str(gv).strip().lower():
                        match = False; break
                if match:
                    return True
        except Exception:
            pass
        # Fallback: string-level null + quote normalization
        import re as _re
        _null_pat = r'\b(none|nan|null)\b'
        pred_canon = _re.sub(_null_pat, 'none', pred_n).replace('"', "'")
        gold_canon = _re.sub(_null_pat, 'none', gold_n).replace('"', "'")
        if pred_canon == gold_canon:
            return True
    return False


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_experiment(tasks, output_dir, debug=False, max_retries=2, use_fsm=True, run_tag='', calibration='continual',
                   token_budget=10000, max_operator_steps=6, allow_approximate=False,
                   confidence_threshold=0.80, exploration_coefficient=0.10,
                   ewma_beta=0.30, prior_strength=5.0, use_fast_path=False,
                   skip_auto_precompute=False, verification_mode='semantic'):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    benchmark_name = tasks[0]['benchmark'] if tasks else 'unknown'
    fsm_tag = 'fsm' if use_fsm else 'nofsm'
    name = f'{benchmark_name}_{run_tag}_{fsm_tag}_{timestamp}' if run_tag else f'{benchmark_name}_{fsm_tag}_{timestamp}'
    jsonl_path = os.path.join(output_dir, f'{name}_results.jsonl')
    summary_path = os.path.join(output_dir, f'{name}_summary.md')

    approximate = allow_approximate or any(t.get('force_aqp') for t in tasks)
    if use_fast_path and not skip_auto_precompute and not approximate and benchmark_name != 'tpch':
        from OrchTable.agent.offline_precompute import precompute_tasks
        precompute_tasks(tasks)

    omnitable = OmniTable(llm_name=LLM_NAME,
                logger_root=os.path.join(output_dir, 'logs'),
                logger_file=f'{name}.log',
                benchmark=benchmark_name,
                use_fsm=use_fsm, calibration=calibration,
                token_budget=token_budget, max_operator_steps=max_operator_steps,
                allow_approximate=approximate, use_fast_path=use_fast_path,
                verification_mode=verification_mode,
                confidence_threshold=confidence_threshold,
                exploration_coefficient=exploration_coefficient,
                ewma_beta=ewma_beta, prior_strength=prior_strength)

    results = []
    correct = 0
    total = 0
    errors = 0

    for task in tqdm(tasks, desc=f'Running {benchmark_name}'):
        task_id = task['task_id']
        question = task['question']
        choices = task.get('choices')        # None for free-form benchmarks
        gold = task['answer']
        answer_type = task.get('answer_type', 'free_form')
        db_path = task['db_path']
        table_name = task.get('table_name')

        if debug:
            print(f'\n[{task_id}] {question[:100]}')
            print(f'  choices={choices}  gold={gold}  answer_type={answer_type}')

        pred = None
        process_log = {}
        attempt_errors = []
        skip_sampling = task.get('skip_sampling', False)
        force_aqp = task.get('force_aqp', False)

        exact_log = None

        for attempt in range(max_retries):
            try:
                process_log = omnitable.process(
                    db_path=db_path,
                    question=question,
                    choices=choices,
                    table_name=table_name,
                    answer_type=answer_type,
                    skip_sampling=skip_sampling,
                    budget=task.get('sample_budget', 200),
                    aqp_max_rows=task.get('aqp_max_rows', 50000),
                )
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

        if benchmark_name == 'tpch':
            is_correct = check_correct_tpch(pred, gold)
        elif benchmark_name in ('wikitq', 'wikitq4k'):
            is_correct = check_correct_wikitq(pred, gold, answer_type)
        else:
            is_correct = check_correct(pred, gold, answer_type)
        if is_correct:
            correct += 1
        total += 1
        aqp_est = (process_log.get('round_0') or {}).get('aqp_estimate')
        aqp_str = f'  aqp={aqp_est:.4f}' if aqp_est is not None else ''
        tqdm.write(f'  [{total}] pred={repr(pred)}  gold={repr(gold)}  {"✓" if is_correct else "✗"}{aqp_str}  acc={correct}/{total}={correct/total:.2%}')

        usage = process_log.get('usage', {}) or {}
        record = {
            'task_id': task_id,
            'question': question,
            'choices': choices,
            'gold': gold,
            'pred': pred,
            'correct': is_correct,
            'answer_type': answer_type,
            'db_path': db_path,
            'attempt_errors': attempt_errors,
            'qtype': task.get('qtype', ''),
            'elapsed_seconds': process_log.get('elapsed_seconds'),
            'total_rounds': process_log.get('total_rounds'),
            'input_tokens': usage.get('total_prompt_tokens', 0),
            'output_tokens': usage.get('total_completion_tokens', 0),
            'usage': usage,
            'verification_status': process_log.get('verification_status', 'Unverified'),
            'termination_reason': process_log.get('termination_reason'),
            'orchestration': process_log.get('orchestration', {}),
            # AQP path detail
            'aqp_path': {
                'elapsed_seconds': process_log.get('elapsed_seconds'),
                'total_tokens': usage.get('total_tokens', 0),
                'total_llm_calls': usage.get('total_llm_calls', 0),
                'total_llm_ms': usage.get('total_llm_ms', 0),
                'sampler_tokens': (usage.get('sampler') or {}).get('total_tokens', 0),
                'executor_tokens': (usage.get('executor') or {}).get('total_tokens', 0),
            },
            # Exact SQL path detail (only populated when force_aqp=True)
            'exact_path': exact_log,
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
        qtype_stats.setdefault(qt, {'correct': 0, 'total': 0, 'elapsed': 0.0, 'input_tokens': 0, 'output_tokens': 0, 'rounds': 0})
        qtype_stats[qt]['total'] += 1
        if r['correct']:
            qtype_stats[qt]['correct'] += 1
        qtype_stats[qt]['elapsed'] += r.get('elapsed_seconds') or 0
        qtype_stats[qt]['input_tokens'] += r.get('input_tokens') or 0
        qtype_stats[qt]['output_tokens'] += r.get('output_tokens') or 0
        qtype_stats[qt]['rounds'] += r.get('total_rounds') or 0

    overall_acc = correct / total if total > 0 else 0
    valid_total = total - errors
    valid_acc = correct / valid_total if valid_total > 0 else 0

    summary_lines = [
        f'# OrchTable Experiment — {benchmark_name}',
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
        n = s['total']
        acc = s['correct'] / n if n > 0 else 0
        avg_elapsed = s['elapsed'] / n if n > 0 else 0
        avg_in = s['input_tokens'] / n if n > 0 else 0
        avg_out = s['output_tokens'] / n if n > 0 else 0
        avg_rounds = s['rounds'] / n if n > 0 else 0
        summary_lines.append(
            f'- {qt}: {s["correct"]}/{n} = {acc:.2%}'
            f'  |  avg_time={avg_elapsed:.1f}s'
            f'  avg_input_tok={avg_in:.0f}'
            f'  avg_output_tok={avg_out:.0f}'
            f'  avg_rounds={avg_rounds:.1f}'
        )

    # ── Token & timing summary ──
    agg_usage = {
        'total_prompt_tokens': 0, 'total_completion_tokens': 0,
        'total_tokens': 0, 'total_llm_calls': 0, 'total_llm_ms': 0,
        'total_elapsed_s': 0,
        'sampler': {'prompt_tokens': 0, 'completion_tokens': 0, 'llm_calls': 0, 'llm_total_ms': 0},
        'judge': {'prompt_tokens': 0, 'completion_tokens': 0, 'llm_calls': 0, 'llm_total_ms': 0},
        'reasoner': {'prompt_tokens': 0, 'completion_tokens': 0, 'llm_calls': 0, 'llm_total_ms': 0},
        'executor': {'prompt_tokens': 0, 'completion_tokens': 0, 'llm_calls': 0, 'llm_total_ms': 0},
    }
    for r in results:
        u = r.get('usage')
        if not u:
            continue
        for k in ('total_prompt_tokens', 'total_completion_tokens', 'total_tokens',
                  'total_llm_calls', 'total_llm_ms', 'total_elapsed_s'):
            agg_usage[k] += u.get(k, 0) or 0
        for phase in ('sampler', 'judge', 'reasoner', 'executor'):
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
    for phase in ('sampler', 'judge', 'reasoner', 'executor'):
        pu = agg_usage[phase]
        summary_lines.append(
            f'- {phase}: prompt_tok={pu["prompt_tokens"]:,}  '
            f'compl_tok={pu["completion_tokens"]:,}  '
            f'calls={pu["llm_calls"]}  '
            f'llm_time={pu["llm_total_ms"]/1000:.1f}s'
        )

    # ── TPCH: AQP vs Exact path comparison ──
    tpch_exact_results = [r for r in results if r.get('exact_path') is not None]
    if tpch_exact_results:
        aqp_elapsed = sum((r.get('aqp_path') or {}).get('elapsed_seconds') or 0 for r in tpch_exact_results)
        aqp_tokens  = sum((r.get('aqp_path') or {}).get('total_tokens') or 0 for r in tpch_exact_results)
        aqp_calls   = sum((r.get('aqp_path') or {}).get('total_llm_calls') or 0 for r in tpch_exact_results)
        exact_elapsed = sum((r.get('exact_path') or {}).get('elapsed_seconds') or 0 for r in tpch_exact_results)
        n = len(tpch_exact_results)
        summary_lines.extend([
            '',
            '## TPCH: AQP vs Exact SQL Path Comparison',
            f'| Metric | AQP Path | Exact SQL Path |',
            f'|--------|----------|----------------|',
            f'| Tasks  | {n} | {n} |',
            f'| Total elapsed (s) | {aqp_elapsed:.2f} | {exact_elapsed:.2f} |',
            f'| Avg elapsed/task (s) | {aqp_elapsed/n:.2f} | {exact_elapsed/n:.3f} |',
            f'| Total LLM tokens | {aqp_tokens:,} | 0 |',
            f'| Total LLM calls | {aqp_calls} | 0 |',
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
    p = argparse.ArgumentParser(description='OrchTable unified experiment runner')
    p.add_argument('--benchmark', choices=['tqa', 'ltb', 'databench', 'wikitq', 'wikitq4k', 'tpch'], required=True,
                   help='Which benchmark to run')
    # TQA-Bench
    p.add_argument('--scale', default='32k',
                   help='Table scale for TQA/LTB (e.g. 32k, 16k)')
    p.add_argument('--qtype', default=None,
                   help='Filter by question type (TQA only)')
    # LongTableBench
    p.add_argument('--ltb_root',
                   default=str(LONGTABLEBENCH_ROOT),
                   help='Root directory of LongTableBench')
    p.add_argument('--split', default='single', choices=['single', 'multi'],
                   help='LongTableBench split (single/multi table)')
    # DataBench
    p.add_argument('--databench_split', default='semeval_test',
                   choices=['train', 'semeval_train', 'semeval_dev', 'semeval_test'],
                   help='DataBench split to use')
    p.add_argument('--databench_cache', default=None,
                   help='HuggingFace cache dir (optional)')
    # TPC-H
    p.add_argument('--tpch_root',
                   default=str(TPCH_ROOT),
                   help='Root directory of TPC-H (contains table/ and answers/)')
    p.add_argument('--tpch_db',
                   default=str(TPCH_DB),
                   help='Path to tpch.db (created by setup_tpch_db)')
    p.add_argument('--force_aqp', action='store_true',
                   help='(TPCH) Permit supported approximate operators')
    p.add_argument('--tpch_sample_budget', type=int, default=2000,
                   help='(TPCH) Rows to sample per task (default 2000)')
    p.add_argument('--tpch_aqp_max_rows', type=int, default=500000,
                   help='(TPCH) Max rows fed to AQP operators (default 500000)')
    # WikiTQ
    p.add_argument('--wikitq_root',
                   default=str(WIKITQ_ROOT),
                   help='Root directory of WikiTableQuestions')
    p.add_argument('--wikitq_split', default='unseen', choices=['unseen', 'seen'],
                   help='WikiTQ split (unseen/seen tables)')
    # WikiTQ-4k
    p.add_argument('--wikitq4k_root',
                   default=str(WIKITQ4K_ROOT),
                   help='Root directory of WikiTQ-4k dataset')
    p.add_argument('--wikitq4k_split', default='all',
                   choices=['train', 'valid', 'test', 'test&valid', 'all'],
                   help='WikiTQ-4k split')
    # Common
    p.add_argument('--samples', type=int, default=50,
                   help='Max number of tasks to run')
    p.add_argument('--offset', type=int, default=0,
                   help='Skip first N tasks (resume from task N+1)')
    p.add_argument('--output_dir', default='experiments/omnitable_multi',
                   help='Output directory')
    p.add_argument('--random_sample', action='store_true',
                   help='Randomly sample tasks instead of taking first N in order '
                        '(loads ALL matching tasks, then samples --samples from them)')
    p.add_argument('--seed', type=int, default=42,
                   help='Random seed for --random_sample (default: 42)')
    p.add_argument('--no-fsm', action='store_true',
                   help='Disable FSM router (use LLM-driven operator selection)')
    p.add_argument('--calibration', choices=['continual', 'reset', 'frozen'], default='continual')
    p.add_argument('--token-budget', type=int, default=10000)
    p.add_argument('--max-operator-steps', type=int, default=6)
    p.add_argument('--allow-approximate', action='store_true')
    p.add_argument('--fast-path', action='store_true')
    p.add_argument('--skip-auto-precompute', action='store_true')
    p.add_argument('--verification-mode', choices=['semantic', 'independent_sql'], default='semantic')
    p.add_argument('--confidence-threshold', type=float, default=0.80)
    p.add_argument('--exploration-coefficient', type=float, default=0.10)
    p.add_argument('--ewma-beta', type=float, default=0.30)
    p.add_argument('--prior-strength', type=float, default=5.0)
    p.add_argument('--validate-only', action='store_true',
                   help='Validate CLI, dataset access, SQLite input, and OmniTable initialization without calling an LLM')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--task_ids_file', default=None,
                   help='Path to a file listing task IDs to run (e.g. both_wrong.txt). '
                        'Only tasks whose task_id appears in the file will be executed.')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    use_fsm = not getattr(args, 'no_fsm', False)
    offset = args.offset
    random_sample = args.random_sample
    load_limit = 999999 if random_sample else (args.offset + args.samples)
    total_needed = args.offset + args.samples
    print(f'Benchmark : {args.benchmark}')
    print(f'Samples   : {args.samples} (offset={offset}, random={random_sample}, seed={args.seed})')
    print(f'FSM       : {"ON" if use_fsm else "OFF"}')
    print(f'Output    : {args.output_dir}')

    if args.benchmark == 'tqa':
        tasks = load_tqabench_tasks(
            scale=args.scale,
            limit=load_limit,
            qtype_filter=args.qtype,
        )
        run_tag = f'scale{args.scale}'
    elif args.benchmark == 'ltb':
        tasks = load_ltb_tasks(
            ltb_root=args.ltb_root,
            split=args.split,
            scale=args.scale,
            limit=load_limit,
        )
        run_tag = f'scale{args.scale}_{args.split}'
    elif args.benchmark == 'databench':
        tasks = load_db_tasks(
            split=args.databench_split,
            limit=load_limit,
            cache_dir=args.databench_cache,
        )
        run_tag = args.databench_split
    elif args.benchmark == 'tpch':
        tasks = load_tpch_tasks_wrapper(
            tpch_root=args.tpch_root,
            db_path=args.tpch_db,
            limit=load_limit,
            force_aqp=args.force_aqp,
            sample_budget=args.tpch_sample_budget,
            aqp_max_rows=args.tpch_aqp_max_rows,
        )
        run_tag = 'tpch_aqp' if args.force_aqp else 'tpch'
    elif args.benchmark == 'wikitq':
        tasks = load_wikitq_tasks_wrapper(
            wikitq_root=args.wikitq_root,
            split=args.wikitq_split,
            limit=load_limit,
        )
        run_tag = args.wikitq_split
    elif args.benchmark == 'wikitq4k':
        tasks = load_wikitq4k_tasks_wrapper(
            wikitq4k_root=args.wikitq4k_root,
            split=args.wikitq4k_split,
            limit=load_limit,
        )
        run_tag = f'wikitq4k_{args.wikitq4k_split}'

    # Random sampling: pick --samples tasks from the full pool
    if random_sample:
        import random
        random.seed(args.seed)
        print(f'Total available tasks: {len(tasks)}, randomly sampling {args.samples} (seed={args.seed})...')
        if len(tasks) > args.samples:
            tasks = random.sample(tasks, args.samples)
        run_tag = f'{run_tag}_rand{args.seed}'
    else:
        tasks = tasks[offset:]
        if args.samples:
            tasks = tasks[:args.samples]
        if offset:
            run_tag = f'{run_tag}_from{offset}'

    # Filter by task IDs file if provided
    if getattr(args, 'task_ids_file', None):
        with open(args.task_ids_file, encoding='utf-8') as f:
            allowed_ids = set(
                line.strip().rstrip(':')
                for line in f
                if line.strip() and not line.startswith(' ')
            )
        tasks = [t for t in tasks if t.get('task_id') in allowed_ids]
        run_tag = f'{run_tag}_filtered'

    print(f'Loaded {len(tasks)} tasks.')
    if not tasks:
        print('No tasks found. Check benchmark path / HuggingFace connectivity.')
        sys.exit(1)

    from collections import Counter
    qtypes = Counter(t.get('qtype', 'N/A') for t in tasks)
    print('Question types:', dict(qtypes))

    if args.validate_only:
        first_task = tasks[0]
        db_path = first_task.get('db_path')
        if not db_path or not os.path.isfile(db_path):
            raise FileNotFoundError(f'First task database not found: {db_path}')
        import sqlite3 as _sqlite3
        with _sqlite3.connect(db_path) as _conn:
            table_count = _conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchone()[0]
        if table_count < 1:
            raise RuntimeError(f'No table or view found in task database: {db_path}')
        OmniTable(
            llm_name=LLM_NAME,
            logger_root=os.path.join(args.output_dir, 'logs'),
            logger_file='validation.log',
            benchmark=first_task.get('benchmark', args.benchmark),
            use_fsm=use_fsm,
            calibration=args.calibration, token_budget=args.token_budget,
            max_operator_steps=args.max_operator_steps, allow_approximate=args.allow_approximate,
            use_fast_path=args.fast_path,
            verification_mode=args.verification_mode,
            confidence_threshold=args.confidence_threshold, exploration_coefficient=args.exploration_coefficient,
            ewma_beta=args.ewma_beta, prior_strength=args.prior_strength,
        )
        print(
            f'Validation passed: benchmark={args.benchmark}, '
            f'tasks={len(tasks)}, tables={table_count}, FSM={"ON" if use_fsm else "OFF"}'
        )
        sys.exit(0)

    run_experiment(
        tasks,
        output_dir=args.output_dir,
        debug=args.debug,
        use_fsm=use_fsm,
        run_tag=run_tag, calibration=args.calibration,
        token_budget=args.token_budget, max_operator_steps=args.max_operator_steps,
        allow_approximate=args.allow_approximate,
        use_fast_path=args.fast_path, skip_auto_precompute=args.skip_auto_precompute,
        verification_mode=args.verification_mode,
        confidence_threshold=args.confidence_threshold,
        exploration_coefficient=args.exploration_coefficient,
        ewma_beta=args.ewma_beta, prior_strength=args.prior_strength,
    )
