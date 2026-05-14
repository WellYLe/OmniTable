"""
AixelAsk baseline experiment runner for QAQP benchmark framework.

Supported benchmarks:
    - TQA-Bench
    - LongTableBench
    - DataBench
    - WikiTableQuestions
"""

import argparse
import ast
import json
import os
import re
import sqlite3
import sys
import time
import traceback
from datetime import datetime

from benchmarks.answer_matcher import check_ltb_correct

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
AIXELASK_IMPL_PATH = os.path.join(os.path.dirname(PROJECT_ROOT), "AixelAsk", "AixelAsk")

for _p in [AIXELASK_IMPL_PATH, PROJECT_ROOT, CURRENT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qaqp_adapter import AixelAskQAQPRunner
from QAQP.benchmarks.longtablebench_loader import load_longtablebench_tasks
from QAQP.benchmarks.databench_loader import load_databench_tasks
from QAQP.benchmarks.wikitq_loader import load_wikitq_tasks
from QAQP.benchmarks.wikitq4k_loader import load_wikitq4k_tasks


# ---------------------------------------------------------------------------
# Benchmark loaders
# ---------------------------------------------------------------------------

def load_tqabench_tasks(scale="32k", limit=50, qtype_filter=None):
    """
    Load tasks from TQA-Bench symbolic dataset.
    """
    tqabench_root = os.path.join(os.path.dirname(PROJECT_ROOT), "TQA-Bench")
    task_db_path = os.path.join(tqabench_root, "symDataset", "tasks", "TableQA", "dataset.sqlite")
    scaled_db_root = os.path.join(tqabench_root, "symDataset", "scaledDB")

    if not os.path.exists(task_db_path):
        raise FileNotFoundError(f"TQA-Bench task DB not found: {task_db_path}")

    conn = sqlite3.connect(task_db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cur.fetchall()]

    tasks = []
    for db_name in tables:
        query = f'SELECT * FROM "{db_name}" WHERE scale=?'
        cur.execute(query, [scale])
        rows = cur.fetchall()

        for row in rows:
            # schema: scale, dbIdx, sampleIdx, questionIdx, qtype, question, rightIdx, A, B, C, D
            row_scale, db_idx, sample_idx, question_idx, qtype, question, right_idx = row[0:7]
            choices = list(row[7:11])

            if qtype_filter and qtype != qtype_filter:
                continue

            db_path = os.path.join(scaled_db_root, row_scale, db_name, f"{db_idx}.sqlite")
            if not os.path.exists(db_path):
                continue

            try:
                right_letter = chr(65 + int(str(right_idx)[0]))
            except (ValueError, IndexError):
                right_letter = "A"

            task_id = f"{db_name}_{row_scale}_{db_idx}_{sample_idx}_{question_idx}"
            tasks.append(
                {
                    "benchmark": "tqa",
                    "task_id": task_id,
                    "db_name": db_name,
                    "scale": row_scale,
                    "dbIdx": db_idx,
                    "sampleIdx": sample_idx,
                    "questionIdx": question_idx,
                    "qtype": qtype,
                    "question": question,
                    "rightIdx": right_idx,
                    "answer": right_letter,
                    "answer_type": "choice",
                    "choices": choices,
                    "db_path": db_path,
                    "table_name": None,
                }
            )

            if len(tasks) >= limit:
                conn.close()
                return tasks

    conn.close()
    return tasks


def load_ltb_tasks(ltb_root, split="single", scale="32k", limit=50):
    return load_longtablebench_tasks(
        ltb_root=ltb_root,
        split=scale,
        kind=split,
        limit=limit,
    )


def load_db_tasks(split="semeval_dev", limit=50, cache_dir=None):
    return load_databench_tasks(split=split, limit=limit, cache_dir=cache_dir)


def load_wikitq_tasks_wrapper(wikitq_root, split="unseen", limit=50):
    return load_wikitq_tasks(wikitq_root=wikitq_root, split=split, limit=limit)


def load_wikitq4k_tasks_wrapper(wikitq4k_root, split="test", limit=50):
    return load_wikitq4k_tasks(wikitq4k_root=wikitq4k_root, split=split, limit=limit)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def normalize_answer(ans):
    if ans is None:
        return ""
    return str(ans).strip().lower().rstrip(".")


def _parse_list_answer(s):
    try:
        v = ast.literal_eval(str(s).strip())
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v]
    except Exception:
        pass
    return None


def _normalize_wikitq(s):
    if s is None:
        return ""
    s = str(s).strip()
    try:
        v = ast.literal_eval(s)
        if isinstance(v, (list, tuple)) and len(v) == 1:
            s = str(v[0]).strip()
    except Exception:
        pass
    s = s.strip("'\"[] ")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = s.lower().strip().rstrip(".")
    _bool_map = {'1': 'yes', 'true': 'yes', '0': 'no', 'false': 'no'}
    if s in _bool_map:
        s = _bool_map[s]
    return s


def check_correct_wikitq(pred, gold):
    p = _normalize_wikitq(pred)
    g = _normalize_wikitq(gold)
    if p == g:
        return True

    try:
        pf = float(p.replace(",", ""))
        gf = float(g.replace(",", ""))
        if gf == 0:
            return abs(pf) < 1e-6
        return abs(pf - gf) / abs(gf) < 0.01
    except Exception:
        pass

    if p and g and (p in g or g in p):
        return True

    gold_str = str(gold).strip() if gold else ""
    if "|" in gold_str:
        gold_items = sorted([x.strip().lower() for x in gold_str.split("|")])
        pred_items = _parse_list_answer(pred)
        if pred_items is not None:
            pred_sorted = sorted([x.lower().strip() for x in pred_items])
            if pred_sorted == gold_items:
                return True
        if "|" in str(pred):
            pred_pipe = sorted([x.strip().lower() for x in str(pred).split("|")])
            if pred_pipe == gold_items:
                return True
        pred_str = str(pred).strip()
        if ',' in pred_str or ' and ' in pred_str.lower():
            pred_split = re.split(r',\s*|\s+and\s+', pred_str, flags=re.IGNORECASE)
            pred_split = sorted([x.strip().lower() for x in pred_split if x.strip()])
            if pred_split == gold_items:
                return True
    return False


def check_correct(pred, gold, answer_type="choice"):
    if isinstance(gold, list):
        return any(check_correct(pred, g, answer_type) for g in gold)

    pred_n = normalize_answer(pred)
    gold_n = normalize_answer(gold)

    if answer_type == "choice":
        return pred_n == gold_n

    if answer_type == "list":
        gold_list = _parse_list_answer(gold)
        pred_list = _parse_list_answer(pred)
        if gold_list is not None and pred_list is not None:
            return sorted([x.lower() for x in pred_list]) == sorted([x.lower() for x in gold_list])
        return normalize_answer(pred) == normalize_answer(gold)

    if answer_type == "bool":
        true_set = {"true", "yes", "1", "supported"}
        false_set = {"false", "no", "0", "unsupported"}
        pred_bool = pred_n in true_set
        gold_bool = gold_n in true_set
        if gold_n in true_set or gold_n in false_set:
            return pred_bool == gold_bool
        return pred_n == gold_n

    if answer_type == "number":
        try:
            p = float(pred_n.replace(",", ""))
            g = float(gold_n.replace(",", ""))
            if g == 0:
                return abs(p - g) < 1e-6
            return abs(p - g) / abs(g) < 0.05
        except Exception:
            return pred_n == gold_n

    return pred_n == gold_n


# ---------------------------------------------------------------------------
# Benchmark name normalization
# ---------------------------------------------------------------------------

def normalize_benchmark_name(name: str) -> str:
    n = (name or "").strip().lower()
    if n in ("tqabench", "tqa"):
        return "tqa"
    if n in ("longtablebenchmark", "longtablebench", "ltb"):
        return "ltb"
    if n in ("databench",):
        return "databench"
    if n in ("wikitq", "wikitablequestions"):
        return "wikitq"
    if n in ("wikitq4k",):
        return "wikitq4k"
    raise ValueError(f"Unsupported benchmark: {name}")


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    tasks,
    benchmark,
    output_dir,
    debug=False,
    max_retries=2,
    run_tag="",
    embedding_cache_path=None,
    dag_attempts=8,
    llm_model=None,
):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"aixelask_{benchmark}_{run_tag}_{timestamp}" if run_tag else f"aixelask_{benchmark}_{timestamp}"
    jsonl_path = os.path.join(output_dir, f"{name}_results.jsonl")
    summary_path = os.path.join(output_dir, f"{name}_summary.md")

    runner = AixelAskQAQPRunner(
        aixelask_root=AIXELASK_IMPL_PATH,
        benchmark=benchmark,
        debug=debug,
        embedding_cache_path=embedding_cache_path,
        dag_max_attempts=dag_attempts,
        llm_model=llm_model,
    )

    results = []
    correct = 0
    total = 0
    errors = 0
    total_elapsed = 0.0

    for task in tqdm(tasks, desc=f"Running AixelAsk on {benchmark}"):
        task_id = task["task_id"]
        question = task["question"]
        choices = task.get("choices")
        gold = task["answer"]
        answer_type = task.get("answer_type", "free_form")
        db_path = task["db_path"]
        table_name = task.get("table_name")

        if debug:
            print(f"\n[{task_id}] {question[:120]}")
            print(f"  answer_type={answer_type}  gold={gold}")

        pred = None
        process_log = {}
        attempt_errors = []

        for attempt in range(max_retries):
            try:
                process_log = runner.process(
                    db_path=db_path,
                    question=question,
                    choices=choices,
                    table_name=table_name,
                    answer_type=answer_type,
                    benchmark=benchmark,
                    qtype=task.get("qtype"),
                )
                pred = process_log.get("final_answer", "")
                break
            except Exception:
                tb = traceback.format_exc()
                attempt_errors.append(tb)
                if debug:
                    print(f"  [attempt {attempt + 1} error]")
                    print(tb)
                time.sleep(1)

        if pred is None:
            pred = ""
            errors += 1

        pred = str(pred)
        if benchmark == "wikitq":
            is_correct = check_correct_wikitq(pred, gold)
        elif benchmark == "wikitq4k":
            is_correct = check_correct_wikitq(pred, gold)
        elif benchmark in ("ltb", "longtablebench"):
            is_correct = check_ltb_correct(pred, gold, answer_type)
        else:
            is_correct = check_correct(pred, gold, answer_type)

        if is_correct:
            correct += 1
        total += 1
        elapsed = process_log.get("elapsed_seconds") or 0
        total_elapsed += elapsed

        record = {
            "task_id": task_id,
            "question": question,
            "choices": choices,
            "gold": gold,
            "pred": pred,
            "pred_raw": process_log.get("final_answer_raw"),
            "correct": is_correct,
            "answer_type": answer_type,
            "qtype": task.get("qtype", ""),
            "db_path": db_path,
            "table_name": table_name,
            "mode": process_log.get("mode"),
            "dag": process_log.get("dag"),
            "cache_hit": process_log.get("cache_hit"),
            "elapsed_seconds": elapsed,
            "attempt_errors": attempt_errors,
            "process_error": process_log.get("error"),
            "usage": process_log.get("usage"),
        }
        results.append(record)

        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if debug:
            status = "CORRECT" if is_correct else "WRONG"
            print(f"  pred={repr(pred)}  gold={repr(gold)}  [{status}]")

    qtype_stats = {}
    answer_type_stats = {}
    mode_stats = {}
    for r in results:
        qt = r.get("qtype") or "all"
        qtype_stats.setdefault(qt, {"correct": 0, "total": 0})
        qtype_stats[qt]["total"] += 1
        if r["correct"]:
            qtype_stats[qt]["correct"] += 1

        at = r.get("answer_type") or "unknown"
        answer_type_stats.setdefault(at, {"correct": 0, "total": 0})
        answer_type_stats[at]["total"] += 1
        if r["correct"]:
            answer_type_stats[at]["correct"] += 1

        mode = r.get("mode") or "unknown"
        mode_stats.setdefault(mode, 0)
        mode_stats[mode] += 1

    overall_acc = correct / total if total > 0 else 0
    valid_total = total - errors
    valid_acc = correct / valid_total if valid_total > 0 else 0
    cache_stats = runner.cache_stats()

    lines = [
        f"# AixelAsk Experiment - {benchmark}",
        f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Method**: AixelAsk (QAQP adapter)",
        f"**AixelAsk chat model**: {llm_model or 'default(request_gpt_chat)'}",
        "",
        "## Overall Results",
        f"- Total tasks: {total}",
        f"- Correct: {correct}",
        f"- Errors (no pred): {errors}",
        f"- Overall accuracy: {overall_acc:.2%}",
        f"- Valid accuracy (excl. errors): {valid_acc:.2%}",
        f"- Total elapsed: {total_elapsed:.1f}s",
        "",
        "## Embedding Cache",
        f"- Cache file: {cache_stats.get('cache_path')}",
        f"- Cache size (tables): {cache_stats.get('size', 0)}",
        f"- Cache hits: {cache_stats.get('hits', 0)}",
        f"- Cache misses: {cache_stats.get('misses', 0)}",
        "",
        "## Per Question-Type Breakdown",
    ]
    for qt, s in sorted(qtype_stats.items()):
        acc = s["correct"] / s["total"] if s["total"] > 0 else 0
        lines.append(f"- {qt}: {s['correct']}/{s['total']} = {acc:.2%}")

    lines.extend(["", "## Per Answer-Type Breakdown"])
    for at, s in sorted(answer_type_stats.items()):
        acc = s["correct"] / s["total"] if s["total"] > 0 else 0
        lines.append(f"- {at}: {s['correct']}/{s['total']} = {acc:.2%}")

    lines.extend(["", "## AixelAsk Mode Breakdown"])
    for mode, cnt in sorted(mode_stats.items()):
        lines.append(f"- {mode}: {cnt}")

    summary_text = "\n".join(lines)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"\nResults saved to: {jsonl_path}")
    print(f"Summary saved to: {summary_path}")
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="AixelAsk multi-benchmark experiment runner")
    p.add_argument(
        "--benchmark",
        choices=["tqa", "tqabench", "ltb", "longtablebench", "databench", "wikitq", "wikitq4k"],
        required=True,
        help="Which benchmark to run",
    )
    # TQA-Bench and LongTableBench
    p.add_argument("--scale", default="32k", help="Table scale for TQA/LTB (e.g. 32k, 16k)")
    p.add_argument("--qtype", default=None, help="Filter by question type (TQA only)")
    # LongTableBench
    p.add_argument(
        "--ltb_root",
        default=r"C:/Users/11326/Desktop/Data agent/LongTableBench",
        help="Root directory of LongTableBench",
    )
    p.add_argument("--split", default="single", choices=["single", "multi"], help="LongTableBench split")
    # DataBench
    p.add_argument(
        "--databench_split",
        default="semeval_test",
        choices=["train", "semeval_train", "semeval_dev", "semeval_test"],
        help="DataBench split to use",
    )
    p.add_argument("--databench_cache", default=None, help="HuggingFace cache dir (optional)")
    # WikiTQ
    p.add_argument(
        "--wikitq_root",
        default=r"C:/Users/11326/Desktop/Data agent/ReAcTable/dataset/WikiTableQuestions",
        help="Root directory of WikiTableQuestions",
    )
    p.add_argument("--wikitq_split", default="unseen", choices=["unseen", "seen"], help="WikiTQ split")
    # WikiTQ-4k
    p.add_argument("--wikitq4k_root",
                   default=r"C:/Users/11326/Desktop/Data agent/AixelAsk/dataset/WikiTQ-4k",
                   help="Root directory of WikiTQ-4k dataset")
    p.add_argument("--wikitq4k_split", default="test",
                   choices=["train", "valid", "test", "test&valid", "all"],
                   help="WikiTQ-4k split")
    # Common
    p.add_argument("--samples", type=int, default=50, help="Max number of tasks to run")
    p.add_argument("--offset", type=int, default=0, help="Skip first N tasks")
    p.add_argument("--random_sample", type=int, default=None,
                   help="Randomly sample N tasks from the full dataset (overrides offset/samples slicing)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for --random_sample")
    p.add_argument("--max_retries", type=int, default=2, help="Max retries per task")
    p.add_argument("--dag_attempts", type=int, default=8, help="Max retries for DAG generation")
    p.add_argument("--embedding_cache", default=None, help="Optional embedding cache jsonl path")
    p.add_argument("--llm_model", default=None, help="Optional local model name for request_gpt_chat")
    p.add_argument("--output_dir", default="experiments/aixelask_multi", help="Output directory")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    benchmark = normalize_benchmark_name(args.benchmark)
    total_needed = args.offset + args.samples

    print("Method    : AixelAsk")
    print(f"Benchmark : {benchmark}")
    print(f"Samples   : {args.samples} (offset={args.offset})")
    if args.random_sample:
        print(f"Random    : {args.random_sample} cases, seed={args.seed}")
    print(f"Output    : {args.output_dir}")

    load_limit = 999999 if args.random_sample else total_needed

    if benchmark == "tqa":
        tasks = load_tqabench_tasks(
            scale=args.scale,
            limit=load_limit,
            qtype_filter=args.qtype,
        )
        run_tag = f"scale{args.scale}"
    elif benchmark == "ltb":
        tasks = load_ltb_tasks(
            ltb_root=args.ltb_root,
            split=args.split,
            scale=args.scale,
            limit=load_limit,
        )
        run_tag = f"scale{args.scale}_{args.split}"
    elif benchmark == "databench":
        tasks = load_db_tasks(
            split=args.databench_split,
            limit=load_limit,
            cache_dir=args.databench_cache,
        )
        run_tag = args.databench_split
    elif benchmark == "wikitq":
        tasks = load_wikitq_tasks_wrapper(
            wikitq_root=args.wikitq_root,
            split=args.wikitq_split,
            limit=load_limit,
        )
        run_tag = args.wikitq_split
    elif benchmark == "wikitq4k":
        tasks = load_wikitq4k_tasks_wrapper(
            wikitq4k_root=args.wikitq4k_root,
            split=args.wikitq4k_split,
            limit=load_limit,
        )
        run_tag = f"wikitq4k_{args.wikitq4k_split}"
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    if args.random_sample:
        import random
        rng = random.Random(args.seed)
        if args.random_sample < len(tasks):
            tasks = rng.sample(tasks, args.random_sample)
        run_tag = f"{run_tag}_rand{args.random_sample}_seed{args.seed}"
    else:
        tasks = tasks[args.offset:]
        if args.samples:
            tasks = tasks[: args.samples]
        if args.offset:
            run_tag = f"{run_tag}_from{args.offset}"

    print(f"Loaded {len(tasks)} tasks.")
    if not tasks:
        print("No tasks found. Check benchmark paths and dataset settings.")
        sys.exit(1)

    from collections import Counter
    print("Question types:", dict(Counter(t.get("qtype", "N/A") for t in tasks)))
    print("Answer types  :", dict(Counter(t.get("answer_type", "free_form") for t in tasks)))

    run_experiment(
        tasks=tasks,
        benchmark=benchmark,
        output_dir=args.output_dir,
        debug=args.debug,
        max_retries=args.max_retries,
        run_tag=run_tag,
        embedding_cache_path=args.embedding_cache,
        dag_attempts=args.dag_attempts,
        llm_model=args.llm_model,
    )
