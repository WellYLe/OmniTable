"""Re-grade LongTableBench result JSONL files with the shared LTB matcher."""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.answer_matcher import check_ltb_correct


def _short(value, limit=500):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _label(path: Path) -> str:
    name = path.stem
    for prefix in ("aixelask_", "autotqa_", "longtablebench_", "tablezoomer_"):
        if name.startswith(prefix):
            return prefix.rstrip("_")
    return name


def regrade_file(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    false_negatives = [
        r for r in rows
        if not r.get("correct")
        and check_ltb_correct(r.get("pred", ""), r.get("gold"), r.get("answer_type", "free_form"))
    ]
    original_correct = sum(bool(r.get("correct")) for r in rows)
    corrected_correct = original_correct + len(false_negatives)
    return rows, false_negatives, original_correct, corrected_correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", nargs="+", type=Path, help="LTB result JSONL file(s)")
    parser.add_argument("--out", type=Path, default=None, help="Output txt report path")
    args = parser.parse_args()

    out = args.out
    if out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = PROJECT_ROOT / "experiments" / f"ltb_false_negative_review_{ts}.txt"

    summary = []
    sections = []
    for path in args.jsonl:
        rows, false_negatives, original_correct, corrected_correct = regrade_file(path)
        total = len(rows)
        name = _label(path)
        qtypes = Counter(r.get("qtype", "") for r in false_negatives)
        summary.append((name, total, original_correct, len(false_negatives), corrected_correct))

        sections.extend([
            f"## {name}",
            f"file: {path}",
            f"total: {total}",
            f"original_correct: {original_correct} ({original_correct / total:.2%})",
            f"false_negatives_found: {len(false_negatives)}",
            f"corrected_correct: {corrected_correct} ({corrected_correct / total:.2%})",
            f"false_negative_qtypes: {dict(qtypes)}",
            "",
        ])
        for i, row in enumerate(false_negatives, 1):
            sections.extend([
                f"[{i}] task_id={row.get('task_id')} qtype={row.get('qtype')} answer_type={row.get('answer_type')}",
                f"question={_short(row.get('question'), 300)}",
                f"gold={_short(row.get('gold'))}",
                f"pred={_short(row.get('pred'))}",
                "",
            ])
        sections.append("")

    lines = [
        "LTB false-negative review",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "Rule: uses benchmarks.answer_matcher.check_ltb_correct.",
        "",
        "Summary:",
    ]
    for name, total, original_correct, flips, corrected_correct in summary:
        lines.append(
            f"- {name}: original {original_correct}/{total}={original_correct / total:.2%}; "
            f"+{flips} false negatives; corrected {corrected_correct}/{total}={corrected_correct / total:.2%}"
        )
    lines.extend([""] + sections)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
