import json
from pathlib import Path

file_path = Path(r"c:\Users\11326\Desktop\Data agent\TableQAQP\QAQP\experiments\qaqp_multi\databench_semeval_test_fsm_20260413_141123_results.jsonl")

def norm(x):
    if x is None:
        return ""
    return str(x).strip().lower()

def is_match(pred, gold):
    # gold 常见为 list，pred 常见为字符串
    if isinstance(gold, list):
        gold_set = {norm(g) for g in gold}
        if isinstance(pred, list):
            pred_set = {norm(p) for p in pred}
            return pred_set == gold_set
        return norm(pred) in gold_set
    else:
        if isinstance(pred, list):
            return len(pred) == 1 and norm(pred[0]) == norm(gold)
        return norm(pred) == norm(gold)

total = 0
matched = 0
mismatches = []

with file_path.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            mismatches.append((i, "JSON解析失败", str(e), None, None))
            continue

        pred = obj.get("pred")
        gold = obj.get("gold")
        ok = is_match(pred, gold)

        total += 1
        if ok:
            matched += 1
        else:
            mismatches.append((i, obj.get("task_id"), None, pred, gold))

print(f"总样本数: {total}")
print(f"一致数: {matched}")
print(f"不一致数: {total - matched}")
print(f"一致率: {matched / total:.2%}" if total else "一致率: N/A")

# 打印全部不一致样本，便于排查
if mismatches:
    print("\n全部不一致/异常记录：")
    for row in mismatches:
        line_no, task_id, err, pred, gold = row
        if err:
            print(f"[行{line_no}] task_id={task_id} 错误={err}")
        else:
            print(f"[行{line_no}] task_id={task_id} pred={pred} | gold={gold}")