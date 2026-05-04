"""
从日志里提取答错的题号，生成 task_ids_file，然后单独跑这些题。
用法: python run_wrong.py
"""
import re
import subprocess
import sys
import os

LOG = r"C:\Users\11326\Desktop\Data agent\TableQAQP\QAQP\4kwikitq\qaqp_dsv4_05041047.log"
OUT_IDS = r"C:\Users\11326\Desktop\Data agent\TableQAQP\QAQP\4kwikitq\wrong_ids.txt"

# 1. 从日志提取答错的序号（1-based）
wrong_indices = []
with open(LOG, encoding='utf-8') as f:
    for line in f:
        m = re.search(r'\[(\d+)\] pred=.+?✗', line)
        if m:
            wrong_indices.append(int(m.group(1)) - 1)  # 转成0-based

print(f"Wrong cases: {len(wrong_indices)}")

# 2. 生成 task_ids_file（WikiTQ4k-train-{idx}）
with open(OUT_IDS, 'w', encoding='utf-8') as f:
    for idx in wrong_indices:
        f.write(f"WikiTQ4k-train-{idx}\n")

print(f"Written to {OUT_IDS}")

# 3. 跑实验
os.chdir(r"C:\Users\11326\Desktop\Data agent\TableQAQP\QAQP")
cmd = [
    sys.executable, "experiment_multi.py",
    "--benchmark", "wikitq4k",
    "--wikitq4k_root", r"C:\Users\11326\Desktop\Data agent\AixelAsk\dataset\WikiTQ-4k",
    "--wikitq4k_split", "all",
    "--output_dir", r"C:\Users\11326\Desktop\Data agent\TableQAQP\QAQP\4kwikitq",
    "--samples", str(max(wrong_indices) + 1),  # 确保加载足够多的任务
    "--task_ids_file", OUT_IDS,
]
print("Running:", " ".join(cmd))
subprocess.run(cmd)
