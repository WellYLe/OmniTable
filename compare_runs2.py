import re

def parse_results(path):
    results = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = re.search(r'\[(\d+)\] pred=(.+?)  gold=(.+?)  (.)', line)
            if m:
                idx = int(m.group(1))
                correct = (m.group(4) == '✓')
                results[idx] = (correct, m.group(2).strip(), m.group(3).strip())
    return results

base = "C:/Users/11326/Desktop/Data agent/TableQAQP/QAQP/4kwikitq/"
r1507 = parse_results(base + "qaqp_dsv4_05031507.log")
r2154 = parse_results(base + "qaqp_dsv4_05032154.log")
r2331 = parse_results(base + "qaqp_dsv4_05032331.log")

# Exclude yes/no mapping cases: gold is yes/no/true/false/1/0
BOOL_VALS = {"'yes'", "'no'", "'true'", "'false'", "'1'", "'0'",
             "['yes']", "['no']", "['true']", "['false']", "['1']", "['0']"}

def is_bool_case(gold):
    return gold.lower() in BOOL_VALS

# True regression excluding bool cases
regressed = [i for i in r1507
             if r1507[i][0]
             and i in r2154 and not r2154[i][0]
             and i in r2331 and not r2331[i][0]
             and not is_bool_case(r1507[i][2])]

# Categorize
empty_both = [i for i in regressed if r2154[i][1] in ("''", '""', "''") and r2331[i][1] in ("''", '""', "''")]
wrong_val   = [i for i in regressed if i not in empty_both]

print(f"Non-bool regressions: {len(regressed)}")
print(f"  Empty in both new runs: {len(empty_both)}")
print(f"  Wrong value in both:    {len(wrong_val)}")

print("\n--- Empty answer regressions ---")
for i in sorted(empty_both):
    print(f"  [{i:3d}] gold={r1507[i][2]!r:40s} 1507={r1507[i][1]!r}")

print("\n--- Wrong value regressions ---")
for i in sorted(wrong_val):
    print(f"  [{i:3d}] gold={r1507[i][2]!r:40s} 1507={r1507[i][1]!r:25s} 2154={r2154[i][1]!r}")
