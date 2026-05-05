import re

def parse_zoomer(path):
    z = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = re.search(r'\[WikiTQ4k-train-(\d+)\] (CORRECT|WRONG)\s+pred=(.+?)\s+gold=(.+?)\s+running_acc', line)
            if m:
                z[int(m.group(1))] = (m.group(2)=='CORRECT', m.group(3).strip(), m.group(4).strip())
    return z

def parse_qaqp(log_offsets):
    q = {}
    for log, offset in log_offsets:
        with open(log, encoding='utf-8') as f:
            for line in f:
                m = re.search(r'\[(\d+)\] pred=(.+?)\s+gold=(.+?)\s+(✓|✗)', line)
                if m:
                    global_idx = int(m.group(1)) - 1 + offset
                    q[global_idx] = (m.group(4)=='✓', m.group(2).strip(), m.group(3).strip())
    return q

base = r"C:\Users\11326\Desktop\Data agent\TableQAQP\QAQP\4kwikitq"
z = parse_zoomer(base + r"\zoomer_dsv4_05041241.log")
q = parse_qaqp([
    (base + r"\qaqp_dsv4_0504_0_1001.log",   0),
    (base + r"\qaqp_dsv4_0504_100_2001.log", 100),
    (base + r"\qaqp_dsv4_0504_200_3001.log", 200),
    (base + r"\qaqp_dsv4_0504_300_4001.log", 300),
    (base + r"\qaqp_dsv4_0504_400_5001.log", 400),
])

print(f"Zoomer: {len(z)} tasks, {sum(v[0] for v in z.values())} correct = {sum(v[0] for v in z.values())/len(z)*100:.1f}%")
print(f"QAQP:   {len(q)} tasks, {sum(v[0] for v in q.values())} correct = {sum(v[0] for v in q.values())/len(q)*100:.1f}%")

common = set(z) & set(q)
z_only  = sorted(i for i in common if z[i][0] and not q[i][0])
q_only  = sorted(i for i in common if q[i][0] and not z[i][0])
both_wrong = sorted(i for i in common if not z[i][0] and not q[i][0])

print(f"\nCommon: {len(common)}")
print(f"Zoomer wins (z+ q-): {len(z_only)}")
print(f"QAQP wins  (q+ z-): {len(q_only)}")
print(f"Both wrong:         {len(both_wrong)}")

def safe(s, n=30):
    return s.encode('ascii','replace').decode()[:n]

print("\n--- Zoomer wins (first 40) ---")
for i in z_only[:40]:
    print(f"  [{i:3d}] gold={safe(z[i][2],35):35s} z={safe(z[i][1],25):25s} q={safe(q[i][1],30)}")

print("\n--- Both wrong (first 30) ---")
for i in both_wrong[:30]:
    print(f"  [{i:3d}] gold={safe(z[i][2],35):35s} z={safe(z[i][1],20):20s} q={safe(q[i][1],30)}")
