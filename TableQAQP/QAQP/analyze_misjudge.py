"""分析两个log中被误判的条目（本质正确但判定为错误）"""
import re
import ast

def parse_zoomer_wrong(line):
    """Parse zoomer WRONG line format: [DB-semeval_train-N] WRONG  pred='...'  gold='...'"""
    m = re.search(r"\[DB-semeval_train-(\d+)\]\s+WRONG\s+pred='(.*?)'\s+gold='(.*?)'", line)
    if not m:
        m = re.search(r'\[DB-semeval_train-(\d+)\]\s+WRONG\s+pred="(.*?)"\s+gold="(.*?)"', line)
    if not m:
        # mixed quotes
        m = re.search(r"\[DB-semeval_train-(\d+)\]\s+WRONG\s+pred=(.+?)\s+gold=(.+?)\s+running_acc", line)
        if m:
            idx = m.group(1)
            pred = m.group(2).strip("'\"")
            gold = m.group(3).strip("'\"")
            return idx, pred, gold
        return None, None, None
    return m.group(1), m.group(2), m.group(3)

def parse_qaqp_wrong(line):
    """Parse qaqp wrong line format: [N] pred='...'  gold=['...']  ✗"""
    m = re.search(r"\[(\d+)\]\s+pred='(.*?)'\s+gold=\['(.*?)'\]\s+✗", line)
    if not m:
        m = re.search(r'\[(\d+)\]\s+pred="(.*?)"\s+gold=\["(.*?)"\]\s+✗', line)
    if not m:
        # gold=[] case
        m = re.search(r"\[(\d+)\]\s+pred='(.*?)'\s+gold=\[\]\s+✗", line)
        if m:
            return m.group(1), m.group(2), ''
        m = re.search(r'\[(\d+)\]\s+pred="(.*?)"\s+gold=\[\]\s+✗', line)
        if m:
            return m.group(1), m.group(2), ''
        return None, None, None
    return m.group(1), m.group(2), m.group(3)

def is_misjudge(pred, gold):
    """
    判断是否为误判（本质正确但被判为错误）
    返回 (is_misjudge: bool, reason: str)
    """
    if pred is None or gold is None:
        return False, "parse_error"

    # 清理空白
    pred_clean = pred.strip()
    gold_clean = gold.strip()

    # 完全相同
    if pred_clean == gold_clean:
        return True, "exact_match_after_strip"

    # 1. 精度容忍：浮点数差异
    # e.g., pred='512.3292' gold='512.329'
    try:
        p_val = float(pred_clean)
        g_val = float(gold_clean)
        if g_val != 0:
            if abs(p_val - g_val) / abs(g_val) < 0.001:  # 0.1% tolerance
                return True, f"float_tolerance: {pred_clean} vs {gold_clean}"
        elif abs(p_val - g_val) < 1e-6:
            return True, f"float_tolerance: {pred_clean} vs {gold_clean}"
    except (ValueError, TypeError):
        pass

    # 2. 整数 vs 浮点数：e.g., '80.0' vs '80', '1.0' vs '1'
    try:
        p_val = float(pred_clean)
        g_val = float(gold_clean)
        if p_val == g_val:
            return True, f"int_float_equiv: {pred_clean} vs {gold_clean}"
    except (ValueError, TypeError):
        pass

    # 3. List格式差异
    # e.g., pred="['AR', 'KY']" gold="[AR, KY]" (引号差异)
    # e.g., pred="3543402, 3543402, 3543402" gold="[3543402, 3543402, 3543402]"
    pred_list = try_parse_list(pred_clean)
    gold_list = try_parse_list(gold_clean)

    if pred_list is not None and gold_list is not None:
        if len(pred_list) == len(gold_list):
            all_match = True
            for p, g in zip(pred_list, gold_list):
                if not values_equivalent(p, g):
                    all_match = False
                    break
            if all_match:
                return True, f"list_format: {pred_clean} vs {gold_clean}"

    # 4. 日期格式差异
    # e.g., '1979-04-10 00:00:00+00:00' vs '1979-04-10 00:00:00'
    # e.g., '1979-04-10T00:00:00+00:00' vs '1979-04-10 00:00:00'
    # e.g., '1882-09-23 00:00:00+00:00' vs '1882-09-23'
    pred_date = normalize_date(pred_clean)
    gold_date = normalize_date(gold_clean)
    if pred_date and gold_date and pred_date == gold_date:
        return True, f"date_format: {pred_clean} vs {gold_clean}"

    # 5. 布尔值等价：'1' vs 'True', '0' vs 'False'
    bool_map = {'true': True, 'false': False, '1': True, '0': False, 'yes': True, 'no': False}
    if pred_clean.lower() in bool_map and gold_clean.lower() in bool_map:
        if bool_map[pred_clean.lower()] == bool_map[gold_clean.lower()]:
            return True, f"bool_equiv: {pred_clean} vs {gold_clean}"

    # 6. 字符串引号差异 (pred有引号，gold没有，或反之)
    if pred_clean.strip("'\"") == gold_clean.strip("'\""):
        return True, f"quote_diff: {pred_clean} vs {gold_clean}"

    # 7. 'Central African Republic' vs 'Central African Rep.' 等缩写
    if is_abbreviation_match(pred_clean, gold_clean):
        return True, f"abbreviation: {pred_clean} vs {gold_clean}"

    # 8. list中元素顺序不同但内容相同（如果是set语义）
    # 这个不算误判，因为顺序可能有意义，跳过

    # 9. 逗号分隔 vs list格式
    # e.g., pred='Less than $40K, $40K - $60K' gold="['Less than $40K', '$40K - $60K']"
    if gold_list is not None and pred_list is None:
        # 尝试用逗号分割pred
        pred_parts = [x.strip().strip("'\"") for x in pred_clean.split(',')]
        gold_parts = [str(x).strip().strip("'\"") for x in gold_list]
        if pred_parts == gold_parts:
            return True, f"comma_vs_list: {pred_clean} vs {gold_clean}"

    return False, "genuine_error"

def try_parse_list(s):
    """尝试将字符串解析为列表"""
    s = s.strip()

    # 标准Python list
    if s.startswith('[') and s.endswith(']'):
        try:
            result = ast.literal_eval(s)
            if isinstance(result, list):
                return result
        except:
            pass

        # 尝试无引号的list: [AR, KY, VT]
        inner = s[1:-1]
        parts = [x.strip() for x in inner.split(',')]
        if parts:
            return parts

    # 逗号分隔的值
    if ',' in s and not s.startswith('['):
        parts = [x.strip().strip("'\"") for x in s.split(',')]
        if len(parts) > 1:
            return parts

    return None

def values_equivalent(a, b):
    """判断两个值是否等价"""
    a_str = str(a).strip().strip("'\"")
    b_str = str(b).strip().strip("'\"")

    if a_str == b_str:
        return True

    # 数值等价
    try:
        a_val = float(a_str)
        b_val = float(b_str)
        if a_val == b_val:
            return True
        if b_val != 0 and abs(a_val - b_val) / abs(b_val) < 0.001:
            return True
    except (ValueError, TypeError):
        pass

    return False

def normalize_date(s):
    """标准化日期字符串"""
    s = s.strip()
    # Remove timezone info
    s = re.sub(r'\+00:00$', '', s)
    s = re.sub(r'Z$', '', s)
    # Remove T separator
    s = s.replace('T', ' ')
    # Remove time if it's 00:00:00
    s = re.sub(r'\s+00:00:00$', '', s)
    # Check if it looks like a date
    if re.match(r'\d{4}-\d{2}-\d{2}', s):
        return s
    return None

def is_abbreviation_match(pred, gold):
    """检查是否为缩写匹配"""
    # 简单的缩写检测
    # e.g., 'Republic' vs 'Rep.'
    if pred.replace('.', '') == gold.replace('.', ''):
        return True
    # 更复杂的缩写
    if len(pred) > 3 and len(gold) > 3:
        # 如果一个是另一个的前缀加点
        if gold.endswith('.') and pred.startswith(gold[:-1]):
            return True
        if pred.endswith('.') and gold.startswith(pred[:-1]):
            return True
    return False

def analyze_file(filepath, parser_func, name):
    """分析一个log文件中的误判"""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    misjudges = []
    genuine_errors = []
    parse_errors = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        idx, pred, gold = parser_func(line)
        if idx is None:
            parse_errors.append(line)
            continue

        is_mj, reason = is_misjudge(pred, gold)
        if is_mj:
            misjudges.append((idx, pred, gold, reason))
        else:
            genuine_errors.append((idx, pred, gold))

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"总错误数: {len(lines)}")
    print(f"解析失败: {len(parse_errors)}")
    print(f"误判数量: {len(misjudges)}")
    print(f"真实错误: {len(genuine_errors)}")
    print(f"误判率: {len(misjudges)}/{len(misjudges)+len(genuine_errors):.0f} = {len(misjudges)/(len(misjudges)+len(genuine_errors))*100:.1f}%")

    # 按原因分类
    reason_counts = {}
    for _, _, _, reason in misjudges:
        category = reason.split(':')[0]
        reason_counts[category] = reason_counts.get(category, 0) + 1

    print(f"\n误判原因分布:")
    for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")

    print(f"\n误判详情:")
    for idx, pred, gold, reason in misjudges:
        print(f"  [{idx}] {reason}")
        print(f"       pred: {pred[:80]}")
        print(f"       gold: {gold[:80]}")

    if parse_errors:
        print(f"\n解析失败的行 (前5个):")
        for line in parse_errors[:5]:
            print(f"  {line[:100]}")

    return misjudges, genuine_errors

# 分析两个文件
print("分析误判情况（精度容忍、list格式、日期格式等）")
print("="*60)

import os
base_dir = os.path.dirname(os.path.abspath(__file__))
zoomer_mj, zoomer_ge = analyze_file(os.path.join(base_dir, 'zoomer_wrong.txt'), parse_zoomer_wrong, 'Zoomer (zoomer_dsv4_05041548.log)')
qaqp_mj, qaqp_ge = analyze_file(os.path.join(base_dir, 'qaqp_wrong.txt'), parse_qaqp_wrong, 'QAQP (qaqp_dsv4_05112020.log)')
