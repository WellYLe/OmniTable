"""
问题类型分类器 - 简化版测试
"""
import re


def classify_question(question):
    """
    基于规则的问题分类。

    Returns: 'aggregation' | 'filter' | 'join' | 'complex' | 'unknown'
    """
    q_lower = question.lower()

    # 聚合问题
    agg_patterns = [
        r'\b(sum|total|average|mean|avg|count|maximum|minimum|max|min)\s+(of|for)?\s+\w+',
        r'how many\s+\w+',
        r'what is the\s+(sum|total|average|count|max|min)',
    ]
    for pattern in agg_patterns:
        if re.search(pattern, q_lower):
            return 'aggregation'

    # 过滤问题
    if any(kw in q_lower for kw in ['where', 'which', 'find', 'list', 'show']):
        return 'filter'

    # 连接问题
    if any(kw in q_lower for kw in ['join', 'combine', 'merge']):
        return 'join'

    # 复杂问题
    if any(kw in q_lower for kw in ['group by', 'order by', 'rank', 'top']):
        return 'complex'

    return 'unknown'


# 测试
if __name__ == '__main__':
    tests = [
        ("What is the sum of sales?", 'aggregation'),
        ("Which employees earn > 100k?", 'filter'),
        ("Join orders and customers", 'join'),
        ("Top 10 by revenue", 'complex'),
    ]

    for q, expected in tests:
        result = classify_question(q)
        status = "OK" if result == expected else "FAIL"
        print(f"{status}: {q} -> {result} (expected {expected})")
