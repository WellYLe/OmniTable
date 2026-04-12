"""
问题类型分类器。

方法 1：基于关键词的规则（快速但不准确）
方法 2：基于 LLM 的分类（准确但需要额外调用）
方法 3：基于特征的机器学习分类器（平衡）
"""
import re
from typing import Literal


QuestionType = Literal['aggregation', 'filter', 'join', 'complex', 'unknown']


class QuestionClassifier:
    """问题类型分类器"""

    def __init__(self, method='rule_based'):
        """
        Args:
            method: 'rule_based' | 'llm_based' | 'ml_based'
        """
        self.method = method

    # ── 方法 1：基于规则的分类（当前实现）──
    def classify_by_rules(self, question: str) -> QuestionType:
        """
        基于关键词规则分类。

        优点：快速，无额外成本
        缺点：不准确，容易误判

        示例：
            "What is the sum of sales?" → aggregation ✓
            "Show me the sum column" → aggregation ✗（误判，实际是 filter）
        """
        if not isinstance(question, str):
            return 'unknown'

        q_lower = question.lower()

        # 聚合关键词（需要更精确的匹配）
        agg_patterns = [
            r'\b(sum|total|average|mean|avg|count|maximum|minimum|max|min)\s+(of|for)?\s+\w+',
            r'how many\s+\w+',
            r'what is the\s+(sum|total|average|count|max|min)',
            r'calculate\s+the\s+(sum|total|average)',
        ]
        for pattern in agg_patterns:
            if re.search(pattern, q_lower):
                return 'aggregation'

        # 过滤关键词
        filter_patterns = [
            r'\bwhere\s+\w+',
            r'\bwhich\s+\w+',
            r'find\s+(all|the)?\s*\w+\s+(where|that|with)',
            r'list\s+(all|the)?\s*\w+',
            r'show\s+(me|all)?\s*\w+\s+(where|that|with)',
        ]
        for pattern in filter_patterns:
            if re.search(pattern, q_lower):
                return 'filter'

        # 连接关键词
        join_keywords = ['join', 'combine', 'merge', 'both', 'together with']
        if any(kw in q_lower for kw in join_keywords):
            return 'join'

        # 复杂关键词
        complex_keywords = ['group by', 'order by', 'having', 'rank', 'top', 'bottom']
        if any(kw in q_lower for kw in complex_keywords):
            return 'complex'

        return 'unknown'

    # ── 方法 2：基于 LLM 的分类（最准确）──
    def classify_by_llm(self, question: str, llm_client) -> QuestionType:
        """
        使用 LLM 分类问题类型。

        优点：准确率高
        缺点：需要额外 LLM 调用（~200 tokens）

        成本权衡：
        - 一次分类调用：~200 tokens
        - 避免错误算子选择：可能节省 >1000 tokens
        - 值得！
        """
        prompt = f"""Classify the following question into ONE of these categories:
- aggregation: questions asking for SUM, AVG, COUNT, MAX, MIN
- filter: questions asking to find/list/show rows matching conditions
- join: questions requiring combining multiple tables
- complex: questions with GROUP BY, ORDER BY, ranking, or complex logic
- unknown: cannot determine

Question: {question}

Output ONLY the category name (one word).
Category:"""

        response = llm_client.query(prompt)
        category = response.strip().lower()

        if category in ('aggregation', 'filter', 'join', 'complex', 'unknown'):
            return category
        else:
            return 'unknown'

    # ── 方法 3：基于特征的 ML 分类器 ──
    def classify_by_ml(self, question: str) -> QuestionType:
        """
        使用机器学习分类器。

        特征：
        1. 关键词 TF-IDF
        2. 问题长度
        3. 是否包含数字
        4. 是否包含比较词（>, <, =）
        5. 是否包含聚合词

        需要预先训练模型（使用标注数据）。
        """
        # 提取特征
        features = self._extract_features(question)

        # 使用预训练模型预测
        # prediction = self.model.predict([features])
        # return prediction[0]

        # 当前未实现，回退到规则
        return self.classify_by_rules(question)

    def _extract_features(self, question: str):
        """提取问题特征"""
        q_lower = question.lower()

        features = {
            'length': len(question),
            'has_number': bool(re.search(r'\d+', question)),
            'has_comparison': bool(re.search(r'[><]=?|equal|greater|less', q_lower)),
            'has_agg_word': bool(re.search(r'sum|avg|count|max|min|total|average', q_lower)),
            'has_filter_word': bool(re.search(r'where|which|find|list|show', q_lower)),
            'has_join_word': bool(re.search(r'join|combine|merge', q_lower)),
            'has_complex_word': bool(re.search(r'group|order|rank|top', q_lower)),
        }

        return features

    # ── 统一接口 ──
    def classify(self, question: str, llm_client=None) -> QuestionType:
        """
        统一分类接口。

        Args:
            question: 问题文本
            llm_client: LLM 客户端（仅 llm_based 方法需要）

        Returns:
            question_type: 问题类型
        """
        if self.method == 'rule_based':
            return self.classify_by_rules(question)
        elif self.method == 'llm_based':
            if llm_client is None:
                raise ValueError("llm_based method requires llm_client")
            return self.classify_by_llm(question, llm_client)
        elif self.method == 'ml_based':
            return self.classify_by_ml(question)
        else:
            raise ValueError(f"Unknown method: {self.method}")


# ── 测试用例 ──
if __name__ == '__main__':
    classifier = QuestionClassifier(method='rule_based')

    test_cases = [
        # 聚合问题
        ("What is the sum of sales?", 'aggregation'),
        ("Calculate the average salary", 'aggregation'),
        ("How many employees are there?", 'aggregation'),
        ("What is the maximum price?", 'aggregation'),

        # 过滤问题
        ("Which employees earn more than 100k?", 'filter'),
        ("Find all products where price > 50", 'filter'),
        ("List employees in the Engineering department", 'filter'),
        ("Show me flights departing from SFO", 'filter'),

        # 连接问题
        ("Join orders and customers", 'join'),
        ("Combine sales data with product info", 'join'),

        # 复杂问题
        ("Top 10 products by revenue", 'complex'),
        ("Group sales by region and calculate total", 'complex'),

        # 易混淆案例
        ("Show me the sum column", 'filter'),  # 不是聚合！
        ("Find the average in the table", 'filter'),  # 不是聚合！
    ]

    print("=== 问题分类测试 ===\n")
    correct = 0
    for question, expected in test_cases:
        predicted = classifier.classify(question)
        status = "✓" if predicted == expected else "✗"
        if predicted == expected:
            correct += 1
        print(f"{status} {question}")
        print(f"  Expected: {expected}, Predicted: {predicted}\n")

    print(f"准确率: {correct}/{len(test_cases)} = {correct/len(test_cases)*100:.1f}%")
