"""
基于 LLM 的问题类型分类器。
一次性调用 LLM 判断问题类型，准确率高，成本可控（~200 tokens）。
"""


class LLMQuestionClassifier:
    """使用 LLM 分类问题类型"""

    def __init__(self, llm_client):
        """
        Args:
            llm_client: GPTPOOL 实例（来自 base_agent.py）
        """
        self.llm = llm_client
        self._cache = {}  # 缓存分类结果，避免重复调用

    def classify(self, question):
        """
        使用 LLM 分类问题类型。

        Args:
            question: 问题文本

        Returns:
            question_type: 'aggregation' | 'count' | 'correlation' | 'filter' | 'join' | 'complex' | 'unknown'
        """
        # 检查缓存
        if question in self._cache:
            return self._cache[question]

        # 构造分类 prompt
        prompt = f"""Classify this table question into ONE category:

Categories:
- aggregation: SUM, AVG, TOTAL, MAX, MIN
- count: COUNT, "how many", "number of", counting with conditions
- correlation: correlation coefficient between columns
- filter: find/list/show rows matching conditions
- join: combine multiple tables
- complex: GROUP BY, ORDER BY, ranking
- unknown: cannot determine

Question: {question}

Output ONLY ONE word (the category):"""

        # 调用 LLM
        try:
            response = self.llm.query(prompt)
            question_type = self._parse_response(response)
        except Exception:
            # LLM 调用失败，回退到 unknown
            question_type = 'unknown'

        # 缓存结果
        self._cache[question] = question_type

        return question_type

    def _parse_response(self, response):
        """解析 LLM 响应"""
        response = response.strip().lower()
        valid_types = ['aggregation', 'count', 'correlation', 'filter', 'join', 'complex', 'unknown']

        for qtype in valid_types:
            if qtype in response:
                return qtype

        return 'unknown'
