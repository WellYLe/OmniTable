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
            question_type: 'aggregation' | 'filter' | 'join' | 'complex' | 'unknown'
        """
        # 检查缓存
        if question in self._cache:
            return self._cache[question]

        # 构造分类 prompt
        prompt = self._build_classification_prompt(question)

        # 调用 LLM
        response = self.llm.query(prompt)

        # 解析响应
        question_type = self._parse_response(response)

        # 缓存结果
        self._cache[question] = question_type

        return question_type

    def _build_classification_prompt(self, question):
        """构造分类 prompt"""
        prompt = f"""You are a question classifier for table question answering.

Classify the following question into ONE of these categories:

1. **aggregation**: Questions asking for SUM, AVERAGE, COUNT, MAXIMUM, MINIMUM, or TOTAL
   Examples:
   - "What is the sum of sales?"
   - "Calculate the average salary"
   - "How many employees are there?"
   - "What is the maximum price?"

2. **filter**: Questions asking to find, list, or show rows matching certain conditions
   Examples:
   - "Which employees earn more than 100k?"
   - "Find all products where price > 50"
   - "List flights departing from SFO"
   - "Show me employees in Engineering"

3. **join**: Questions requiring combining or merging multiple tables
   Examples:
   - "Join orders and customers"
   - "Combine sales data with product information"
   - "Match employees with their departments"

4. **complex**: Questions with GROUP BY, ORDER BY, ranking, or complex logic
   Examples:
   - "Top 10 products by revenue"
   - "Group sales by region and calculate total"
   - "Rank employees by salary within each department"

5. **unknown**: Cannot determine the type

Question: "{question}"

Output ONLY ONE word (the category name): aggregation, filter, join, complex, or unknown.

Category:"""

        return prompt

    def _parse_response(self, response):
        """解析 LLM 响应"""
        # 清理响应
        response = response.strip().lower()

        # 提取类别
        valid_types = ['aggregation', 'filter', 'join', 'complex', 'unknown']

        for qtype in valid_types:
            if qtype in response:
                return qtype

        # 如果无法识别，返回 unknown
        return 'unknown'

    def classify_batch(self, questions):
        """
        批量分类（可选优化）。

        Args:
            questions: List[str]

        Returns:
            List[str]: 对应的问题类型
        """
        results = []
        for question in questions:
            qtype = self.classify(question)
            results.append(qtype)
        return results


# ── 使用示例 ──
if __name__ == '__main__':
    # 模拟 LLM 客户端
    class MockLLM:
        def query(self, prompt):
            # 简单的规则模拟（实际会调用真实 LLM）
            question = prompt.split('Question: "')[1].split('"')[0].lower()

            if any(kw in question for kw in ['sum', 'average', 'count', 'total', 'max', 'min']):
                return "aggregation"
            elif any(kw in question for kw in ['which', 'find', 'list', 'show']):
                return "filter"
            elif any(kw in question for kw in ['join', 'combine', 'merge']):
                return "join"
            elif any(kw in question for kw in ['top', 'rank', 'group by']):
                return "complex"
            else:
                return "unknown"

    # 测试
    llm = MockLLM()
    classifier = LLMQuestionClassifier(llm)

    test_questions = [
        "What is the sum of sales?",
        "Which employees earn more than 100k?",
        "Join orders and customers",
        "Top 10 products by revenue",
        "Show me the data",
    ]

    print("=== LLM 问题分类测试 ===\n")
    for q in test_questions:
        qtype = classifier.classify(q)
        print(f"Question: {q}")
        print(f"Type: {qtype}\n")

    # 测试缓存
    print("=== 测试缓存（第二次调用不会调用 LLM）===")
    qtype = classifier.classify("What is the sum of sales?")
    print(f"Cached result: {qtype}")
