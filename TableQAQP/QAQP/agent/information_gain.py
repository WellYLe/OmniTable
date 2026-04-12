"""
Information Gain 的可量化定义。

核心思想：Information Gain = 该算子能减少多少不确定性

不确定性用熵（Entropy）来衡量：
- 执行前：H_before（当前状态的不确定性）
- 执行后：H_after（执行该算子后的不确定性）
- Information Gain = H_before - H_after
"""
import math


class InformationGainCalculator:
    """
    可量化的 Information Gain 计算器。

    基于以下原则：
    1. 精确算子（SQL/Code）：完全消除不确定性 → IG = 1.0
    2. 近似算子（AQP）：部分消除不确定性 → IG = f(error_bound)
    3. 验证算子（VERIFY/Bootstrap）：减少置信区间 → IG = f(CI_reduction)
    """

    def __init__(self):
        pass

    def compute_ig_for_exact_operator(self, operator, question_type, state):
        """
        精确算子的 Information Gain。

        Args:
            operator: 'NL2SQL' | 'NL2Code'
            question_type: 'aggregation' | 'filter' | 'join' | 'complex'
            state: FSMState

        Returns:
            ig: float in [0, 1]
        """
        # 基础 IG：精确算子完全消除不确定性
        base_ig = 1.0

        # 根据问题类型调整
        if question_type == 'aggregation':
            # 聚合问题：SQL 可以精确回答，但不如 AQP 快
            if operator == 'NL2SQL':
                return 0.9  # 略低于 AQP
            elif operator == 'NL2Code':
                return 0.8  # Python 更慢

        elif question_type == 'filter':
            # 过滤问题：SQL 最擅长
            if operator == 'NL2SQL':
                return 1.0
            elif operator == 'NL2Code':
                return 0.9

        elif question_type == 'join':
            # 连接问题：必须用 SQL
            if operator == 'NL2SQL':
                return 1.0
            elif operator == 'NL2Code':
                return 0.95

        elif question_type == 'complex':
            # 复杂问题：Python 更灵活
            if operator == 'NL2SQL':
                return 0.8
            elif operator == 'NL2Code':
                return 1.0

        return base_ig

    def compute_ig_for_aqp_operator(self, operator, question_type, state,
                                     expected_error_bound=0.1):
        """
        AQP 算子的 Information Gain。

        核心思想：IG 与预期误差成反比
        - error_bound = 0.01 (1%) → IG ≈ 0.99
        - error_bound = 0.1 (10%) → IG ≈ 0.9
        - error_bound = 0.5 (50%) → IG ≈ 0.5

        Args:
            operator: 'AQP-SUM' | 'AQP-AVG' | 'AQP-COUNT' | 'AQP-BOOTSTRAP'
            question_type: 'aggregation' | 'filter' | 'join' | 'complex'
            state: FSMState
            expected_error_bound: 预期的相对误差

        Returns:
            ig: float in [0, 1]
        """
        # AQP 只适用于聚合问题
        if question_type != 'aggregation':
            return 0.1  # 几乎无用

        # 基础 IG：基于预期误差
        # IG = 1 - error_bound（简化模型）
        base_ig = max(0.0, 1.0 - expected_error_bound)

        # Bootstrap 可以减小误差
        if operator == 'AQP-BOOTSTRAP':
            # Bootstrap 通常能将误差减半
            base_ig = max(0.0, 1.0 - expected_error_bound / 2)

        # 状态调整
        if state.value == 'HYPOTHESIS':
            # 假设阶段：快速估算即可，容忍更大误差
            return base_ig * 1.2  # 提升 20%
        elif state.value == 'VERIFICATION':
            # 验证阶段：需要更高精度
            if operator == 'AQP-BOOTSTRAP':
                return base_ig * 1.3  # Bootstrap 更有价值
            else:
                return base_ig * 0.8  # 简单 AQP 价值降低

        return base_ig

    def compute_ig_dynamic(self, operator, context):
        """
        动态计算 Information Gain。

        Args:
            operator: 算子名称
            context: dict with keys:
                - question_type: str
                - state: FSMState
                - current_error_bound: float (当前不确定性)
                - expected_error_bound: float (执行后预期不确定性)

        Returns:
            ig: float in [0, 1]
        """
        question_type = context.get('question_type', 'unknown')
        state = context.get('state')
        current_error = context.get('current_error_bound', 1.0)
        expected_error = context.get('expected_error_bound', 0.1)

        # 精确算子
        if operator in ('NL2SQL', 'NL2Code', 'VERIFY'):
            return self.compute_ig_for_exact_operator(operator, question_type, state)

        # AQP 算子
        elif operator.startswith('AQP-'):
            return self.compute_ig_for_aqp_operator(
                operator, question_type, state, expected_error
            )

        # 工具算子
        elif operator == 'CHOICE-MATCH':
            # 匹配到选项 = 完全确定答案
            return 1.0
        elif operator == 'CORRELATION':
            # 相关性分析提供部分信息
            return 0.6

        return 0.5  # 默认值


# ── 使用示例 ──
if __name__ == '__main__':
    from enum import Enum

    class FSMState(Enum):
        EXPLORATION = "Exploration"
        HYPOTHESIS = "Hypothesis"
        VERIFICATION = "Verification"
        REFINEMENT = "Refinement"

    calculator = InformationGainCalculator()

    # 测试案例 1：聚合问题
    print("=== 聚合问题：What is the average salary? ===")
    context = {
        'question_type': 'aggregation',
        'state': FSMState.HYPOTHESIS,
        'current_error_bound': 1.0,
        'expected_error_bound': 0.1,
    }

    for op in ['NL2SQL', 'AQP-AVG', 'AQP-BOOTSTRAP']:
        ig = calculator.compute_ig_dynamic(op, context)
        print(f"{op:20s} IG = {ig:.3f}")

    # 测试案例 2：过滤问题
    print("\n=== 过滤问题：Which employees earn > 100k? ===")
    context = {
        'question_type': 'filter',
        'state': FSMState.EXPLORATION,
        'current_error_bound': 1.0,
        'expected_error_bound': 0.0,
    }

    for op in ['NL2SQL', 'AQP-AVG']:
        ig = calculator.compute_ig_dynamic(op, context)
        print(f"{op:20s} IG = {ig:.3f}")

    # 测试案例 3：验证阶段
    print("\n=== 验证阶段（已有 AQP 估计，error_bound=0.2）===")
    context = {
        'question_type': 'aggregation',
        'state': FSMState.VERIFICATION,
        'current_error_bound': 0.2,
        'expected_error_bound': 0.05,
    }

    for op in ['AQP-BOOTSTRAP', 'VERIFY']:
        ig = calculator.compute_ig_dynamic(op, context)
        print(f"{op:20s} IG = {ig:.3f}")
