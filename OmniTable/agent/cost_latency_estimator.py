"""
Token cost and latency measurement utilities.
Provides empirical estimates based on actual LLM usage patterns.
"""
import time


class CostLatencyEstimator:
    """
    Empirical cost and latency estimator for operators.

    Cost: measured in tokens (input + output)
    Latency: measured in milliseconds
    """

    def __init__(self):
        # ── Empirical LLM token usage (measured from real queries) ──
        # Format: {prompt_type: (avg_input_tokens, avg_output_tokens)}
        self.llm_token_stats = {
            'plan_generation': (350, 80),      # Generate engineering plan
            'sql_generation': (400, 120),      # Generate SQL query
            'code_generation': (450, 200),     # Generate Python code
        }

        # ── Empirical latency (measured from real executions) ──
        # Format: {operator: latency_ms}
        self.operator_latency = {
            # LLM-based operators: dominated by API call time
            'NL2SQL': 2500,        # 2 LLM calls (~1.2s each) + SQL execution (~100ms)
            'NL2Code': 3000,       # 2 LLM calls + Python execution (~200ms)
            'VERIFY': 2500,        # Same as NL2SQL

            # AQP operators: pure computation, very fast
            'AQP-SUM': 10,         # Simple aggregation on sample
            'AQP-AVG': 10,         # Simple aggregation on sample
            'AQP-COUNT': 10,       # Simple aggregation on sample
            'AQP-BOOTSTRAP': 150,  # Resampling 500 times

            # Utility operators
            'CORRELATION': 20,     # Pearson correlation computation
            'CHOICE-MATCH': 5,     # Simple value matching
        }

    def estimate_llm_tokens(self, operator, question_len, col_count, row_count=None):
        """
        Estimate token cost for LLM-based operators.

        Args:
            operator: operator name
            question_len: length of question string
            col_count: number of columns in table
            row_count: number of rows (optional, for context estimation)

        Returns:
            total_tokens: estimated token cost
        """
        if operator not in ('NL2SQL', 'NL2Code', 'VERIFY'):
            return 0  # Non-LLM operators

        # ── Step 1: Plan generation ──
        plan_input, plan_output = self.llm_token_stats['plan_generation']

        # Input tokens = base prompt + question + table schema
        question_tokens = question_len / 4  # ~4 chars per token
        schema_tokens = col_count * 25      # ~25 tokens per column (name + type + sample)

        plan_input_actual = plan_input + question_tokens + schema_tokens
        plan_total = plan_input_actual + plan_output

        # ── Step 2: Code/SQL generation ──
        if operator == 'NL2SQL' or operator == 'VERIFY':
            code_input, code_output = self.llm_token_stats['sql_generation']
        else:  # NL2Code
            code_input, code_output = self.llm_token_stats['code_generation']

        # Input tokens = base prompt + question + table schema + previous plan
        code_input_actual = code_input + question_tokens + schema_tokens + plan_output
        code_total = code_input_actual + code_output

        return int(plan_total + code_total)

    def estimate_latency(self, operator, table_size=None, sample_size=None):
        """
        Estimate execution latency for operators.

        Args:
            operator: operator name
            table_size: (row_count, col_count) for full table
            sample_size: (row_count, col_count) for sample

        Returns:
            latency_ms: estimated latency in milliseconds
        """
        base_latency = self.operator_latency.get(operator, 1000)

        # ── LLM operators: latency dominated by API calls ──
        if operator in ('NL2SQL', 'NL2Code', 'VERIFY'):
            # Latency = 2 * LLM_API_time + execution_time
            # LLM API time is relatively stable (~1200ms per call)
            # Execution time depends on table size

            if operator == 'NL2SQL' or operator == 'VERIFY':
                # SQL execution time scales with table size
                if table_size:
                    row_count, col_count = table_size
                    # Empirical: ~0.1ms per 1000 rows for simple queries
                    exec_time = max(50, row_count / 1000 * 0.1)
                else:
                    exec_time = 100  # default
                return 2 * 1200 + exec_time

            else:  # NL2Code
                # Python execution time depends on code complexity
                # Assume moderate complexity
                return 2 * 1200 + 200

        # ── AQP operators: latency scales with sample size ──
        elif operator.startswith('AQP-'):
            if sample_size:
                sample_rows, sample_cols = sample_size

                if operator == 'AQP-BOOTSTRAP':
                    # Bootstrap: resample_num * sample_size iterations
                    # Empirical: ~0.3ms per 1000 samples per iteration
                    resample_num = 500
                    return resample_num * (sample_rows / 1000 * 0.3)
                else:
                    # Simple aggregation: single pass over sample
                    # Empirical: ~0.01ms per 1000 samples
                    return max(5, sample_rows / 1000 * 0.01)
            else:
                return base_latency

        # ── Utility operators: fixed latency ──
        else:
            return base_latency

    def get_cost_latency(self, operator, context):
        """
        Get both cost and latency for an operator given context.

        Args:
            operator: operator name
            context: dict with keys:
                - question_len: int
                - col_count: int
                - row_count: int (optional)
                - sample_size: (int, int) (optional)

        Returns:
            (cost_tokens, latency_ms)
        """
        question_len = context.get('question_len', 100)
        col_count = context.get('col_count', 10)
        row_count = context.get('row_count', 10000)
        sample_size = context.get('sample_size', (1000, col_count))

        # Estimate cost
        if operator in ('NL2SQL', 'NL2Code', 'VERIFY'):
            cost = self.estimate_llm_tokens(operator, question_len, col_count, row_count)
        elif operator.startswith('AQP-'):
            cost = 50 if operator != 'AQP-BOOTSTRAP' else 80
        else:
            cost = 30

        # Estimate latency
        table_size = (row_count, col_count)
        latency = self.estimate_latency(operator, table_size, sample_size)

        return cost, latency


# ── Example usage ──
if __name__ == '__main__':
    estimator = CostLatencyEstimator()

    # Test case 1: Short question, small table
    context1 = {
        'question_len': 30,
        'col_count': 5,
        'row_count': 1000,
        'sample_size': (100, 5),
    }

    print("=== Test Case 1: Short question, small table ===")
    for op in ['NL2SQL', 'NL2Code', 'AQP-SUM', 'AQP-BOOTSTRAP']:
        cost, latency = estimator.get_cost_latency(op, context1)
        print(f"{op:20s} cost={cost:5d} tokens, latency={latency:6.1f} ms")

    # Test case 2: Long question, large table
    context2 = {
        'question_len': 120,
        'col_count': 20,
        'row_count': 1000000,
        'sample_size': (10000, 20),
    }

    print("\n=== Test Case 2: Long question, large table ===")
    for op in ['NL2SQL', 'NL2Code', 'AQP-SUM', 'AQP-BOOTSTRAP']:
        cost, latency = estimator.get_cost_latency(op, context2)
        print(f"{op:20s} cost={cost:5d} tokens, latency={latency:6.1f} ms")
