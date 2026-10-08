"""Query budgets and evidence comparisons without reference answers."""
import ast
import json
import math


class QueryBudgetExceeded(RuntimeError):
    pass


class QueryRuntime:
    def __init__(self, token_limit=10000, step_limit=6, requires_exact=True):
        if int(token_limit) <= 0 or int(step_limit) <= 0:
            raise ValueError('Query budgets must be positive')
        self.token_limit = int(token_limit)
        self.step_limit = int(step_limit)
        self.requires_exact = bool(requires_exact)
        self.tokens = 0
        self.steps = 0
        self.records = []
        self.events = []
        self.progress_sources = set()
        self.termination_reason = None

    @property
    def remaining_tokens(self):
        return max(0, self.token_limit - self.tokens)

    def charge(self, tokens):
        self.tokens += max(0, int(tokens))

    def allowance(self, prompt_tokens, requested):
        remaining = self.remaining_tokens - int(prompt_tokens)
        if remaining <= 0:
            self.termination_reason = 'BudgetExit'
            raise QueryBudgetExceeded('Query token budget exhausted')
        return min(int(requested), remaining)

    def begin_step(self):
        if self.steps >= self.step_limit or self.remaining_tokens <= 0:
            self.termination_reason = 'BudgetExit'
            raise QueryBudgetExceeded('Query operator budget exhausted')
        self.steps += 1


def canonical_value(value):
    if hasattr(value, 'values') and hasattr(value, 'shape'):
        rows = value.values.tolist()
        value = rows[0][0] if value.shape == (1, 1) else rows
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            return value.strip().casefold()
    if isinstance(value, dict):
        return {str(k): canonical_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical_value(x) for x in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def values_agree(left, right, tolerance=1e-6):
    left, right = canonical_value(left), canonical_value(right)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(values_agree(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(values_agree(left[k], right[k], tolerance) for k in left)
    return left == right


def fingerprint(value):
    return json.dumps(canonical_value(value), sort_keys=True, default=str)
