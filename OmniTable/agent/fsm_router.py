"""
FSM-driven feedback router for the OmniTable executor.
Replaces the LLM-driven operator selection with a 4-state FSM
that uses cost-benefit scoring and budget-aware scheduling.

States: Exploration -> Hypothesis -> Verification -> Refinement (loop) -> Terminal
"""
from enum import Enum
import re
from .cost_latency_estimator import CostLatencyEstimator
from .llm_question_classifier import LLMQuestionClassifier
from .fsm_stats import FSMStats


class FSMState(Enum):
    EXPLORATION = "Exploration"
    HYPOTHESIS = "Hypothesis"
    VERIFICATION = "Verification"
    REFINEMENT = "Refinement"
    TERMINAL = "Terminal"


class FSMRouter:
    """
    FSM-driven operator router with budget-aware scheduling.

    Control flow:
        1. select_operator() — pick best operator for current state via
           Score(a) = InformationGain / (alpha * TokenCost + beta * Latency)
        2. Caller executes the operator, gets result + error_bound
        3. transition() — move to next state based on feedback
    """

    # Allowed operators per state
    STATE_OPERATORS = {
        FSMState.EXPLORATION: ["NL2SQL", "NL2Code"],
        FSMState.HYPOTHESIS: [
            "NL2SQL", "NL2Code",
            "AQP-SUM", "AQP-AVG", "AQP-COUNT",
        ],
        FSMState.VERIFICATION: [
            "NL2SQL", "NL2Code",
            "AQP-SUM", "AQP-AVG", "AQP-COUNT",
            "AQP-BOOTSTRAP", "VERIFY", "CHOICE-MATCH",
        ],
        FSMState.REFINEMENT: ["NL2SQL", "NL2Code"],
    }

    # Cost-benefit hyper-parameters
    ALPHA = 1.0   # weight for token cost
    BETA = 0.5    # weight for latency

    def __init__(self, token_budget, target_epsilon=0.05,
                 has_aqp=False, has_choices=False, llm_client=None, fsm_stats=None):
        self.state = FSMState.EXPLORATION
        self.remaining_budget = token_budget
        self.target_epsilon = target_epsilon
        self.has_aqp = has_aqp
        self.has_choices = has_choices
        self.context_memory = []   # [(state, result, error_bound), ...]
        self.step_count = 0
        self.step_records = []     # for stats export after case ends

        # Initialize cost/latency estimator
        self.estimator = CostLatencyEstimator()

        # Initialize LLM question classifier (if LLM client provided)
        self.llm_classifier = None
        if llm_client is not None:
            self.llm_classifier = LLMQuestionClassifier(llm_client)

        # Cross-case statistics
        self.fsm_stats = fsm_stats  # FSMStats instance or None

        # Cache for dynamic cost calculation
        self._question_length = 0
        self._table_size = 0
        self._question_type = None

    # ── Dynamic cost estimation ────────────────────────────────────
    def _estimate_token_cost(self, operator, query, table_info):
        """
        Dynamically estimate token cost using CostLatencyEstimator.
        """
        # Extract context information
        question_len = len(query) if isinstance(query, str) else 100

        if table_info:
            working_df = table_info.get('working_df')
            if working_df is not None and hasattr(working_df, 'shape'):
                row_count, col_count = working_df.shape
            else:
                row_count, col_count = 1000, 10

            aqp_artifacts = table_info.get('aqp_artifacts')
            if aqp_artifacts:
                row_count = aqp_artifacts.get('total_rows', row_count)
                sample_rows = aqp_artifacts.get('sample_row_num', int(row_count * 0.1))
                sample_size = (sample_rows, col_count)
            else:
                sample_size = (int(row_count * 0.1), col_count)
        else:
            row_count, col_count = 1000, 10
            sample_size = (100, 10)

        # Build context for estimator
        context = {
            'question_len': question_len,
            'col_count': col_count,
            'row_count': row_count,
            'sample_size': sample_size,
        }

        # Get cost and latency from estimator
        cost, latency = self.estimator.get_cost_latency(operator, context)
        return cost, latency

    def _detect_question_type(self, query, table_info=None):
        """
        Detect question type from query text.

        Uses LLM classifier if available (accurate but costs ~200 tokens),
        otherwise falls back to rule-based classification.

        Returns:
            'aggregation': SUM/AVG/COUNT/MAX/MIN questions
            'filter': WHERE/FILTER questions
            'join': multi-table questions
            'complex': complex logic (GROUP BY, nested queries)
            'unknown': cannot determine
        """
        if not isinstance(query, str):
            return 'unknown'

        # Some benchmark-specific questions are much safer in Python even when
        # they look like simple filters. Check these before the optional LLM
        # classifier so they cannot be washed out as generic "filter" tasks.
        if self._prefers_nl2code(query, benchmark=(table_info or {}).get('benchmark')):
            return 'code_preferred'

        # Use LLM classifier if available (more accurate)
        if self.llm_classifier is not None:
            return self.llm_classifier.classify(query)

        # Fallback to rule-based classification
        query_lower = query.lower()

        # Correlation keywords (check before aggregation to avoid misclassification)
        corr_patterns = [
            r'\bcorrelation\b',
            r'\bcorrelate\b',
            r'\bpearson\b',
            r'\bcorr\b',
        ]
        for pattern in corr_patterns:
            if re.search(pattern, query_lower):
                return 'correlation'

        # Count keywords (check before generic aggregation)
        count_patterns = [
            r'\bhow many\b',
            r'\bnumber of\b',
            r'\bcount\s+(of|the|all|distinct|unique)\b',
            r'\btotal\s+number\b',
        ]
        for pattern in count_patterns:
            if re.search(pattern, query_lower):
                return 'count'

        # Aggregation keywords (with context)
        agg_patterns = [
            r'\b(sum|total|average|mean|avg|maximum|minimum|max|min)\s+(of|for)?\s+\w+',
            r'what is the\s+(sum|total|average|max|min)',
            r'calculate\s+the\s+(sum|total|average)',
        ]
        for pattern in agg_patterns:
            if re.search(pattern, query_lower):
                return 'aggregation'

        # Filter keywords
        filter_keywords = ['where', 'which', 'find', 'list', 'show']
        if any(kw in query_lower for kw in filter_keywords):
            return 'filter'

        # Join keywords
        join_keywords = ['join', 'combine', 'merge', 'both', 'and']
        if any(kw in query_lower for kw in join_keywords):
            return 'join'

        # Complex keywords
        complex_keywords = ['group by', 'order by', 'having', 'nested', 'subquery', 'rank', 'top']
        if any(kw in query_lower for kw in complex_keywords):
            return 'complex'

        return 'unknown'

    def _prefers_nl2code(self, query, reasoning_plan=None, benchmark=None):
        """Heuristic guardrail for tasks where SQL frequently loses semantics."""
        text_parts = []
        if isinstance(query, str):
            text_parts.append(query.lower())
        if isinstance(reasoning_plan, str):
            text_parts.append(reasoning_plan.lower())
        text = ' '.join(text_parts)
        if not text:
            return False

        bm = str(benchmark or '').lower().strip()

        # Explicit Python/DataFrame cues from the reasoner should be respected.
        # Note: bare 'python' removed — it false-triggers on "Output as a Python list literal".
        if any(cue in text for cue in (
            'nl2code', 'df.iloc', 'df.index', 'dataframe',
            'pd.to_datetime', 'pd.to_numeric', 'iterate', 'scan all rows',
            'use python', 'in python', 'python code', 'python script',
        )):
            return True

        # The aggressive row-order/date/numeric heuristics below are for
        # WikiTQ. DataBench top-k/list/count questions are usually safer in SQL
        # unless the reasoner explicitly asks for code.
        if bm not in ('wikitq', 'wiki_tq', 'wikitablequestions', 'wikitq4k', 'wiki_tq_4k', 'wikitablequestions4k'):
            return False

        code_preferred_patterns = [
            # Physical row/list order and neighboring-row questions.
            r'\b(previous|next)\b',
            r'\b(before|after)\b',
            r'\b(first|last)\b',
            r'\blisted\s+(before|after|above|below|next)\b',
            r'\bdirectly\s+(above|below|before|after)\b',
            r'\bcomes\s+(before|after)\b',
            r'\bon\s+the\s+list\b',
            r'\brank\s+number\b',

            # Same-X-as lookup chains are often multi-step entity completion.
            r'\bsame\s+.+\s+as\b',

            # Date/duration/interval computation and nontrivial comparison.
            r'\bhow\s+long\b',
            r'\byears?\s+(apart|between|did|was|were|has|have)\b',
            r'\bdifference\s+in\b',
            r'\bafter\s+\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b',
            r'\bbefore\s+\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b',

            # Multi-column scans and exact numeric parsing.
            r'\blisted\s+as\b',
            r'\bno\s+listing\b',
            r'\bdid\s+not\s+have\b',
            r'\bnot\s+have\b',
            r'\bat\s+least\b',
            r'\bno\s+more\s+than\b',
            r'\bcombined\b',
            r'\btop\s+\d+\b',
            r'\bfirst\s+\d+\b',
            r'\blast\s+\d+\b',

            # Sorts requiring text/date/numeric normalization are safer in code.
            r'\balphabetical\s+order\b',
            r'\bmost\s+people\b',
            r'\blargest\s+change\b',
            r'\bhighest\s+number\b',
            r'\blowest\b',
        ]
        return any(re.search(pattern, text) for pattern in code_preferred_patterns)

    def _compute_information_gain(self, operator, query, table_info):
        """
        Dynamically compute information gain based on:
        1. Current FSM state
        2. Question type (aggregation vs filter vs join)
        3. Operator capability
        4. Context (has_aqp, has_choices)
        """
        question_type = self._detect_question_type(query, table_info=table_info)

        # ── Base information gain by state ──
        base_gain = {
            FSMState.EXPLORATION: {
                "NL2SQL": 0.9, "NL2Code": 0.7,
            },
            FSMState.HYPOTHESIS: {
                "NL2SQL": 0.7, "NL2Code": 0.6,
                "AQP-SUM": 0.8, "AQP-AVG": 0.8, "AQP-COUNT": 0.8,
            },
            FSMState.VERIFICATION: {
                "NL2SQL": 0.55, "NL2Code": 0.8,
                "AQP-SUM": 0.6, "AQP-AVG": 0.6, "AQP-COUNT": 0.6,
                "AQP-BOOTSTRAP": 0.9, "VERIFY": 0.25,
                "CHOICE-MATCH": 0.5,
            },
            FSMState.REFINEMENT: {
                "NL2SQL": 0.9, "NL2Code": 0.8,
            },
        }

        gain = base_gain.get(self.state, {}).get(operator, 0.3)

        # ── List-type VERIFY boost: list questions need verify-correct cycles ──
        if self.state == FSMState.VERIFICATION and operator == "VERIFY":
            answer_type = (table_info or {}).get('answer_type', '')
            if answer_type == 'list':
                gain = 0.75

        # ── Question-type-aware boost ──
        if question_type == 'aggregation':
            # Aggregation questions: strongly prefer AQP
            if operator.startswith('AQP-'):
                gain *= 1.5  # 50% boost for AQP on aggregation
            elif operator in ('NL2SQL', 'NL2Code'):
                gain *= 0.7  # 30% penalty for LLM on aggregation

        elif question_type == 'count':
            # Count questions: conditional counting, DISTINCT, etc. — NL2Code more reliable
            if operator == 'NL2Code':
                gain *= 1.4
            elif operator == 'NL2SQL':
                gain *= 0.85
            elif operator.startswith('AQP-'):
                gain *= 0.7

        elif question_type == 'correlation':
            # Correlation questions: df.corr() is straightforward and reliable
            if operator == 'NL2Code':
                gain *= 1.5
            elif operator == 'NL2SQL':
                gain *= 0.7
            elif operator.startswith('AQP-'):
                gain *= 0.4

        elif question_type == 'filter':
            # Filter questions: SQL is better than AQP
            if operator == 'NL2SQL':
                gain *= 1.3
            elif operator.startswith('AQP-'):
                gain *= 0.6  # AQP not good at filtering

        elif question_type == 'join':
            # Join questions: must use SQL/Code
            if operator in ('NL2SQL', 'NL2Code'):
                gain *= 1.4
            elif operator.startswith('AQP-'):
                gain *= 0.3  # AQP cannot handle joins

        elif question_type == 'complex':
            # Complex questions: prefer Python for flexibility
            if operator == 'NL2Code':
                gain *= 1.3
            elif operator.startswith('AQP-'):
                gain *= 0.5

        elif question_type == 'code_preferred':
            # Row-order, multi-column, date parsing, and chained lookup tasks
            # repeatedly fail when compressed into SQL. Prefer full-table code.
            if operator == 'NL2Code':
                gain *= 2.0
            elif operator == 'NL2SQL':
                gain *= 0.45
            elif operator.startswith('AQP-'):
                gain *= 0.3

        # ── State-specific adjustments ──
        if self.state == FSMState.HYPOTHESIS and question_type == 'aggregation':
            # In hypothesis stage + aggregation: AQP is king
            if operator.startswith('AQP-'):
                gain *= 1.3  # additional boost

        if self.state == FSMState.VERIFICATION:
            # In verification stage: prefer Bootstrap for uncertainty reduction
            if operator == 'AQP-BOOTSTRAP':
                gain *= 1.2

        # Clamp to [0, 1]
        return min(1.0, gain)

    # ── operator selection ─────────────────────────────────────────
    def select_operator(self, query, table_info=None, reasoning_plan=None):
        """Pick the highest-scoring affordable operator for current state."""
        if self.state == FSMState.TERMINAL:
            return None

        candidates = self.STATE_OPERATORS.get(self.state, [])
        best_op, best_score = None, -1

        # Hard preference for Python in tasks where SQL loses row order or
        # requires brittle text/date/number normalization.
        benchmark = (table_info or {}).get('benchmark') if isinstance(table_info, dict) else None
        if "NL2Code" in candidates and self._prefers_nl2code(query, reasoning_plan, benchmark=benchmark):
            cost, _latency = self._estimate_token_cost("NL2Code", query, table_info)
            if cost <= self.remaining_budget:
                return "NL2Code"

        for op in candidates:
            # Skip AQP operators when artifacts unavailable
            if op.startswith("AQP-") and not self.has_aqp:
                continue
            # Skip CHOICE-MATCH when no choices
            if op == "CHOICE-MATCH" and not self.has_choices:
                continue
            # Skip AQP when working_df has multiple rows (not a scalar result yet)
            if op.startswith("AQP-") and table_info is not None:
                wdf = table_info.get('working_df')
                if wdf is not None and hasattr(wdf, '__len__') and len(wdf) > 1:
                    continue

            # Dynamic cost and latency estimation
            cost, latency = self._estimate_token_cost(op, query, table_info)
            if cost > self.remaining_budget:
                continue  # budget pruning

            # Dynamic information gain
            ig = self._compute_information_gain(op, query, table_info)

            # Boost IG if Reasoner plan recommends this operator
            if reasoning_plan and op.lower() in reasoning_plan.lower():
                if op == "NL2Code":
                    ig = min(1.0, ig * 1.8)
                else:
                    ig = min(1.0, ig * 1.2)

            # Blend with historical gain if enough samples
            if self.fsm_stats:
                hist = self.fsm_stats.get_historical_gain(self.state.value, op)
                if hist is not None:
                    ig = 0.6 * ig + 0.4 * hist

            # Cost-benefit score with separate cost and latency weights
            score = ig / (self.ALPHA * cost + self.BETA * latency)

            # Cross-verification boost: in Verification state, prefer a different operator
            if self.state == FSMState.VERIFICATION and self.step_records:
                last_op = self.step_records[-1].get('operator')
                if last_op == 'NL2SQL' and op == 'NL2Code':
                    score *= 1.5
                elif last_op == 'NL2Code' and op == 'NL2SQL':
                    score *= 1.5

            if score > best_score:
                best_score, best_op = score, op

        return best_op or "Fallback_to_Direct_Answer"

    # ── state transition ───────────────────────────────────────────
    def transition(self, result, error_bound, actual_cost, operator=None):
        """
        Advance FSM based on execution feedback.

        Args:
            result: dict with at least 'is_error' key
            error_bound: relative error (0 = exact, 1 = unknown)
            actual_cost: tokens consumed by this step
            operator: operator used in this step (for stats)
        """
        prev_error_bound = self.context_memory[-1][2] if self.context_memory else 1.0
        self.remaining_budget -= actual_cost
        self.step_count += 1
        self.context_memory.append((self.state, result, error_bound))

        # Record step for stats export
        if operator:
            self.step_records.append({
                'fsm_state': self.state.value,
                'operator': operator,
                'prev_error_bound': prev_error_bound,
                'error_bound': error_bound,
                'token_cost': actual_cost,
            })

        # ── terminal conditions ────────────────────────────────────
        if error_bound <= self.target_epsilon:
            self.state = FSMState.TERMINAL
            return
        if self.remaining_budget <= 0:
            self.state = FSMState.TERMINAL
            return

        # ── error → refinement ─────────────────────────────────────
        is_error = isinstance(result, dict) and result.get("is_error")
        if is_error:
            self.state = FSMState.REFINEMENT
            return

        # ── normal forward transitions ─────────────────────────────
        forward = {
            FSMState.EXPLORATION: FSMState.HYPOTHESIS,
            FSMState.HYPOTHESIS: FSMState.VERIFICATION,
            FSMState.VERIFICATION: FSMState.HYPOTHESIS,  # loop back for multi-step queries
            FSMState.REFINEMENT: FSMState.VERIFICATION,
        }
        self.state = forward.get(self.state, FSMState.TERMINAL)

    # ── stats export ───────────────────────────────────────────────
    def export_stats(self, total_rounds, max_rounds=10):
        """Call after a case ends to update cross-case statistics."""
        if self.fsm_stats and self.step_records:
            self.fsm_stats.update(self.step_records, total_rounds, max_rounds)
            self.fsm_stats.save()
