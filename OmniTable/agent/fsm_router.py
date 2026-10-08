"""
FSM-driven feedback router for the OmniTable executor.
Replaces the LLM-driven operator selection with a 4-state FSM
that uses cost-benefit scoring and budget-aware scheduling.

States: Exploration -> Hypothesis -> Verification -> Refinement (loop) -> Terminal
"""
from enum import Enum
import re
import json
import math
from .cost_latency_estimator import CostLatencyEstimator
from .fsm_stats import FSMStats


class FSMState(Enum):
    EXPLORATION = "Exploration"
    HYPOTHESIS = "Hypothesis"
    VERIFICATION = "Verification"
    REFINEMENT = "Refinement"
    TERMINAL = "VerifiedTerminal"
    BUDGET_EXIT = "BudgetExit"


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
        FSMState.EXPLORATION: ["LOOKUP"],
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
                 has_aqp=False, has_choices=False, llm_client=None, fsm_stats=None, requires_exact=True, confidence_threshold=0.80,
                 exploration_coefficient=0.10):
        if not 0 < confidence_threshold <= 1 or exploration_coefficient < 0 or token_budget < 0 or target_epsilon <= 0:
            raise ValueError('Invalid routing parameters')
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

        # Cross-case statistics
        self.fsm_stats = fsm_stats.snapshot() if fsm_stats else FSMStats(read_only=True)
        self.requires_exact = requires_exact
        self.confidence_threshold = float(confidence_threshold)
        self.exploration_coefficient = float(exploration_coefficient)
        self.evidence_score = 0.0
        self.evidence_sources = set()
        self.candidate_id = None
        self.conflict = False
        self.pending_context = None
        self.termination_reason = None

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
    def context_key(self, query, table_info=None):
        info = table_info or {}
        df = info.get('working_df')
        rows = info.get('row_count', len(df) if df is not None else 0)
        columns = len(df.columns) if df is not None else 0
        numeric = len(df.select_dtypes(include=['number']).columns) / max(columns, 1) if df is not None else 0
        missing = float(df.isna().mean().mean()) if df is not None and columns and len(df) else 0
        bucket = lambda x: 'low' if x < 0.33 else 'medium' if x < 0.67 else 'high'
        uncertainty = 'conflicting' if self.conflict else 'bounded' if (info.get('last_result') or {}).get('ci_lower') is not None else 'absent'
        return json.dumps([self.state.value, self._detect_question_type(query, info),
                           int(math.log2(1 + max(0, rows))), info.get('table_count', 1),
                           info.get('header_depth', 1), bucket(numeric), bucket(missing),
                           uncertainty], separators=(',', ':'))

    def select_operator(self, query, table_info=None, reasoning_plan=None):
        if self.state in (FSMState.TERMINAL, FSMState.BUDGET_EXIT):
            return None
        info = table_info or {}
        self.pending_context = self.context_key(query, info)
        candidates = self.STATE_OPERATORS.get(self.state, [])
        if self.state == FSMState.VERIFICATION:
            candidates = ['VERIFY']
        self.routing_scores = {}
        best_op, best_score = None, -math.inf
        for op in candidates:
            unsupported_approximation = re.search(r'\b(distinct|unique|fraction|percentage|ratio|maximum|minimum|median|correlation|rank|or)\b|group\s+by', query, re.I)
            if op.startswith('AQP-') and (not self.has_aqp or self.requires_exact or unsupported_approximation):
                continue
            if op.startswith('AQP-'):
                aggregate = info.get('aggregate_type')
                if aggregate not in ('sum', 'avg', 'count') or op != 'AQP-' + aggregate.upper():
                    continue
            if op == 'CHOICE-MATCH' and not self.has_choices:
                continue
            token_prior, latency_prior = (0, 1) if op == 'LOOKUP' else self._estimate_token_cost(op, query, info)
            gain_prior = self._compute_information_gain(op, query, info)
            if op == 'VERIFY':
                gain_prior = 0.95
            if reasoning_plan and op.lower() in reasoning_plan.lower():
                gain_prior = min(1.0, gain_prior * 1.2)
            if op == 'NL2Code' and self._prefers_nl2code(query, reasoning_plan, info.get('benchmark')):
                gain_prior = min(1.0, gain_prior * 1.5)
            estimates = self.fsm_stats.estimates(self.pending_context, op, {
                'gain': gain_prior, 'token_cost': token_prior,
                'latency_ms': latency_prior, 'failure': 0.05})
            if estimates['token_cost'] > self.remaining_budget:
                continue
            bonus = math.sqrt(math.log1p(estimates['context_count']) / (1 + estimates['count']))
            denominator = estimates['token_cost'] / max(1, self.remaining_budget) + estimates['latency_ms'] / 3000 + 1e-9
            score = (estimates['gain'] + self.exploration_coefficient * bonus) / denominator - estimates['failure']
            self.routing_scores[op] = score
            if score > best_score:
                best_op, best_score = op, score
        if best_op is None:
            self.state = FSMState.BUDGET_EXIT
            self.termination_reason = 'NoAffordableOperator'
        return best_op

    def transition(self, result, error_bound, actual_cost, operator=None,
                   feedback=None, latency_ms=0):
        feedback = feedback or {}
        state_before = self.state
        self.remaining_budget -= max(0, actual_cost)
        self.step_count += 1
        failed = bool(result.get('is_error')) or bool(feedback.get('failed'))
        validity = float(not failed)
        progress = max(0, min(1, float(feedback.get('delta_u', 0))))
        agreement = float(feedback.get('agreement', 0))
        statistical = bool(feedback.get('statistical_bound'))
        penalty = min(1, max(0, error_bound) / self.target_epsilon) if statistical else 0
        local = 0.30 * validity + 0.25 * progress + 0.20 * agreement - 0.15 * penalty - 0.10 * failed
        self.step_records.append({
            'fsm_state': state_before.value, 'context_key': self.pending_context or state_before.value,
            'operator': operator, 'error_bound': error_bound if statistical else None,
            'token_cost': actual_cost, 'latency_ms': latency_ms, 'failed': failed,
            'local_progress': local, 'feedback_confidence': float(feedback.get('confidence', validity * 0.5)),
            'feedback': feedback,
        })
        self.context_memory.append((state_before, result, error_bound))
        if failed or agreement < 0:
            self.conflict = True
            self.state = FSMState.REFINEMENT
        else:
            candidate = feedback.get('candidate_id')
            if candidate is not None and candidate != self.candidate_id:
                self.candidate_id = candidate
                self.evidence_score = 0.0
                self.evidence_sources.clear()
                self.conflict = False
            if state_before == FSMState.VERIFICATION:
                source = feedback.get('evidence_source')
                if source and source not in self.evidence_sources:
                    self.evidence_sources.add(source)
                    self.evidence_score = max(0, min(1, self.evidence_score + agreement * progress))
                exactness_ok = not feedback.get('approximate', False) or (not self.requires_exact and statistical and error_bound <= self.target_epsilon)
                precision_ok = statistical and error_bound <= self.target_epsilon
                complete = bool(feedback.get('subgoals_complete'))
                if complete and not self.conflict and exactness_ok and (self.evidence_score >= self.confidence_threshold or precision_ok):
                    self.state = FSMState.TERMINAL
                    self.termination_reason = 'VerifiedTerminal'
                    return
                self.state = FSMState.REFINEMENT
            elif self.candidate_id is not None:
                self.state = FSMState.VERIFICATION
            else:
                self.state = FSMState.HYPOTHESIS
        if self.remaining_budget <= 0:
            self.state = FSMState.BUDGET_EXIT
            self.termination_reason = 'BudgetExit'

    def export_stats(self, total_rounds, max_rounds=6):
        """Return observations; the query owner performs persistent updates."""
        return list(self.step_records)
