"""
QAQPJudge: Evaluates sampling quality (pre-execution) and execution step quality (mid-execution).
Combines rule-based checks with LLM assessment.
"""
import sys
import os
import json
from copy import deepcopy

current_dir = os.path.dirname(os.path.abspath(__file__))
autoprep_path = os.path.join(current_dir, '../../../AutoPrep')
if autoprep_path not in sys.path:
    sys.path.insert(0, autoprep_path)

from .base_agent import Agent
from global_values import LLM_NAME, cut_log

from ..prompt.judge_prompt import DEMO_JUDGE, QUERY_JUDGE, DEMO_EXEC_JUDGE, QUERY_EXEC_JUDGE


class QAQPJudge(Agent):
    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/qaqp_log', logger_file='qaqp.log'):
        super().__init__(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file, agent_name='judge')

    def _strip_json(self, text):
        if not isinstance(text, str):
            return ''
        raw = text.strip()
        if "```json" in raw:
            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in raw:
            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
        return raw

    def _build_sampling_summary(self, sampling_package, question):
        """Build a human-readable sampling summary for the prompt."""
        lines = []
        row_count = sampling_package.get('row_count', 0)
        sample_df = sampling_package.get('sample_rows')
        sample_count = len(sample_df) if sample_df is not None else 0
        ratio = sample_count / max(row_count, 1) * 100

        lines.append(f'  - Total rows in original table: {row_count}')
        lines.append(f'  - Sampled rows: {sample_count} ({ratio:.1f}%)')

        # Check relevant columns
        qa = sampling_package.get('question_analysis', {})
        relevant = qa.get('relevant_columns', [])
        if sample_df is not None and relevant:
            found = [c for c in relevant if c in sample_df.columns]
            lines.append(f'  - Relevant columns present: {found} ({"all found" if len(found) == len(relevant) else f"missing: {set(relevant) - set(found)}"})')

        # Column stats excerpts
        column_stats = sampling_package.get('column_stats', {})
        for col in relevant[:3]:
            if col in column_stats:
                stat = column_stats[col]
                stat_parts = []
                if 'min' in stat:
                    stat_parts.append(f'min={stat["min"]}, max={stat["max"]}')
                if stat.get('mean') is not None:
                    stat_parts.append(f'mean={stat["mean"]}')
                if stat.get('nunique'):
                    stat_parts.append(f'nunique={stat["nunique"]}')
                if stat.get('sample_values'):
                    stat_parts.append(f'sample_values={stat["sample_values"][:4]}')
                if stat_parts:
                    lines.append(f'  - Column stats for \'{col}\': {", ".join(stat_parts)}')

        # AQP status
        aqp = sampling_package.get('aqp_artifacts')
        if aqp:
            target = aqp.get('target_column', '?')
            conds = aqp.get('condition_columns', [])
            lines.append(f'  - AQP artifacts: built (target={target}, conditions={conds})')
        else:
            lines.append(f'  - AQP artifacts: not built')

        return '\n'.join(lines)

    def _rule_based_check(self, sampling_package):
        """
        Weighted heuristic checks on sampling quality.
        Uses weighted scoring with category-specific weights:
        - Sample adequacy (0.4): row count, ratio, strategy match
        - Column coverage (0.3): relevant columns present
        - AQP readiness (0.3): artifacts built for aggregation questions
        """
        row_count = sampling_package.get('row_count', 0)
        sample_df = sampling_package.get('sample_rows')
        sample_count = len(sample_df) if sample_df is not None else 0
        ratio = sample_count / max(row_count, 1)
        qa = sampling_package.get('question_analysis', {})
        qtype = qa.get('question_type', 'unknown')

        issues = []

        # --- Score component: Sample Adequacy (weight=0.4) ---
        adequacy_score = 0.5  # baseline
        if qtype in ('sum', 'count', 'average', 'difference'):
            if ratio >= 0.05:
                adequacy_score = 1.0
            elif ratio >= 0.01:
                adequacy_score = 0.6
            else:
                adequacy_score = 0.2
                issues.append(f'Sample ratio too low ({ratio:.4f}) for aggregation')
        elif qtype in ('row_match', 'item_select'):
            if sample_count >= 100:
                adequacy_score = 1.0
            elif sample_count >= 50:
                adequacy_score = 0.8
            elif sample_count >= 20:
                adequacy_score = 0.5
            else:
                adequacy_score = 0.2
                issues.append(f'Too few rows ({sample_count}) for row matching')
        else:
            if sample_count >= 50:
                adequacy_score = 0.9
            elif sample_count >= 20:
                adequacy_score = 0.6
            else:
                adequacy_score = 0.3

        # --- Score component: Column Coverage (weight=0.3) ---
        coverage_score = 1.0
        relevant = qa.get('relevant_columns', [])
        if sample_df is not None and relevant:
            found = [c for c in relevant if c in sample_df.columns]
            coverage = len(found) / max(len(relevant), 1)
            coverage_score = coverage
            if coverage < 1.0:
                missing = set(relevant) - set(found)
                issues.append(f'Missing columns: {missing}')

        # --- Score component: AQP Readiness (weight=0.3) ---
        aqp_score = 1.0  # default good if not needed
        if qtype in ('sum', 'count', 'average', 'difference') and qa.get('needs_aqp'):
            if sampling_package.get('aqp_artifacts'):
                aqp_score = 1.0
            else:
                aqp_score = 0.3
                issues.append('AQP artifacts not built for aggregation question')
        elif not qa.get('needs_aqp'):
            aqp_score = 1.0  # Not needed, full marks

        # Weighted combination
        score = 0.4 * adequacy_score + 0.3 * coverage_score + 0.3 * aqp_score
        score = max(0.0, min(1.0, score))

        if score >= 0.7:
            quality_level = 'high'
        elif score >= 0.45:
            quality_level = 'medium'
        else:
            quality_level = 'low'

        approved = quality_level != 'low'

        return {
            'approved': approved,
            'quality_score': round(score, 4),
            'quality_level': quality_level,
            'score_breakdown': {
                'adequacy': round(adequacy_score, 4),
                'coverage': round(coverage_score, 4),
                'aqp_readiness': round(aqp_score, 4),
            },
            'reason': '; '.join(issues) if issues else 'Sampling quality is adequate',
            'suggestion': None if approved else {
                'resample_columns': qa.get('filter_columns', []),
                'increase_budget': True,
                'switch_strategy': 'filter_first' if qtype in ('row_match', 'item_select') else None
            }
        }

    def process(self, sampling_package, question):
        """
        Pre-execution judge: evaluate whether sampling is sufficient for the question.
        Returns: {approved, quality_score, quality_level, reason, suggestion}
        """
        # Rule-based check
        rule_result = self._rule_based_check(sampling_package)

        # LLM check
        qa = sampling_package.get('question_analysis', {})
        qtype = qa.get('question_type', 'unknown')
        summary = self._build_sampling_summary(sampling_package, question)

        prompt = DEMO_JUDGE + '\n\n' + QUERY_JUDGE.format(
            question=question,
            question_type=qtype,
            sampling_summary=summary,
            error='None'
        )

        try:
            self.logger.log_message(line_limit=cut_log, level='debug',
                msg=f'[LLM Request] Caller: Judge.process\nQuery Prompt: {prompt[-500:]}')
            raw = self.gpt.query(prompt)
            self.logger.log_message(line_limit=False, level='debug',
                msg=f'[LLM Response]\nJudge Output: {raw}')
            llm_result = json.loads(self._strip_json(raw))
        except Exception:
            llm_result = rule_result

        # Merge: trust rule-based for hard facts, LLM for soft judgment
        final = deepcopy(rule_result)
        if isinstance(llm_result, dict):
            if isinstance(llm_result.get('quality_score'), (int, float)):
                llm_score = max(0.0, min(1.0, float(llm_result['quality_score'])))
                merged_score = round((rule_result['quality_score'] + llm_score) / 2, 4)
                final['quality_score'] = merged_score
                # Recompute quality_level and approved from merged score
                if merged_score >= 0.7:
                    final['quality_level'] = 'high'
                elif merged_score >= 0.45:
                    final['quality_level'] = 'medium'
                else:
                    final['quality_level'] = 'low'
                final['approved'] = final['quality_level'] != 'low'
            if isinstance(llm_result.get('reason'), str) and llm_result['reason'].strip():
                final['reason'] = llm_result['reason'].strip()
            if isinstance(llm_result.get('suggestion'), dict) and not final['approved']:
                final['suggestion'] = llm_result['suggestion']

        self.logger.log_message(msg=f'Judge Final: {json.dumps(final, ensure_ascii=False, default=str)}')
        return final

    def judge_execution(self, step_description, step_result, question, plan, previous_context=''):
        """
        Mid-execution judge: evaluate whether an execution step is reasonable.
        Returns: {step_ok, confidence, issue, suggestion}
        """
        prompt = DEMO_EXEC_JUDGE + '\n\n' + QUERY_EXEC_JUDGE.format(
            question=question,
            plan=plan,
            step_description=step_description,
            step_result=str(step_result)[:500],
            previous_context=str(previous_context)[:300]
        )

        default = {'step_ok': True, 'confidence': 0.5, 'issue': None, 'suggestion': None}

        try:
            self.logger.log_message(line_limit=cut_log, level='debug',
                msg=f'[LLM Request] Caller: Judge.judge_execution\nQuery Prompt: {prompt[-500:]}')
            raw = self.gpt.query(prompt)
            self.logger.log_message(line_limit=False, level='debug',
                msg=f'[LLM Response]\nExec Judge Output: {raw}')
            result = json.loads(self._strip_json(raw))
            if isinstance(result.get('step_ok'), bool):
                default['step_ok'] = result['step_ok']
            if isinstance(result.get('confidence'), (int, float)):
                default['confidence'] = float(result['confidence'])
            if isinstance(result.get('issue'), str):
                default['issue'] = result['issue']
            if isinstance(result.get('suggestion'), str):
                default['suggestion'] = result['suggestion']
        except Exception:
            pass

        return default
