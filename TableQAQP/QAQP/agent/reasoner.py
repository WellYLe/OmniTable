"""
QAQPReasoner: Creates and revises reasoning plans with operator tags.
Like AutoTQA's Planner but AQP-aware, with CI-based finalization.
"""
import sys
import os
import json
import re
from copy import deepcopy

current_dir = os.path.dirname(os.path.abspath(__file__))
autoprep_path = os.path.join(current_dir, '../../../AutoPrep')
if autoprep_path not in sys.path:
    sys.path.insert(0, autoprep_path)

from .base_agent import Agent
from global_values import LLM_NAME, cut_log

from .aqp_ops import AQPOperators
from ..prompt.reasoner_prompt import QUERY_REASONER, QUERY_MODIFY_REASONER
from ..prompt.prompt_dispatch import get_prompts


class QAQPReasoner(Agent):
    # CI width / |estimate| threshold for finalization
    # 0.15 = 15% relative CI width is tight enough to accept
    DEFAULT_CI_THRESHOLD = 0.15

    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/qaqp_log', logger_file='qaqp.log',
                 ci_threshold=None, benchmark=None):
        super().__init__(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file, agent_name='reasoner')
        self.ci_threshold = ci_threshold if ci_threshold is not None else self.DEFAULT_CI_THRESHOLD
        self.benchmark = benchmark

    def _parse_plan(self, text):
        """Extract plan text from backtick-wrapped output."""
        if not isinstance(text, str):
            return ''
        raw = text.strip()
        if '```' in raw:
            parts = raw.split('```')
            if len(parts) >= 2:
                return parts[1].strip()
        return raw

    def process(self, sampling_package, question, choices=None, answer_type='free_form', benchmark=None):
        """
        Create initial reasoning plan with operator tags.
        Returns plan string.
        """
        bm = benchmark or self.benchmark
        prompts = get_prompts(bm)
        DEMO_REASONER = prompts['demo_reasoner']

        title = sampling_package.get('table_name', 'table')
        column_stats = sampling_package.get('column_stats_summary', '')
        sample_rows = sampling_package.get('sample_rows_string', '')
        aqp_artifacts = sampling_package.get('aqp_artifacts')

        # Build database schema string from tables_info
        tables_info = sampling_package.get('tables_info', {})
        schema_lines = []
        for tname, tinfo in tables_info.items():
            cols = ', '.join(f"{c[0]}({c[1]})" for c in tinfo.get('columns', [])[:20])
            schema_lines.append(f"  - {tname} ({tinfo.get('row_count', '?')} rows): {cols}")
        database_schema = '\n'.join(schema_lines) if schema_lines else f'  - {title}'

        # Format choices
        choices_str = ''
        if choices:
            choices_str = '  '.join([f'{chr(65+i)}) {c}' for i, c in enumerate(choices)])

        # AQP availability
        aqp_str = 'No'
        if aqp_artifacts:
            target = aqp_artifacts.get('target_column', '?')
            conds = aqp_artifacts.get('condition_columns', [])
            aqp_str = f'Yes (target={target}, conditions={conds})'

        prompt = DEMO_REASONER + '\n\n' + QUERY_REASONER.format(
            title=title,
            database_schema=database_schema,
            column_stats=column_stats,
            sample_rows=sample_rows,
            question=question,
            choices=choices_str,
            answer_type=answer_type,
            aqp_available=aqp_str,
            error='None'
        )

        self.logger.log_message(line_limit=cut_log, level='debug',
            msg=f'[LLM Request] Caller: Reasoner.process\nQuery Prompt: {prompt[-500:]}')
        raw = self.gpt.query(prompt)
        self.logger.log_message(line_limit=False, level='debug',
            msg=f'[LLM Response]\nReasoner Raw Plan: {raw}')
        plan = self._parse_plan(raw)
        if not plan:
            plan = self._default_plan(sampling_package, question, choices)
        self.logger.log_message(msg=f'Reasoner Plan: {plan}')
        return plan

    def _default_plan(self, sampling_package, question, choices=None):
        """Generate a sensible default plan based on question analysis."""
        qa = sampling_package.get('question_analysis', {})
        qtype = qa.get('question_type', 'unknown')
        aqp = sampling_package.get('aqp_artifacts')

        if qtype in ('sum', 'count', 'average') and aqp:
            op_map = {'sum': 'AQP-SUM', 'count': 'AQP-COUNT', 'average': 'AQP-AVG'}
            op = op_map.get(qtype, 'NL2SQL')
            return (
                f'1. Compute {qtype} using approximate query processing. Operator: {op}\n'
                f'2. Match result against choices. Operator: CHOICE-MATCH\n'
                f'3. Output the answer. Operator: [FINISH]'
            )
        elif qtype in ('row_match', 'item_select'):
            return (
                f'1. Query the database to find matching rows. Operator: NL2SQL\n'
                f'2. Match result against choices. Operator: CHOICE-MATCH\n'
                f'3. Output the answer. Operator: [FINISH]'
            )
        elif qtype == 'correlation':
            return (
                f'1. Extract the two relevant columns from a sample. Operator: NL2SQL\n'
                f'2. Compute Pearson correlation. Operator: CORRELATION\n'
                f'3. Match against choices. Operator: CHOICE-MATCH\n'
                f'4. Output the answer. Operator: [FINISH]'
            )
        elif qtype == 'difference':
            return (
                f'1. Compute values for both groups. Operator: NL2SQL\n'
                f'2. Calculate the difference. Operator: NL2Code\n'
                f'3. Match against choices. Operator: CHOICE-MATCH\n'
                f'4. Output the answer. Operator: [FINISH]'
            )
        else:
            return (
                f'1. Query the database to answer the question. Operator: NL2SQL\n'
                f'2. Match result against choices. Operator: CHOICE-MATCH\n'
                f'3. Output the answer. Operator: [FINISH]'
            )

    def modify_plan(self, sampling_package, question, old_plan, feedback, choices=None, answer_type='free_form', benchmark=None):
        """Revise the plan based on execution feedback."""
        bm = benchmark or self.benchmark
        prompts = get_prompts(bm)
        DEMO_MODIFY_REASONER = prompts['demo_modify_reasoner']

        title = sampling_package.get('table_name', 'table')
        column_stats = sampling_package.get('column_stats_summary', '')
        choices_str = ''
        if choices:
            choices_str = '  '.join([f'{chr(65+i)}) {c}' for i, c in enumerate(choices)])

        prompt = DEMO_MODIFY_REASONER + '\n\n' + QUERY_MODIFY_REASONER.format(
            title=title,
            column_stats=column_stats,
            question=question,
            choices=choices_str,
            answer_type=answer_type,
            old_plan=old_plan,
            feedback=feedback,
            error='None'
        )

        self.logger.log_message(line_limit=cut_log, level='debug',
            msg=f'[LLM Request] Caller: Reasoner.modify_plan\nQuery Prompt: {prompt[-500:]}')
        raw = self.gpt.query(prompt)
        self.logger.log_message(line_limit=False, level='debug',
            msg=f'[LLM Response]\nReasoner Modified Plan Raw: {raw}')
        plan = self._parse_plan(raw)
        if not plan:
            plan = old_plan
        self.logger.log_message(msg=f'Reasoner Modified Plan: {plan}')
        return plan

    def should_finalize(self, execution_result):
        """
        Decide whether the execution result is good enough to finalize.
        Uses configurable CI threshold (default 0.15 = 15% relative width).
        Returns True if we should output the answer.
        """
        if not isinstance(execution_result, dict):
            return True

        status = execution_result.get('status', 'ok')
        if status == 'error':
            return False

        # For AQP results, check CI tightness using configurable threshold
        ci_lower = execution_result.get('ci_lower')
        ci_upper = execution_result.get('ci_upper')
        estimate = execution_result.get('point_estimate')

        if estimate is not None and ci_lower is not None and ci_upper is not None:
            try:
                ci_width = float(ci_upper) - float(ci_lower)
                est_abs = abs(float(estimate))
                if est_abs > 1e-9:
                    ratio = ci_width / est_abs
                    if ratio > self.ci_threshold:
                        self.logger.log_message(level='debug',
                            msg=f'CI too wide: ratio={ratio:.4f} > threshold={self.ci_threshold}')
                        return False
                    else:
                        self.logger.log_message(level='debug',
                            msg=f'CI acceptable: ratio={ratio:.4f} <= threshold={self.ci_threshold}')
            except (ValueError, TypeError):
                pass

        # If we have a matched choice with good fuzzy score, finalize
        matched = execution_result.get('matched_choice')
        if matched and isinstance(matched, dict):
            fuzzy = matched.get('fuzzy_score', 1.0)
            if fuzzy < 0.5:
                self.logger.log_message(level='debug',
                    msg=f'Low fuzzy score: {fuzzy:.4f}, not finalizing')
                return False

        return True

    def format_answer(self, execution_result, question, choices):
        """
        Format the execution result as a choice letter answer.
        Uses fuzzy matching with CI overlap for AQP results.
        Returns string like "Answer: A"
        """
        if not isinstance(execution_result, dict):
            return f'Answer: {str(execution_result)}'

        answer = execution_result.get('answer', '')
        matched = execution_result.get('matched_choice')

        if matched and isinstance(matched, dict):
            letter = matched.get('choice_letter', '')
            if letter:
                score = matched.get('fuzzy_score', 1.0)
                self.logger.log_message(level='debug',
                    msg=f'format_answer: matched choice={letter}, fuzzy_score={score:.4f}')
                return f'Answer: {letter}'

        # Try to extract letter from answer string
        if isinstance(answer, str):
            match = re.search(r'[Aa]nswer:\s*([A-D])', answer)
            if match:
                return f'Answer: {match.group(1).upper()}'

            # Try numeric matching with CI
            if choices:
                result = AQPOperators.match_to_choices(
                    answer.strip(), choices,
                    ci_lower=execution_result.get('ci_lower'),
                    ci_upper=execution_result.get('ci_upper')
                )
                if result:
                    self.logger.log_message(level='debug',
                        msg=f'format_answer: fuzzy matched to {result["choice_letter"]}, '
                            f'score={result.get("fuzzy_score", "N/A")}')
                    return f'Answer: {result["choice_letter"]}'

        return f'Answer: {answer}'
