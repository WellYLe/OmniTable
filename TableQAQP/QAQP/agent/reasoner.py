"""
QAQPReasoner: Creates and revises reasoning plans with operator tags.
Like AutoTQA's Planner but AQP-aware, with CI-based finalization.
"""
import sys
import os
import re

current_dir = os.path.dirname(os.path.abspath(__file__))
autoprep_path = os.path.join(current_dir, '../../../AutoPrep')
if autoprep_path not in sys.path:
    sys.path.insert(0, autoprep_path)

from .base_agent import Agent
from global_values import LLM_NAME, cut_log

from .aqp_ops import AQPOperators
from ..prompt.reasoner_prompt import (
    QUERY_REASONER,
    QUERY_MODIFY_REASONER,
    QUERY_FINAL_ANSWER_FORMATTER,
)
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
        tables_info = sampling_package.get('tables_info', {})
        schema_lines = []
        for tname, tinfo in tables_info.items():
            cols = ', '.join(f"{c[0]}({c[1]})" for c in tinfo.get('columns', [])[:20])
            schema_lines.append(f"  - {tname} ({tinfo.get('row_count', '?')} rows): {cols}")
        database_schema = '\n'.join(schema_lines) if schema_lines else f'  - {title}'
        choices_str = ''
        if choices:
            choices_str = '  '.join([f'{chr(65+i)}) {c}' for i, c in enumerate(choices)])

        prompt = DEMO_MODIFY_REASONER + '\n\n' + QUERY_MODIFY_REASONER.format(
            title=title,
            database_schema=database_schema,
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

        # Don't finalize only when there are explicit execution errors
        answer = execution_result.get('answer', '')
        react_records = execution_result.get('react_records', [])
        has_error = any(r.get('action_type') == 'ERROR' for r in react_records)
        if has_error and (answer is None or str(answer).strip() in ('', 'None', 'none')):
            self.logger.log_message(level='debug',
                msg=f'Errors with empty answer, not finalizing for retry')
            return False

        return True

    def _build_formatter_table_schema(self, sampling_package):
        """Build compact table-schema text for final answer formatting."""
        if not isinstance(sampling_package, dict):
            return ''

        lines = []
        tables_info = sampling_package.get('tables_info', {})
        if isinstance(tables_info, dict) and tables_info:
            lines.append('Database Schema:')
            for tname, tinfo in tables_info.items():
                row_count = tinfo.get('row_count', '?')
                columns = tinfo.get('columns', [])
                col_desc = []
                if isinstance(columns, dict):
                    for cname, ctype in list(columns.items())[:40]:
                        col_desc.append(f'{cname}({ctype})')
                elif isinstance(columns, list):
                    for col in columns[:40]:
                        if isinstance(col, (list, tuple)) and len(col) >= 2:
                            col_desc.append(f'{col[0]}({col[1]})')
                        else:
                            col_desc.append(str(col))
                lines.append(f'- {tname} ({row_count} rows): {", ".join(col_desc)}')
        else:
            lines.append(f"Table: {sampling_package.get('table_name', 'w')}")

        column_stats = sampling_package.get('column_stats_summary', '')
        if column_stats:
            lines.append(f'Column Stats:\n{column_stats}')

        sample_rows = sampling_package.get('sample_rows_string', '')
        if sample_rows:
            lines.append(f'Sample Rows:\n{sample_rows}')

        return '\n'.join(lines).strip()[:12000]

    def _build_formatter_thought_process(self, execution_result):
        """Build thought-process text from react records for final answer formatting."""
        if not isinstance(execution_result, dict):
            return str(execution_result)

        parts = []
        records = execution_result.get('react_records', [])
        if isinstance(records, list):
            for idx, rec in enumerate(records, start=1):
                if not isinstance(rec, dict):
                    continue
                seg = [f'Step {idx}:']
                operator = rec.get('operator') or rec.get('action_type')
                if operator:
                    seg.append(f'Operator: {operator}')
                plan = rec.get('engineer_plan')
                if plan:
                    seg.append(f'Plan: {plan}')
                action = rec.get('action')
                if action:
                    seg.append(f'Action: {str(action)[:1200]}')
                result = rec.get('result')
                if result:
                    seg.append(f'Result: {str(result)[:1500]}')
                output_table = rec.get('output_table')
                if output_table:
                    seg.append(f'Output: {str(output_table)[:1500]}')
                error = rec.get('error')
                if error:
                    seg.append(f'Error: {str(error)[:1000]}')
                parts.append('\n'.join(seg))

        answer = execution_result.get('answer')
        if answer not in (None, ''):
            parts.append(f'Executor Answer: {answer}')

        ci_chunks = []
        for key in ('point_estimate', 'ci_lower', 'ci_upper'):
            val = execution_result.get(key)
            if val is not None:
                ci_chunks.append(f'{key}={val}')
        if ci_chunks:
            parts.append('AQP Summary: ' + ', '.join(ci_chunks))

        if not parts:
            return str(execution_result)
        return '\n\n'.join(parts)[:18000]

    def _clean_formatted_answer(self, text):
        """Strip wrappers like markdown fences / 'Answer:' prefixes."""
        if text is None:
            return ''
        ans = str(text).strip()
        if not ans:
            return ''

        if '</think>' in ans:
            ans = ans.split('</think>')[-1].strip()

        if '```' in ans:
            chunks = ans.split('```')
            if len(chunks) >= 2:
                fenced = chunks[1].strip()
                if '\n' in fenced:
                    first_line, rest = fenced.split('\n', 1)
                    if re.fullmatch(r'[A-Za-z0-9_-]+', first_line.strip()):
                        ans = rest.strip()
                    else:
                        ans = fenced
                else:
                    ans = fenced

        ans = re.sub(r'^(final\s+answer|answer)\s*(?::|\uFF1A)\s*', '', ans, flags=re.IGNORECASE).strip()
        ans = ans.strip('`').strip()
        if '\n' in ans:
            ans = ans.splitlines()[0].strip()
        return ans

    def format_answer(self, execution_result, question, choices=None, sampling_package=None, answer_type='free_form'):
        """
        Format final answer via the TableZoomer-style answer formatter prompt.
        Returns a raw answer string (no mandatory "Answer:" prefix).
        """
        raw_answer = ''
        if isinstance(execution_result, dict):
            raw_answer = execution_result.get('answer', '')
        elif execution_result is not None:
            raw_answer = str(execution_result)

        prompt = QUERY_FINAL_ANSWER_FORMATTER.format(
            query=str(question),
            table_schema=self._build_formatter_table_schema(sampling_package) or 'N/A',
            thought_process=self._build_formatter_thought_process(execution_result) or str(raw_answer),
        )

        try:
            self.logger.log_message(
                line_limit=cut_log,
                level='debug',
                msg=f'[LLM Request] Caller: Reasoner.format_answer\nQuery Prompt: {prompt[-1200:]}',
            )
            llm_raw = self.gpt.query(prompt)
            self.logger.log_message(
                line_limit=False,
                level='debug',
                msg=f'[LLM Response]\nReasoner Formatted Answer Raw: {llm_raw}',
            )
            formatted = self._clean_formatted_answer(llm_raw)
            if formatted:
                # numeric index → choice letter (e.g. "0"→"A", "1"→"B")
                if choices and re.fullmatch(r'\d+', formatted):
                    idx = int(formatted)
                    if idx < len(choices):
                        return chr(65 + idx)
                return formatted
        except Exception as e:
            self.logger.log_message(level='warning', msg=f'format_answer prompt failed: {e}')

        # Fallback to previous local matching behavior when LLM formatting fails.
        answer = self._clean_formatted_answer(raw_answer)
        if choices and answer:
            match = re.search(r'[Aa]nswer:\s*([A-D])', answer)
            if match:
                return match.group(1).upper()
            result = AQPOperators.match_to_choices(
                answer,
                choices,
                ci_lower=execution_result.get('ci_lower') if isinstance(execution_result, dict) else None,
                ci_upper=execution_result.get('ci_upper') if isinstance(execution_result, dict) else None,
            )
            if result:
                return result['choice_letter']

        matched = execution_result.get('matched_choice') if isinstance(execution_result, dict) else None
        if matched and isinstance(matched, dict) and matched.get('choice_letter'):
            return matched['choice_letter']

        return answer
