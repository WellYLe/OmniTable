"""
OmniTable: Sampler → Judge → Reasoner → Executor pipeline for large-table QA.
"""
import os
import time
import json
import re
import copy

from .agent.base_agent import Logger, df_to_cotable_old, cal_tokens
from .global_values import LLM_NAME, DEFAULT_ROW_CUT, cut_log

from .agent.sampler import OmniTableSampler
from .agent.judge import OmniTableJudge
from .agent.reasoner import OmniTableReasoner
from .agent.executor import OmniTableExecutor
from .agent.fsm_stats import FSMStats
from .agent.query_runtime import QueryRuntime, QueryBudgetExceeded, values_agree


class OmniTable:
    """
    Main pipeline orchestrator.

    Flow:
    1. Sampler: analyze question, compute stats, sample rows, build AQP artifacts
    2. Judge: evaluate sampling quality (loop back to Sampler if rejected)
    3. Reasoner: create execution plan with operator tags
    4. Executor: ReAct loop executing the plan
    5. Reasoner: check CI, decide to finalize or refine
    """

    MAX_SAMPLE_RETRIES = 2
    MAX_REASONING_ROUNDS = 4

    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/omnitable_log', logger_file='omnitable.log',
                 ci_threshold=None, benchmark=None, use_fsm=True, use_fsm_stats=True,
                 calibration='continual', token_budget=10000, max_operator_steps=6,
                 confidence_threshold=0.80, exploration_coefficient=0.10,
                 ewma_beta=0.30, prior_strength=5.0, allow_approximate=False,
                 use_fast_path=False, verification_mode='semantic'):
        self.llm_name = llm_name
        self.benchmark = benchmark
        self.use_fsm = use_fsm
        if calibration not in ('continual', 'reset', 'frozen'):
            raise ValueError('Unknown calibration mode')
        self.calibration = calibration
        self.token_budget = int(token_budget)
        self.max_operator_steps = int(max_operator_steps)
        self.confidence_threshold = float(confidence_threshold)
        self.exploration_coefficient = float(exploration_coefficient)
        self.allow_approximate = bool(allow_approximate)
        self.use_fast_path = bool(use_fast_path)
        if verification_mode not in ('semantic', 'independent_sql'):
            raise ValueError('Unsupported verification mode')
        self.verification_mode = verification_mode
        self.use_fsm_stats = bool(use_fsm and use_fsm_stats)
        self.fsm_stats = FSMStats(beta=ewma_beta, prior_strength=prior_strength,
                                  read_only=calibration == 'frozen') if self.use_fsm_stats else None
        self.sampler = OmniTableSampler(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file)
        self.judge = OmniTableJudge(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file)
        self.reasoner = OmniTableReasoner(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file,
                                      ci_threshold=ci_threshold, benchmark=benchmark)
        self.executor = OmniTableExecutor(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file,
                                      benchmark=benchmark)
        self.logger = Logger(name='OmniTable', root=logger_root, log_file=logger_file)

    def process(self, db_path, question, choices=None, table_name=None, answer_type='free_form', skip_sampling=False, budget=None, aqp_max_rows=50000):
        """
        Main entry point.

        Args:
            db_path: Path to SQLite database
            question: Question string (may include choices appended)
            choices: List of choice strings [val_A, val_B, val_C, val_D]
            table_name: Specific table to use (optional)

        Returns:
            process_log dict (matching AutoTQA's structure)
        """
        self.logger.log_message(msg=f'=== OmniTable Processing: {question[:100]} ===')
        start_time = time.time()

        # Reset usage accumulators for each agent
        for agent in (self.sampler, self.judge, self.reasoner, self.executor):
            agent.gpt.reset_usage()

        self.process_log = {
            'question': question,
            'db_path': db_path,
            'choices': choices,
        }

        runtime = QueryRuntime(self.token_budget, self.max_operator_steps,
                               requires_exact=not self.allow_approximate)
        if self.calibration == 'reset' and self.fsm_stats:
            self.fsm_stats.reset()
        snapshot = self.fsm_stats.snapshot() if self.fsm_stats else None
        for agent in (self.sampler, self.judge, self.reasoner, self.executor):
            agent.gpt.query_runtime = runtime
        sampling_package = None
        cur_round = 0
        best_result = None

        try:
            if skip_sampling:
                # ========== Small table: skip Sampler & Judge ==========
                self.logger.log_message(msg=f'--- Skipping sampling (small table) ---')
                import sqlite3
                import pandas as pd
                conn = sqlite3.connect(db_path)
                # Discover actual table name if 'w' doesn't exist
                cur0 = conn.cursor()
                cur0.execute("SELECT name FROM sqlite_master WHERE type='table'")
                available_tables = [r[0] for r in cur0.fetchall()]
                if not available_tables:
                    raise ValueError(f'No tables found in {db_path}')
                tbl = table_name if table_name and table_name in available_tables else available_tables[0]
                full_df = pd.read_sql(f'SELECT * FROM "{tbl}"', conn)

                # Build column stats & sample rows so Reasoner can see table structure
                cur = conn.cursor()
                cur.execute(f'PRAGMA table_info("{tbl}")')
                columns_info = [(r[1], r[2]) for r in cur.fetchall()]
                col_stats = self.sampler._compute_column_stats(conn, tbl, columns_info)
                col_stats_str = self.sampler._build_column_stats_summary(col_stats)
                sample_rows_str = self.sampler._build_sample_rows_string(full_df, max_rows=10)

                sampling_package = {
                    'db_path': db_path,
                    'table_name': tbl,
                    'conn': conn,
                    'row_count': len(full_df),
                    'columns': list(full_df.columns),
                    'sample_rows': full_df,
                    'sample_rows_string': sample_rows_str,
                    'column_stats_summary': col_stats_str,
                    'aqp_artifacts': None,
                }
                self.process_log['table_name'] = tbl
                self.process_log['row_count'] = len(full_df)
                self.process_log['sample_count'] = len(full_df)
                self.process_log['skip_sampling'] = True
            else:
                # ========== Phase 1: Sampling ==========
                self.logger.log_message(msg=f'--- Phase 1: Sampling ---')
                if self.use_fast_path and not self.allow_approximate:
                    sampling_package = self.sampler.process_fast(
                        db_path=db_path, question=question, table_name=table_name,
                        budget=budget, aqp_max_rows=aqp_max_rows, answer_type=answer_type)
                else:
                    sampling_package = self.sampler.process(
                        db_path=db_path, question=question, table_name=table_name,
                        budget=budget, aqp_max_rows=aqp_max_rows, answer_type=answer_type,
                        deterministic_analysis=self.use_fast_path)

                self.process_log['table_name'] = sampling_package.get('table_name')
                self.process_log['row_count'] = sampling_package.get('row_count')
                self.process_log['sample_count'] = len(sampling_package.get('sample_rows', []))

                # === Log table & question context length (pre/post sampling) ===
                import pandas as pd
                _tbl_name = sampling_package.get('table_name', '?')
                _row_cnt = sampling_package.get('row_count', 0)
                _col_cnt = len(sampling_package.get('columns', []))
                _sample_cnt = len(sampling_package.get('sample_rows', []))

                _q_chars = len(question)
                _q_tokens = cal_tokens(question)

                try:
                    _conn = sampling_package.get('conn')
                    if _row_cnt <= 10000:
                        _full_df = pd.read_sql(f'SELECT * FROM "{_tbl_name}"', _conn)
                        _full_tbl_str = df_to_cotable_old(_full_df, cut_line=-1)
                        _full_tbl_chars = len(_full_tbl_str)
                        if _full_tbl_chars > 5_000_000:
                            _full_tbl_tokens = int(_full_tbl_chars / 4)
                        else:
                            _full_tbl_tokens = cal_tokens(_full_tbl_str)
                    else:
                        _est_df = pd.read_sql(
                            f'SELECT * FROM "{_tbl_name}" LIMIT 200', _conn)
                        _est_str = df_to_cotable_old(_est_df, cut_line=-1)
                        _avg_row_chars = len(_est_str) / max(len(_est_df), 1)
                        _full_tbl_chars = int(_avg_row_chars * _row_cnt)
                        _avg_row_tokens = cal_tokens(_est_str) / max(len(_est_df), 1)
                        _full_tbl_tokens = int(_avg_row_tokens * _row_cnt)
                except Exception:
                    _full_tbl_chars = -1
                    _full_tbl_tokens = -1

                _sample_str = sampling_package.get('sample_rows_string', '')
                _col_stats_str = sampling_package.get('column_stats_summary', '')
                _post_ctx = _sample_str + '\n' + _col_stats_str
                _post_ctx_chars = len(_post_ctx)
                _post_ctx_tokens = cal_tokens(_post_ctx)

                self.logger.log_message(
                    msg=f'[CaseContext] table={_tbl_name}, rows={_row_cnt}, cols={_col_cnt}, sampled_rows={_sample_cnt}\n'
                        f'  Question       : chars={_q_chars}, tokens={_q_tokens}\n'
                        f'  Pre-sampling   : chars={_full_tbl_chars}, tokens={_full_tbl_tokens}\n'
                        f'  Post-sampling  : chars={_post_ctx_chars}, tokens={_post_ctx_tokens}\n'
                        f'    (sample_rows_str: chars={len(_sample_str)} | col_stats_str: chars={len(_col_stats_str)})'
                )

                # ========== Phase 2: Judge ==========
                self.logger.log_message(msg=f'--- Phase 2: Judge ---')
                if (self.benchmark or '').lower() == 'tpch':
                    # Judge disabled for tpch: always proceed
                    self.logger.log_message(msg='Judge skipped (tpch benchmark)')
                    judge_result = {'approved': True, 'quality_score': 1.0, 'reason': 'Judge disabled for tpch'}
                else:
                    _total_rows = sampling_package.get('total_rows', 0)
                    _sr = sampling_package.get('sample_rows')
                    _sampled_rows = len(_sr) if _sr is not None else 0
                    if _total_rows == 0 or _sampled_rows == 0:
                        self.logger.log_message(msg='Judge skipped (0 rows — resample would be futile)')
                        judge_result = {'approved': True, 'quality_score': 1.0, 'reason': 'Skipped: 0 rows'}
                    else:
                        for retry in range(self.MAX_SAMPLE_RETRIES + 1):
                            judge_result = self.judge.process(sampling_package, question)
                            self.process_log[f'judge_round_{retry}'] = judge_result
                            self.logger.log_message(line_limit=cut_log, level='debug',
                                msg=f'Judge round {retry}: approved={judge_result.get("approved")}, '
                                    f'score={judge_result.get("quality_score")}, '
                                    f'reason={judge_result.get("reason")}')

                            if judge_result.get('approved', True):
                                break

                            if retry < self.MAX_SAMPLE_RETRIES:
                                self.logger.log_message(msg=f'Judge rejected, re-sampling (retry {retry + 1})...')
                                suggestion = judge_result.get('suggestion')
                                sampling_package = self.sampler.resample(sampling_package, suggestion, budget=400)
                                self.process_log[f'resample_{retry}'] = {
                                    'new_sample_count': len(sampling_package.get('sample_rows', []))
                                }
                            else:
                                self.logger.log_message(msg='Judge still rejected after max retries, proceeding anyway')

            # ========== Phase 3-4: Reasoner → Executor loop ==========
            best_answer = None
            best_result = None
            reasoning_plan = None

            for round_idx in range(self.MAX_REASONING_ROUNDS):
                if runtime.remaining_tokens <= 0 or runtime.steps >= runtime.step_limit:
                    runtime.termination_reason = 'BudgetExit'
                    break
                if best_result and any(str(r.get('operator', '')).startswith('AQP-') and r.get('failed')
                                       for r in best_result.get('observations', [])):
                    sampling_package['aqp_artifacts'] = None
                    runtime.events.append({'action': 'FallbackExact', 'reason': 'ApproximateExecutionFailed'})
                if best_result and best_result.get('error_bound') is not None and best_result['error_bound'] > 0.05:
                    artifacts = sampling_package.get('aqp_artifacts')
                    available = artifacts and artifacts.get('max_sample_rows', 0) > artifacts.get('sample_row_num', 0)
                    expansion_ms = max(1, artifacts.get('max_sample_rows', 0) / 1000) if artifacts else float('inf')
                    exact_ms = self.executor._get_estimated_exact_latency(sampling_package)
                    if available and expansion_ms < exact_ms:
                        sampling_package = self.sampler.resample(sampling_package, {
                            'relative_half_width': best_result['error_bound'], 'epsilon': 0.05})
                        runtime.events.append({'action': 'Expand', **sampling_package.get('last_expansion', {})})
                    else:
                        sampling_package['aqp_artifacts'] = None
                        runtime.events.append({'action': 'FallbackExact'})

                self.logger.log_message(msg=f'--- Round {round_idx + 1}: Reasoner → Executor ---')
                cur_round_record = {}

                # Phase 3: Reasoner
                if round_idx == 0 or reasoning_plan is None or best_result is None:
                    reasoning_plan = self.reasoner.process(sampling_package, question, choices, answer_type=answer_type)
                    cur_round += 1
                else:
                    feedback = self._build_feedback(best_result)
                    reasoning_plan = self.reasoner.modify_plan(
                        sampling_package, question, reasoning_plan, feedback, choices, answer_type=answer_type
                    )
                    cur_round += 1

                cur_round_record['reasoning_plan'] = reasoning_plan
                self.logger.log_message(line_limit=cut_log, level='debug',
                    msg=f'Reasoning Plan: {reasoning_plan}')

                # Phase 4: Executor
                execution_result = self.executor.process(
                    sampling_package=sampling_package,
                    question=question,
                    reasoning_plan=reasoning_plan,
                    choices=choices,
                    judge=self.judge,
                    answer_type=answer_type,
                    use_fsm=self.use_fsm,
                    fsm_stats=snapshot,
                    query_runtime=runtime,
                    token_budget=runtime.remaining_tokens,
                    confidence_threshold=self.confidence_threshold,
                    exploration_coefficient=self.exploration_coefficient,
                    verification_mode=self.verification_mode,
                )

                cur_round_record['verification_status'] = execution_result.get('verification_status', 'Unverified')
                cur_round_record['termination_reason'] = execution_result.get('termination_reason')
                cur_round_record['react_records'] = execution_result.get('react_records', [])
                cur_round_record['answer'] = execution_result.get('answer')
                cur_round_record['status'] = execution_result.get('status')
                cur_round_record['point_estimate'] = execution_result.get('point_estimate')
                cur_round_record['ci_lower'] = execution_result.get('ci_lower')
                cur_round_record['ci_upper'] = execution_result.get('ci_upper')
                cur_round_record['sql_traces'] = execution_result.get('sql_traces', [])
                cur_round_record['aqp_estimate'] = execution_result.get('aqp_estimate')
                cur_round_record['aqp_ci_lower'] = execution_result.get('aqp_ci_lower')
                cur_round_record['aqp_ci_upper'] = execution_result.get('aqp_ci_upper')

                self.process_log[f'round_{round_idx}'] = cur_round_record

                current_answer = execution_result.get('answer')
                if current_answer is not None and str(current_answer).strip() != '':
                    best_answer = current_answer
                    best_result = execution_result

                # Phase 5: Check finalization
                if execution_result.get('termination_reason') == 'BudgetExit':
                    runtime.termination_reason = 'BudgetExit'
                    break
                if self.reasoner.should_finalize(execution_result):
                    self.logger.log_message(msg=f'Finalized at round {round_idx + 1}')
                    break
                else:
                    self.logger.log_message(msg=f'CI too wide or error, refining plan...')

            # ========== Format Final Answer ==========
            if best_answer is None:
                best_answer = ''

            final_answer = self._format_final_answer(
                best_answer,
                best_result,
                question,
                choices,
                answer_type=answer_type,
                sampling_package=sampling_package,
            )

        except QueryBudgetExceeded:
            runtime.termination_reason = 'BudgetExit'
            final_answer = (best_result or {}).get('answer', '')
        except Exception as e:
            import traceback as _tb
            self.logger.log_message(level='error',
                msg=f'!!!!!!!!!!!!!!!!!!!!!!!!!!!!【Error in OmniTable】: {e}!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n{_tb.format_exc()}')
            final_answer = ''
            self.process_log['error'] = str(e)

        finally:
            # Close sampling connection safely
            if sampling_package and isinstance(sampling_package, dict):
                conn = sampling_package.get('conn')
                if conn:
                    try:
                        conn.close()
                    except Exception:
                        pass

        elapsed = time.time() - start_time
        self.logger.log_message(msg=f'Final Answer: {final_answer}, Time: {elapsed:.2f}s')

        # ========== Collect usage stats ==========
        sampler_usage = self.sampler.gpt.get_usage()
        judge_usage = self.judge.gpt.get_usage()
        reasoner_usage = self.reasoner.gpt.get_usage()
        executor_usage = self.executor.gpt.get_usage()

        # Operator timings from last execution_result
        op_timings = {}
        if best_result and isinstance(best_result, dict):
            op_timings = best_result.get('operator_timings', {})

        usage_summary = {
            'sampler': sampler_usage,
            'judge': judge_usage,
            'reasoner': reasoner_usage,
            'executor': executor_usage,
            'operator_timings': op_timings,
            'total_prompt_tokens': sum(u.get('prompt_tokens', 0) for u in [sampler_usage, judge_usage, reasoner_usage, executor_usage]),
            'total_completion_tokens': sum(u.get('completion_tokens', 0) for u in [sampler_usage, judge_usage, reasoner_usage, executor_usage]),
            'total_tokens': sum(u.get('total_tokens', 0) for u in [sampler_usage, judge_usage, reasoner_usage, executor_usage]),
            'total_llm_calls': sum(u.get('llm_calls', 0) for u in [sampler_usage, judge_usage, reasoner_usage, executor_usage]),
            'total_llm_ms': sum(u.get('llm_total_ms', 0) for u in [sampler_usage, judge_usage, reasoner_usage, executor_usage]),
            'total_elapsed_s': round(elapsed, 2),
        }

        verification_status = (best_result or {}).get('verification_status', 'Unverified')
        if runtime.termination_reason or self.process_log.get('error'):
            verification_status = 'Unverified'
        if verification_status == 'Verified' and not choices and not values_agree(final_answer, best_result.get('answer')):
            verification_status = 'Unverified'
            runtime.termination_reason = 'AnswerChangedDuringFormatting'
        self.process_log['verification_status'] = verification_status
        self.process_log['termination_reason'] = runtime.termination_reason or (best_result or {}).get('termination_reason', 'NoCandidate')
        self.process_log['orchestration'] = {
            'calibration': self.calibration, 'token_budget': runtime.token_limit,
            'operator_step_limit': runtime.step_limit, 'operator_steps': runtime.steps,
            'accounted_tokens': runtime.tokens, 'allow_approximate': self.allow_approximate,
            'confidence_threshold': self.confidence_threshold,
            'exploration_coefficient': self.exploration_coefficient,
            'ewma_beta': self.fsm_stats.beta if self.fsm_stats else None,
            'prior_strength': self.fsm_stats.prior_strength if self.fsm_stats else None,
            'observations': runtime.records, 'recovery_events': runtime.events,
        }
        self.process_log['final_answer'] = final_answer
        self.process_log['elapsed_seconds'] = round(elapsed, 2)
        self.process_log['total_rounds'] = cur_round
        self.process_log['usage'] = usage_summary

        if self.fsm_stats:
            self.fsm_stats.update(runtime.records, verified=verification_status == 'Verified')
            self.fsm_stats.save()
        for agent in (self.sampler, self.judge, self.reasoner, self.executor):
            agent.gpt.query_runtime = None
        return self.process_log

    def _build_feedback(self, execution_result):
        """Build feedback string from execution result for plan modification."""
        if not isinstance(execution_result, dict):
            return 'Previous execution failed.'

        parts = []
        for record in execution_result.get('react_records', []):
            if record.get('action_type') == 'VERIFY':
                parts.append('Verification feedback: ' + str(record.get('result', '')))
        est = execution_result.get('point_estimate')
        ci_lo = execution_result.get('ci_lower')
        ci_hi = execution_result.get('ci_upper')

        if est is not None and ci_lo is not None and ci_hi is not None:
            ci_width = ci_hi - ci_lo
            parts.append(f'AQP estimate={est:.4f}, CI=[{ci_lo:.4f}, {ci_hi:.4f}], width={ci_width:.4f}')
            if abs(est) > 1e-9 and ci_width / abs(est) > self.reasoner.ci_threshold:
                parts.append(f'CI is too wide relative to estimate (ratio={ci_width/abs(est):.4f} > {self.reasoner.ci_threshold}).')

        status = execution_result.get('status', 'ok')
        if status == 'error':
            parts.append('Execution encountered errors.')

        answer = execution_result.get('answer', '')
        if answer is None or str(answer).strip() in ('', 'None', 'none'):
            parts.append(f'Previous answer was "{answer}" which is likely wrong. Try a different SQL approach: use LOWER() and LIKE for string matching, check column names carefully, and ensure the WHERE condition is correct.')

        records = execution_result.get('react_records', [])
        errors = [r for r in records if r.get('action_type') == 'ERROR']
        for r in errors[:2]:
            parts.append(f'Error: {r.get("error", "unknown")}')
        for r in records:
            action_type = r.get('action_type', '')
            if isinstance(action_type, str) and action_type.endswith('-FAILED'):
                parts.append(f'{action_type}: {r.get("result", "unknown error")}')

        return ' '.join(parts) if parts else 'Previous round completed but answer may be inaccurate. Try a different approach.'

    def _format_final_answer(self, answer, execution_result, question, choices, answer_type='free_form', sampling_package=None):
        """Return a choice letter (MCQ) or raw string (free-form)."""
        if isinstance(execution_result, dict):
            try:
                formatted = self.reasoner.format_answer(
                    execution_result=execution_result,
                    question=question,
                    choices=choices,
                    sampling_package=sampling_package,
                    answer_type=answer_type,
                )
                if formatted:
                    answer = formatted
                elif not answer:
                    # format_answer returned empty and we have no answer yet:
                    # fall back to executor's raw answer directly
                    answer = execution_result.get('answer', '') or ''
            except Exception as e:
                self.logger.log_message(level='warning', msg=f'Reasoner.format_answer failed, fallback to legacy formatter: {e}')
                if not answer:
                    answer = execution_result.get('answer', '') or ''
        # ── Free-form path (no choices) ──────────────────────────────────────
        if not choices:
            if not answer:
                return ''
            ans = str(answer).strip()

            # Try to extract from "Answer: XXX" anywhere in the string
            answer_match = re.search(r'[Aa]nswer\s*[:：]\s*(.+?)(?:\s*```|\s*$)', ans, re.DOTALL)
            if answer_match:
                ans = answer_match.group(1).strip()

            # Preserve list literals
            list_match = re.search(r'\[.*\]', ans, re.DOTALL)
            if answer_type == 'list' and list_match:
                return list_match.group(0)
            if ans.startswith('['):
                return ans

            # Preserve dict literals
            dict_match = re.search(r'\{.*\}', ans, re.DOTALL)
            if dict_match and (answer_type == 'free_form' or '{' in str(question)):
                return dict_match.group(0)

            # Strip common LLM wrappers
            for prefix in ('The answer is ', 'Answer: ', 'Answer:', 'ANSWER:',
                           'Final answer: ', 'Final Answer:'):
                if ans.lower().startswith(prefix.lower()):
                    ans = ans[len(prefix):].strip()
                    break

            # Type-specific normalization as last resort
            if answer_type == 'bool':
                low = ans.lower().strip().rstrip('.')
                if low in ('true', 'yes', '1') or 'true' in low:
                    return 'True'
                if low in ('false', 'no', '0') or 'false' in low:
                    return 'False'
                if 'unsupported' in low:
                    return 'Unsupported'
                if 'supported' in low:
                    return 'Supported'
            elif answer_type == 'number':
                num_match = re.search(r'[-+]?\d[\d,]*\.?\d*', ans.replace(' ', ''))
                if num_match:
                    return num_match.group(0).replace(',', '')

            return ans

        # ── MCQ path (choices provided) ─────────────────────────────────────
        if not answer:
            return 'A'

        answer_str = str(answer).strip()
        if len(answer_str) == 1 and answer_str.upper() in 'ABCD':
            return answer_str.upper()

        match = re.search(r'[Aa]nswer[:\s]*([A-D])', answer_str)
        if match:
            return match.group(1).upper()

        match = re.search(r'\b([A-D])\b', answer_str)
        if match:
            return match.group(1).upper()

        from .agent.aqp_ops import AQPOperators
        ci_lo = execution_result.get('ci_lower') if execution_result else None
        ci_hi = execution_result.get('ci_upper') if execution_result else None
        result = AQPOperators.match_to_choices(answer_str, choices, ci_lo, ci_hi)
        if result:
            return result['choice_letter']

        return 'A'
