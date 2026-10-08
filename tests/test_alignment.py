import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from OmniTable import OmniTable
from OmniTable.agent.base_agent import GPTPOOL
from OmniTable.agent.fsm_router import FSMRouter, FSMState
from OmniTable.agent.fsm_stats import FSMStats
from OmniTable.agent.aqp_ops import AQPOperators
from OmniTable.agent.query_runtime import QueryRuntime, QueryBudgetExceeded


class CalibrationTests(unittest.TestCase):
    def record(self, gain):
        return dict(context_key='context', operator='NL2SQL', local_progress=gain,
                    feedback_confidence=1, token_cost=100, latency_ms=20, failed=False)

    def test_ewma_and_snapshot(self):
        stats = FSMStats(prior_strength=0)
        stats.update([self.record(.2)], eta=1)
        snapshot = stats.snapshot()
        stats.update([self.record(.6)], eta=1)
        self.assertAlmostEqual(stats.stats['context']['NL2SQL']['gain'], .32)
        self.assertAlmostEqual(snapshot.stats['context']['NL2SQL']['gain'], .2)

    def test_discounted_credit_and_prior_shrinkage(self):
        stats = FSMStats()
        a, b = self.record(.2), self.record(.2)
        b['operator'] = 'VERIFY'
        stats.update([a, b], verified=True)
        self.assertLess(stats.stats['context']['NL2SQL']['gain'], stats.stats['context']['VERIFY']['gain'])
        estimate = stats.estimates('context', 'VERIFY', dict(gain=.5))
        self.assertAlmostEqual(estimate['gain'], (.52 + 5 * .5) / 6)

    def test_reset_and_frozen(self):
        stats = FSMStats(read_only=True)
        stats.update([self.record(.9)])
        self.assertEqual(stats.stats, {})
        stats = FSMStats()
        stats.update([self.record(.9)])
        stats.reset()
        self.assertEqual(stats.query_count, 0)
        self.assertEqual(stats.stats, {})

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'stats.json')
            stats = FSMStats(path)
            stats.update([self.record(.2)])
            stats.save()
            loaded = FSMStats(path)
            self.assertEqual(loaded.stats, stats.stats)


class RouterTests(unittest.TestCase):
    def test_candidate_does_not_terminate_without_verification(self):
        router = FSMRouter(10000)
        router.transition({'is_error': False}, 0, 100, 'NL2SQL', {'candidate_id': '10'})
        self.assertEqual(router.state, FSMState.VERIFICATION)
        router.transition({'is_error': False}, 0, 100, 'VERIFY', dict(candidate_id='10',
                          agreement=1, delta_u=.8, evidence_source='semantic-1', subgoals_complete=True))
        self.assertEqual(router.state, FSMState.TERMINAL)

    def test_repeated_evidence_adds_no_credit(self):
        router = FSMRouter(10000)
        router.candidate_id = '10'
        router.state = FSMState.VERIFICATION
        feedback = dict(candidate_id='10', agreement=1, delta_u=.4, evidence_source='same', subgoals_complete=True)
        router.transition({'is_error': False}, 0, 10, 'VERIFY', feedback)
        router.state = FSMState.VERIFICATION
        router.transition({'is_error': False}, 0, 10, 'VERIFY', feedback)
        self.assertAlmostEqual(router.evidence_score, .4)
        self.assertNotEqual(router.state, FSMState.TERMINAL)

    def test_conflict_prevents_acceptance_and_budget_exit_is_unverified(self):
        router = FSMRouter(100)
        router.state = FSMState.VERIFICATION
        router.candidate_id = '10'
        router.transition({'is_error': False}, 0, 100, 'VERIFY',
                          dict(candidate_id='10', agreement=-1, delta_u=.8, subgoals_complete=True))
        self.assertEqual(router.state, FSMState.BUDGET_EXIT)
        self.assertNotEqual(router.termination_reason, 'VerifiedTerminal')

    def test_aggregate_signature_filters_incompatible_operators(self):
        router = FSMRouter(10000, has_aqp=True, requires_exact=False)
        router.state = FSMState.HYPOTHESIS
        selected = router.select_operator('What is the average?', {
            'aggregate_type': 'avg', 'working_df': pd.DataFrame({'y': [1., 2.]})})
        self.assertEqual(selected, 'AQP-AVG')
        self.assertNotIn('AQP-SUM', router.routing_scores)

    def test_wide_interval_cannot_be_accepted_by_semantic_score(self):
        router = FSMRouter(10000, requires_exact=False)
        router.state = FSMState.VERIFICATION
        router.candidate_id = '10'
        router.transition({'is_error': False}, .2, 100, 'VERIFY',
                          dict(candidate_id='10', agreement=1, delta_u=1, evidence_source='check',
                               approximate=True, statistical_bound=True, subgoals_complete=True))
        self.assertEqual(router.state, FSMState.REFINEMENT)

    def test_exactness_gate_and_scoring(self):
        router = FSMRouter(10000, has_aqp=True)
        router.state = FSMState.HYPOTHESIS
        router.select_operator('What is the sum?', {'working_df': pd.DataFrame({'x': [1, 2]})})
        self.assertFalse(any(op.startswith('AQP-') for op in router.routing_scores))
        self.assertTrue(router.routing_scores)


class SamplingTests(unittest.TestCase):
    def test_census_is_exact(self):
        artifacts = AQPOperators.build_artifacts(pd.DataFrame({'y': [1., 2., 3.], 'x': [0., 1., 1.]}),
                                                 'data', 'y', ['x'], sample_rate=1)
        filters = [{'column': 'x', 'lb': 1, 'ub': 1}]
        self.assertEqual(AQPOperators.estimate_sum(artifacts, filters), (5., 5., 5.))
        self.assertEqual(AQPOperators.estimate_count(artifacts, filters), (2., 2., 2.))
        self.assertEqual(AQPOperators.estimate_avg(artifacts, filters), (2.5, 2.5, 2.5))

    def test_predicate_variance_includes_nonmatching_rows(self):
        a = dict(matrix=[[10., 10., 10., 10.], [1., 1., 0., 0.]],
                 total_rows=100, condition_columns=['x'], sampling_design='uniform_without_replacement')
        point, lo, hi = AQPOperators.estimate_sum(a, [{'column': 'x', 'lb': 1}])
        self.assertEqual(point, 500)
        self.assertLess(lo, point)
        self.assertGreater(hi, point)

    def test_nested_expansion_and_cap(self):
        a = AQPOperators.build_artifacts(pd.DataFrame({'y': np.arange(100.)}), 'data', 'y', sample_rate=.1, max_sample_rows=50)
        first = list(a['matrix'][0])
        self.assertTrue(AQPOperators.expand_artifacts(a, .1, .05))
        self.assertEqual(a['sample_row_num'], 40)
        self.assertEqual(a['matrix'][0][:10], first)
        self.assertTrue(AQPOperators.expand_artifacts(a, .2, .05))
        self.assertEqual(a['sample_row_num'], 50)
        self.assertFalse(AQPOperators.expand_artifacts(a, .2, .05))

    def test_filter_on_target_and_strict_numeric_bound(self):
        a = AQPOperators.build_artifacts(pd.DataFrame({'y': [1., 2.5, 3.]}), 'data', 'y', ['y'], sample_rate=1)
        from OmniTable.agent.executor import OmniTableExecutor
        executor = OmniTableExecutor.__new__(OmniTableExecutor)
        filters = executor._extract_filter_from_plan('y < 3 AND y >= 2', a)
        self.assertEqual(AQPOperators.estimate_sum(a, filters), (2.5, 2.5, 2.5))

    def test_unsupported_filters_are_not_silently_dropped(self):
        a = AQPOperators.build_artifacts(pd.DataFrame({'y': [1., 2., 3.]}), 'data', 'y', sample_rate=1)
        self.assertIsNone(AQPOperators.estimate_sum(a, [{'column': 'missing', 'lb': 1}]))


class IntegrationTests(unittest.TestCase):
    def run_query(self, verdict=True, token_budget=10000, mode='continual', call_cost=200, approximate=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        db = root / 'fixture.db'
        with sqlite3.connect(db) as conn:
            conn.execute('CREATE TABLE data(value INTEGER)')
            conn.executemany('INSERT INTO data VALUES (?)', [(2,), (3,), (5,)])
        conn.close()
        model = OmniTable(logger_root=str(root / 'logs'), benchmark='databench',
                          token_budget=token_budget, calibration=mode, allow_approximate=approximate)
        if approximate:
            original_process = model.executor.process
            def with_artifact(sampling_package, **kwargs):
                sampling_package['aqp_artifacts'] = AQPOperators.build_artifacts(
                    pd.DataFrame({'value': [2., 3., 5.]}), 'data', 'value', sample_rate=1)
                sampling_package['question_analysis'] = {'question_type': 'sum'}
                return original_process(sampling_package=sampling_package, **kwargs)
            model.executor.process = with_artifact
        model.reasoner.process = lambda *a, **k: 'Compute SUM(value). Operator: NL2SQL'
        model.reasoner.modify_plan = lambda *a, **k: 'Compute SUM(value). Operator: NL2SQL'
        model.reasoner.format_answer = lambda **k: str(k['execution_result']['answer'])
        import logging
        def close_logs():
            for logger in list(logging.Logger.manager.loggerDict.values()):
                if isinstance(logger, logging.Logger):
                    for handler in list(logger.handlers):
                        handler.close()
                        logger.removeHandler(handler)
        self.addCleanup(close_logs)
        calls = []
        def fake_query(pool, ask, *a, **k):
            runtime = pool.query_runtime
            runtime.allowance(100, call_cost - 100)
            runtime.charge(call_cost)
            pool._usage['total_tokens'] += call_cost
            pool._usage['prompt_tokens'] += 100
            pool._usage['completion_tokens'] += call_cost - 100
            pool._usage['llm_calls'] += 1
            calls.append(ask)
            if 'Independently check' in ask:
                return json.dumps(dict(passed=verdict, subgoals_complete=verdict,
                                       checks=['population', 'aggregation'], reason='fixture'))
            if 'Only Output the SQL' in ask or ask.rstrip().endswith('SQL:'):
                return 'SELECT SUM(value) AS answer FROM data'
            if ask.rstrip().endswith('Python:'):
                return 'print(df["value"].sum())'
            return 'Engineering Plan: Compute the sum. Suggested to invoke: Executor(NL2SQL)'
        with patch.object(GPTPOOL, 'query', fake_query):
            result = model.process(str(db), 'What is the total value?', table_name='data', skip_sampling=True)
        return model, result, calls

    def test_query_update_happens_once_after_verification(self):
        model, result, calls = self.run_query()
        self.assertEqual(result['final_answer'], '10')
        self.assertEqual(result['verification_status'], 'Verified')
        self.assertEqual(model.fsm_stats.query_count, 1)
        self.assertTrue(any('Independently check' in x for x in calls))
        self.assertEqual(result['orchestration']['operator_steps'], 3)
        self.assertEqual(len(result['orchestration']['observations']), 3)

    def test_failed_verification_and_retries_share_step_limit(self):
        model, result, calls = self.run_query(verdict=False)
        self.assertEqual(result['verification_status'], 'Unverified')
        self.assertLessEqual(result['orchestration']['operator_steps'], 6)
        self.assertEqual(model.fsm_stats.query_count, 1)

    def test_token_exit_keeps_candidate_unverified(self):
        model, result, calls = self.run_query(token_budget=2500, call_cost=1200)
        self.assertEqual(result['verification_status'], 'Unverified')
        self.assertLessEqual(result['orchestration']['accounted_tokens'], 2500)
        self.assertEqual(result['final_answer'], '10')

    def test_approximate_operator_uses_design_artifact_and_verification(self):
        model, result, calls = self.run_query(approximate=True)
        records = result['orchestration']['observations']
        self.assertTrue(any(r['operator'].startswith('AQP-') for r in records))
        self.assertEqual(result['verification_status'], 'Verified')
        self.assertAlmostEqual(float(result['final_answer']), 10)

    def test_frozen_mode_does_not_learn(self):
        model, result, calls = self.run_query(mode='frozen')
        self.assertEqual(model.fsm_stats.stats, {})
        self.assertEqual(model.fsm_stats.query_count, 0)


if __name__ == '__main__':
    unittest.main()
