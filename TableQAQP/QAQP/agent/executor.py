import sys
import os
import json
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
autoprep_path = os.path.join(current_dir, '../../../AutoPrep')
sys.path.append(autoprep_path)
aqpp_path = os.path.join(current_dir, '../../../aqppp/aqppp')
sys.path.append(aqpp_path)

from src.model.mula_tabpro.base.base import Agent
from src.data import TQAData
from global_values import LLM_NAME
from ..prompt.executor_prompt import EXECUTOR_PROMPT
try:
    from python_aqpp import Aqpp, Condition, Sampling
except Exception:
    Aqpp = None
    Condition = None
    Sampling = None

class QAQPExecutor(Agent):
    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/qaqp_log', logger_file='qaqp.log'):
        super().__init__(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file, agent_name='executor')

    def _serialize_table(self, data: TQAData) -> str:
        try:
            return data.serialize_without_label(mode=3)
        except Exception:
            return data.tbl.to_markdown(index=False) if hasattr(data.tbl, 'to_markdown') else data.tbl.to_string()

    def _execute_with_llm(self, data: TQAData, mode: str):
        table_str = self._serialize_table(data)
        if mode == 'text2sql':
            prompt = (
                "You are a text-to-sql analyst.\n"
                "Given a table and question, provide concise SQL-like reasoning and final answer.\n\n"
                f"Table:\n{table_str}\n\nQuestion:\n{data.question}\n\nAnswer:"
            )
        else:
            prompt = EXECUTOR_PROMPT.format(table_content=table_str, question=data.question)
        answer = self.gpt.query(prompt)
        return {
            'status': 'ok',
            'tool': mode,
            'answer': answer,
            'point_estimate': None,
            'ci': None,
            'confidence_interval': None,
            'raw_output': answer
        }

    def _build_demands(self, aqpp_request: dict, condition_columns):
        demands = []
        filter_map = {}
        for item in aqpp_request.get('filters', []):
            if isinstance(item, dict) and item.get('column') in condition_columns:
                filter_map[item['column']] = item
        for col in condition_columns:
            item = filter_map.get(col, {})
            lb = item.get('lb', float('-inf'))
            ub = item.get('ub', float('inf'))
            try:
                lb = float(lb)
            except Exception:
                lb = float('-inf')
            try:
                ub = float(ub)
            except Exception:
                ub = float('inf')
            demands.append(Condition(lb=lb, ub=ub))
        return demands

    def _run_count(self, matrix, demands, sample_rate, ci_index):
        ones_matrix = [[1.0] * len(matrix[0])]
        for ci in range(1, len(matrix)):
            ones_matrix.append(matrix[ci])
        count_est, count_ci = Sampling(sample_rate, ci_index).sampling_for_sum_query(ones_matrix, demands)
        return count_est, count_ci

    def _execute_aqpp(self, data: TQAData, sampling_package: dict, reasoning_plan: dict):
        if Aqpp is None or Condition is None or Sampling is None:
            return {
                'status': 'error',
                'tool': 'aqpp',
                'answer': 'aqpp package import failed',
                'point_estimate': None,
                'ci': None,
                'confidence_interval': None,
                'raw_output': None
            }
        artifacts = sampling_package.get('aqpp_artifacts') if isinstance(sampling_package, dict) else None
        if not isinstance(artifacts, dict):
            return {
                'status': 'error',
                'tool': 'aqpp',
                'answer': 'missing aqpp artifacts',
                'point_estimate': None,
                'ci': None,
                'confidence_interval': None,
                'raw_output': None
            }
        matrix = artifacts.get('matrix')
        small_matrix = artifacts.get('small_matrix')
        mtl_points = artifacts.get('mtl_points')
        mtl_res = artifacts.get('mtl_res')
        sample_rate = float(artifacts.get('sample_rate', 0.2))
        sample_row_num = int(artifacts.get('sample_row_num', len(matrix[0]) if matrix else 0))
        if not matrix or len(matrix) == 0 or len(matrix[0]) == 0:
            return {
                'status': 'error',
                'tool': 'aqpp',
                'answer': 'empty matrix for aqpp',
                'point_estimate': None,
                'ci': None,
                'confidence_interval': None,
                'raw_output': None
            }
        aqpp_request = reasoning_plan.get('aqpp_request', {})
        agg = str(aqpp_request.get('agg', 'sum')).lower()
        condition_columns = artifacts.get('condition_columns', [])
        demands = self._build_demands(aqpp_request, condition_columns)
        ci_index = 1.96
        aqpp_model = Aqpp(sample_row_num=sample_row_num, sample_rate=max(sample_rate, 1e-8), ci_index=ci_index)
        if agg == 'count':
            point, ci = self._run_count(matrix, demands, max(sample_rate, 1e-8), ci_index)
        elif agg == 'avg':
            sum_point, sum_ci = aqpp_model.aqpp_sum_query(0, matrix, small_matrix, mtl_points, mtl_res, demands)
            count_point, count_ci = self._run_count(matrix, demands, max(sample_rate, 1e-8), ci_index)
            if abs(count_point) < 1e-9:
                return {
                    'status': 'error',
                    'tool': 'aqpp',
                    'answer': 'count estimate is zero',
                    'point_estimate': None,
                    'ci': None,
                    'confidence_interval': None,
                    'raw_output': None
                }
            point = sum_point / count_point
            rel_sum = abs(sum_ci) / max(abs(sum_point), 1e-9)
            rel_count = abs(count_ci) / max(abs(count_point), 1e-9)
            ci = abs(point) * (rel_sum + rel_count)
        else:
            point, ci = aqpp_model.aqpp_sum_query(0, matrix, small_matrix, mtl_points, mtl_res, demands)
        interval = [point - ci, point + ci]
        answer = f"{agg}={point:.6g}, ci={ci:.6g}, interval=[{interval[0]:.6g}, {interval[1]:.6g}]"
        return {
            'status': 'ok',
            'tool': 'aqpp',
            'answer': answer,
            'point_estimate': float(point),
            'ci': float(ci),
            'confidence_interval': interval,
            'raw_output': {
                'agg': agg,
                'point': float(point),
                'ci': float(ci),
                'interval': interval
            }
        }

    def process(self, data: TQAData, reasoning_plan: dict = None, sampling_package: dict = None, original_data: TQAData = None):
        self.logger.log_message(msg=f"Executing for question: {data.question}")
        if reasoning_plan is None:
            answer = self.gpt.query(EXECUTOR_PROMPT.format(table_content=self._serialize_table(data), question=data.question))
            self.logger.log_message(msg=f"Executor Answer: {answer}")
            return answer
        tool_choice = reasoning_plan.get('tool_choice', 'text2code')
        if tool_choice == 'aqpp':
            result = self._execute_aqpp(data, sampling_package or {}, reasoning_plan)
        elif tool_choice == 'text2sql':
            result = self._execute_with_llm(data, 'text2sql')
        else:
            result = self._execute_with_llm(data, 'text2code')
        self.logger.log_message(msg=f"Executor Result: {json.dumps(result, ensure_ascii=False)}")
        return result
