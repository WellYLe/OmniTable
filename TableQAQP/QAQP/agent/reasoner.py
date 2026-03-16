import sys
import os
import json
from copy import deepcopy
from typing import Any, Dict, List

current_dir = os.path.dirname(os.path.abspath(__file__))
autoprep_path = os.path.join(current_dir, '../../../AutoPrep')
sys.path.append(autoprep_path)

from src.model.mula_tabpro.base.base import Agent
from src.data import TQAData
from global_values import LLM_NAME
from ..prompt.reasoner_prompt import REASONER_PROMPT


class QAQPReasoner(Agent):
    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/qaqp_log', logger_file='qaqp.log'):
        super().__init__(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file, agent_name='reasoner')

    def _strip_json(self, text: str) -> str:
        if not isinstance(text, str):
            return ''
        raw = text.strip()
        if "```json" in raw:
            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in raw:
            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
        return raw

    def _first_numeric_column(self, data: TQAData) -> str:
        numeric_cols = list(data.tbl.select_dtypes(include=['number']).columns)
        if numeric_cols:
            return numeric_cols[0]
        if len(data.tbl.columns) > 0:
            return data.tbl.columns[0]
        return ''

    def _default_plan(self, data: TQAData, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        target_column = self._first_numeric_column(data)
        candidate_conditions = [c for c in data.tbl.columns if c != target_column][:2]
        question = str(data.question).lower()
        aqp_words = ['sum', 'total', '平均', 'avg', 'count', '总和', '合计']
        want_aqp = any(k in question for k in aqp_words) and target_column != ''
        if want_aqp:
            tool_choice = 'aqpp'
            sampling_method = 'hybrid'
        else:
            tool_choice = 'text2code'
            sampling_method = 'uniform'
        budget_ratio = 0.2 + 0.1 * min(len(history), 4)
        budget_ratio = min(0.7, max(0.05, budget_ratio))
        return {
            'objective': 'answer the question with robust confidence',
            'sampling_objective': 'keep rows and columns relevant to aggregation and filters',
            'sampling_budget_ratio': budget_ratio,
            'sampling_method': sampling_method,
            'tool_choice': tool_choice,
            'aqpp_request': {
                'agg': 'sum',
                'target_column': target_column,
                'condition_columns': candidate_conditions,
                'filters': []
            },
            'confidence_threshold': 0.15,
            'should_wait': False
        }

    def _normalize_plan(self, plan: Dict[str, Any], data: TQAData, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = deepcopy(self._default_plan(data, history))
        if not isinstance(plan, dict):
            return out
        for k in ['objective', 'sampling_objective', 'sampling_method', 'tool_choice']:
            if isinstance(plan.get(k), str) and plan.get(k).strip():
                out[k] = plan.get(k).strip()
        if isinstance(plan.get('should_wait'), bool):
            out['should_wait'] = plan['should_wait']
        try:
            out['sampling_budget_ratio'] = float(plan.get('sampling_budget_ratio', out['sampling_budget_ratio']))
        except Exception:
            pass
        out['sampling_budget_ratio'] = max(0.01, min(0.95, out['sampling_budget_ratio']))
        try:
            out['confidence_threshold'] = float(plan.get('confidence_threshold', out['confidence_threshold']))
        except Exception:
            pass
        out['confidence_threshold'] = max(0.0, min(1.0, out['confidence_threshold']))
        aqpp_request = plan.get('aqpp_request', {})
        if isinstance(aqpp_request, dict):
            out_aqpp = out['aqpp_request']
            agg = str(aqpp_request.get('agg', out_aqpp['agg'])).lower()
            if agg in ['sum', 'avg', 'count']:
                out_aqpp['agg'] = agg
            target = aqpp_request.get('target_column', out_aqpp['target_column'])
            if target in data.tbl.columns:
                out_aqpp['target_column'] = target
            conditions = aqpp_request.get('condition_columns', out_aqpp['condition_columns'])
            if isinstance(conditions, list):
                out_aqpp['condition_columns'] = [c for c in conditions if c in data.tbl.columns and c != out_aqpp['target_column']][:3]
            filters = aqpp_request.get('filters', [])
            parsed_filters = []
            if isinstance(filters, list):
                for f in filters:
                    if not isinstance(f, dict):
                        continue
                    col = f.get('column')
                    if col not in out_aqpp['condition_columns']:
                        continue
                    try:
                        lb = float(f.get('lb', float('-inf')))
                    except Exception:
                        lb = float('-inf')
                    try:
                        ub = float(f.get('ub', float('inf')))
                    except Exception:
                        ub = float('inf')
                    parsed_filters.append({'column': col, 'lb': lb, 'ub': ub})
            out_aqpp['filters'] = parsed_filters
        if out['tool_choice'] not in ['aqpp', 'text2sql', 'text2code']:
            normalized_tool = str(out['tool_choice']).lower().replace('-', '').replace('_', '')
            if normalized_tool in ['aqpp']:
                out['tool_choice'] = 'aqpp'
            elif normalized_tool in ['text2sql', 'texttosql']:
                out['tool_choice'] = 'text2sql'
            elif normalized_tool in ['text2code', 'texttocode']:
                out['tool_choice'] = 'text2code'
            else:
                out['tool_choice'] = 'text2code'
        if out['sampling_method'] not in ['uniform', 'stratified', 'aqpp_precompute', 'hybrid']:
            out['sampling_method'] = 'uniform'
        return out

    def process(self, data: TQAData, history: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        history = history or []
        schema_info = []
        for col in data.tbl.columns:
            dtype = str(data.tbl[col].dtype)
            sample_val = str(data.tbl[col].iloc[0]) if not data.tbl.empty else 'N/A'
            schema_info.append(f'{col} ({dtype}): e.g., {sample_val}')
        schema_str = '\n'.join(schema_info)
        history_text = json.dumps(history[-3:], ensure_ascii=False)
        prompt = REASONER_PROMPT.format(question=data.question, table_schema=schema_str, history=history_text)
        raw = self.gpt.query(prompt)
        self.logger.log_message(msg=f'Reasoner Raw Plan: {raw}')
        default_plan = self._default_plan(data, history)
        try:
            plan = json.loads(self._strip_json(raw))
        except Exception:
            plan = default_plan
        final_plan = self._normalize_plan(plan, data, history)
        self.logger.log_message(msg=f'Reasoner Final Plan: {json.dumps(final_plan, ensure_ascii=False)}')
        return final_plan

    def should_finalize(self, execution_result: Dict[str, Any], reasoning_plan: Dict[str, Any]) -> bool:
        if not isinstance(execution_result, dict):
            return True
        if execution_result.get('status') == 'error':
            return False
        if execution_result.get('tool') != 'aqpp':
            return True
        point = execution_result.get('point_estimate')
        ci = execution_result.get('ci')
        if point is None or ci is None:
            return False
        try:
            point_v = abs(float(point))
            ci_v = abs(float(ci))
        except Exception:
            return False
        ratio = ci_v / max(point_v, 1e-9)
        threshold = float(reasoning_plan.get('confidence_threshold', 0.15))
        return ratio <= threshold

    def refine_plan_on_feedback(
        self,
        reasoning_plan: Dict[str, Any],
        judge_result: Dict[str, Any] = None,
        execution_result: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        plan = deepcopy(reasoning_plan)
        if isinstance(judge_result, dict) and judge_result.get('need_adjustment'):
            plan['sampling_budget_ratio'] = min(0.95, max(0.01, float(plan.get('sampling_budget_ratio', 0.2)) + 0.15))
            suggestion = judge_result.get('suggestion', {})
            if isinstance(suggestion, dict):
                method = suggestion.get('sampling_method')
                if method in ['uniform', 'stratified', 'aqpp_precompute', 'hybrid']:
                    plan['sampling_method'] = method
                ratio = suggestion.get('sampling_budget_ratio')
                try:
                    if ratio is not None:
                        plan['sampling_budget_ratio'] = min(0.95, max(0.01, float(ratio)))
                except Exception:
                    pass
        if isinstance(execution_result, dict) and execution_result.get('tool') == 'aqpp':
            point = execution_result.get('point_estimate')
            ci = execution_result.get('ci')
            try:
                ratio = abs(float(ci)) / max(abs(float(point)), 1e-9)
            except Exception:
                ratio = 1.0
            threshold = float(plan.get('confidence_threshold', 0.15))
            if ratio > threshold:
                plan['sampling_budget_ratio'] = min(0.95, max(0.01, float(plan.get('sampling_budget_ratio', 0.2)) + 0.1))
                plan['sampling_method'] = 'hybrid'
        return plan
