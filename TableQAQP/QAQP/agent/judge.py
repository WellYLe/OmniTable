import sys
import os
import json
from copy import deepcopy
from typing import Any, Dict

current_dir = os.path.dirname(os.path.abspath(__file__))
autoprep_path = os.path.join(current_dir, '../../../AutoPrep')
sys.path.append(autoprep_path)

from src.model.mula_tabpro.base.base import Agent
from src.data import TQAData
from global_values import LLM_NAME
from ..prompt.judge_prompt import JUDGE_PROMPT


class QAQPJudge(Agent):
    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/qaqp_log', logger_file='qaqp.log'):
        super().__init__(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file, agent_name='judge')

    def _strip_json(self, text: str) -> str:
        if not isinstance(text, str):
            return ''
        raw = text.strip()
        if "```json" in raw:
            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in raw:
            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
        return raw

    def _rule_based_judge(
        self,
        original_data: TQAData,
        sampled_data: TQAData,
        reasoning_plan: Dict[str, Any],
        sampling_meta: Dict[str, Any]
    ) -> Dict[str, Any]:
        ori_rows = len(original_data.tbl)
        smp_rows = len(sampled_data.tbl)
        row_ratio = smp_rows / max(ori_rows, 1)
        target_col = reasoning_plan.get('aqpp_request', {}).get('target_column')
        condition_cols = reasoning_plan.get('aqpp_request', {}).get('condition_columns', [])
        required_cols = [c for c in [target_col] + condition_cols if isinstance(c, str) and c]
        covered = [c for c in required_cols if c in sampled_data.tbl.columns]
        col_coverage = len(covered) / max(len(required_cols), 1)
        method = sampling_meta.get('method', 'uniform')
        score = 0.6 * min(1.0, row_ratio / 0.25) + 0.4 * col_coverage
        if method in ['stratified', 'hybrid']:
            score = min(1.0, score + 0.05)
        if score >= 0.8:
            quality = 'high'
        elif score >= 0.55:
            quality = 'medium'
        else:
            quality = 'low'
        min_ratio = 0.08 if reasoning_plan.get('tool_choice') == 'aqpp' else 0.03
        need_adjustment = row_ratio < min_ratio or quality == 'low'
        suggestion_method = 'hybrid' if reasoning_plan.get('tool_choice') == 'aqpp' else 'stratified'
        suggestion_ratio = min(0.95, max(float(reasoning_plan.get('sampling_budget_ratio', 0.2)) + 0.1, 0.1))
        reason = f'row_ratio={row_ratio:.3f}, col_coverage={col_coverage:.3f}, method={method}'
        return {
            'quality_score': round(score, 4),
            'quality_level': quality,
            'need_adjustment': bool(need_adjustment),
            'reason': reason,
            'suggestion': {
                'sampling_method': suggestion_method,
                'sampling_budget_ratio': round(suggestion_ratio, 4)
            }
        }

    def _normalize_result(self, result: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
        out = deepcopy(fallback)
        if not isinstance(result, dict):
            return out
        try:
            out['quality_score'] = float(result.get('quality_score', out['quality_score']))
        except Exception:
            pass
        out['quality_score'] = max(0.0, min(1.0, out['quality_score']))
        level = result.get('quality_level', out['quality_level'])
        if isinstance(level, str) and level in ['low', 'medium', 'high']:
            out['quality_level'] = level
        if isinstance(result.get('need_adjustment'), bool):
            out['need_adjustment'] = result['need_adjustment']
        reason = result.get('reason', out['reason'])
        if isinstance(reason, str) and reason.strip():
            out['reason'] = reason.strip()
        suggestion = result.get('suggestion', {})
        if isinstance(suggestion, dict):
            method = suggestion.get('sampling_method')
            if method in ['uniform', 'stratified', 'aqpp_precompute', 'hybrid']:
                out['suggestion']['sampling_method'] = method
            try:
                ratio = suggestion.get('sampling_budget_ratio')
                if ratio is not None:
                    out['suggestion']['sampling_budget_ratio'] = max(0.01, min(0.95, float(ratio)))
            except Exception:
                pass
        return out

    def process(
        self,
        original_data: TQAData,
        sampled_data: TQAData,
        reasoning_plan: Dict[str, Any],
        sampling_meta: Dict[str, Any]
    ) -> Dict[str, Any]:
        fallback = self._rule_based_judge(original_data, sampled_data, reasoning_plan, sampling_meta or {})
        prompt = JUDGE_PROMPT.format(
            question=original_data.question,
            objective=reasoning_plan.get('objective', ''),
            sampling_profile=json.dumps(sampling_meta or {}, ensure_ascii=False)
        )
        raw = self.gpt.query(prompt)
        self.logger.log_message(msg=f'Judge Raw Output: {raw}')
        try:
            llm_result = json.loads(self._strip_json(raw))
        except Exception:
            llm_result = fallback
        final_result = self._normalize_result(llm_result, fallback)
        self.logger.log_message(msg=f'Judge Final Result: {json.dumps(final_result, ensure_ascii=False)}')
        return final_result
