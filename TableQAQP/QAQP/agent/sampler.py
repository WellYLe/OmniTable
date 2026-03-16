import sys
import os
import json
import copy
import math
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
autoprep_path = os.path.join(current_dir, '../../../AutoPrep')
sys.path.append(autoprep_path)
aqpp_path = os.path.join(current_dir, '../../../aqppp/aqppp')
sys.path.append(aqpp_path)

from src.model.mula_tabpro.base.base import Agent
from src.data import TQAData
from global_values import LLM_NAME
from ..prompt.sampler_prompt import SAMPLER_PROMPT
try:
    from python_aqpp import Precompute, Tool
except Exception:
    Precompute = None
    Tool = None

class QAQPSampler(Agent):
    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/qaqp_log', logger_file='qaqp.log'):
        super().__init__(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file, agent_name='sampler')

    def _strip_json(self, response: str) -> str:
        json_str = response
        if "```json" in response:
            json_str = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            json_str = response.split("```")[1].split("```")[0].strip()
        return json_str

    def _llm_sample(self, data: TQAData):
        schema_info = []
        for col in data.tbl.columns:
            dtype = str(data.tbl[col].dtype)
            sample_val = str(data.tbl[col].iloc[0]) if not data.tbl.empty else "N/A"
            schema_info.append(f"{col} ({dtype}): e.g., {sample_val}")
        schema_str = "\n".join(schema_info)
        prompt = SAMPLER_PROMPT.format(table_schema=schema_str, question=data.question)
        response = self.gpt.query(prompt)
        self.logger.log_message(msg=f"Sampler Response: {response}")
        try:
            json_str = self._strip_json(response)
            result = json.loads(json_str)
            cols = result.get('columns', [])
            rows = result.get('row_indices', [])
            valid_cols = [c for c in cols if c in data.tbl.columns]
            if not valid_cols:
                valid_cols = list(data.tbl.columns)
            data.tbl = data.tbl[valid_cols]
            if rows:
                valid_rows = [r for r in rows if 0 <= r < len(data.tbl)]
                if valid_rows:
                    data.tbl = data.tbl.iloc[valid_rows]
            self.logger.log_message(msg=f"Sampled Table Shape: {data.tbl.shape}")
        except Exception as e:
            self.logger.log_message(level='error', msg=f"Error in sampler: {e}")
        return data

    def _infer_numeric_cols(self, table: pd.DataFrame):
        return list(table.select_dtypes(include=['number']).columns)

    def _build_aqpp_artifacts(self, sampled_tbl: pd.DataFrame, original_rows: int, plan: dict):
        if Precompute is None or Tool is None:
            return None
        aqpp_request = plan.get('aqpp_request', {})
        target_col = aqpp_request.get('target_column')
        cond_cols = aqpp_request.get('condition_columns', [])
        if target_col not in sampled_tbl.columns:
            return None
        valid_cond_cols = [c for c in cond_cols if c in sampled_tbl.columns and c != target_col]
        use_cols = [target_col] + valid_cond_cols
        if len(use_cols) < 1:
            return None
        working = sampled_tbl[use_cols].copy()
        for c in use_cols:
            working[c] = pd.to_numeric(working[c], errors='coerce')
        working = working.dropna().reset_index(drop=True)
        if len(working) <= 1:
            return None
        matrix = [working[target_col].astype(float).tolist()]
        for c in valid_cond_cols:
            matrix.append(working[c].astype(float).tolist())
        if len(matrix[0]) <= 1:
            return None
        mtl_points = Tool.trans_sample(matrix)
        precompute = Precompute('inmem', 'sample', target_col, valid_cond_cols)
        mtl_data, _ = precompute.compute_data_cube_from_table(mtl_points, matrix)
        mtl_res, _ = precompute.get_prefix_sum_cube(mtl_points, mtl_data)
        small_n = max(1, int(len(working) * 0.3))
        small_df = working.sample(n=small_n, random_state=42) if len(working) > small_n else working
        small_matrix = [small_df[target_col].astype(float).tolist()]
        for c in valid_cond_cols:
            small_matrix.append(small_df[c].astype(float).tolist())
        effective_sample_rate = len(working) / max(original_rows, 1)
        return {
            'matrix': matrix,
            'small_matrix': small_matrix,
            'mtl_points': mtl_points,
            'mtl_res': mtl_res,
            'target_column': target_col,
            'condition_columns': valid_cond_cols,
            'sample_rate': max(1e-8, float(effective_sample_rate)),
            'sample_row_num': len(working),
            'sample_prob': [1.0 / max(len(working), 1)] * len(working),
            'small_sample_prob': [1.0 / max(len(small_df), 1)] * len(small_df),
        }

    def _plan_sample(self, data: TQAData, plan: dict):
        tbl = data.tbl
        if len(tbl) == 0:
            package = {
                'sampled_data': data,
                'sample_profile': {
                    'method': plan.get('sampling_method', 'uniform'),
                    'budget_ratio': float(plan.get('sampling_budget_ratio', 1.0)),
                    'row_count': 0,
                    'row_ratio': 0.0,
                    'selected_columns': list(tbl.columns)
                },
                'aqpp_artifacts': None
            }
            return package
        method = plan.get('sampling_method', 'uniform')
        budget_ratio = float(plan.get('sampling_budget_ratio', 0.2))
        budget_ratio = max(0.01, min(0.95, budget_ratio))
        aqpp_request = plan.get('aqpp_request', {})
        target_col = aqpp_request.get('target_column')
        cond_cols = aqpp_request.get('condition_columns', [])
        selected_cols = []
        for col in [target_col] + cond_cols:
            if col in tbl.columns and col not in selected_cols:
                selected_cols.append(col)
        if not selected_cols:
            numeric_cols = self._infer_numeric_cols(tbl)
            selected_cols = numeric_cols[:3] if numeric_cols else list(tbl.columns)[:6]
        if not selected_cols:
            selected_cols = list(tbl.columns)
        n = max(1, int(math.ceil(len(tbl) * budget_ratio)))
        sampled_tbl = tbl
        if method in ['stratified', 'hybrid'] and len(cond_cols) > 0:
            strat_col = next((c for c in cond_cols if c in tbl.columns), None)
            if strat_col is not None:
                groups = tbl.groupby(strat_col, dropna=False, sort=False)
                pieces = []
                for _, grp in groups:
                    gn = max(1, int(math.ceil(len(grp) * budget_ratio)))
                    if len(grp) > gn:
                        pieces.append(grp.sample(n=gn, random_state=42))
                    else:
                        pieces.append(grp)
                if len(pieces) > 0:
                    sampled_tbl = pd.concat(pieces, axis=0).drop_duplicates().reset_index(drop=True)
                else:
                    sampled_tbl = tbl.sample(n=n, random_state=42) if len(tbl) > n else tbl.copy()
            else:
                sampled_tbl = tbl.sample(n=n, random_state=42) if len(tbl) > n else tbl.copy()
        else:
            sampled_tbl = tbl.sample(n=n, random_state=42) if len(tbl) > n else tbl.copy()
        sampled_tbl = sampled_tbl[selected_cols].reset_index(drop=True)
        sampled_data = copy.deepcopy(data)
        sampled_data.tbl = sampled_tbl
        aqpp_artifacts = None
        if method in ['aqpp_precompute', 'hybrid'] or plan.get('tool_choice') == 'aqpp':
            aqpp_artifacts = self._build_aqpp_artifacts(sampled_tbl, len(tbl), plan)
        sample_profile = {
            'method': method,
            'budget_ratio': budget_ratio,
            'row_count': len(sampled_tbl),
            'row_ratio': len(sampled_tbl) / max(len(tbl), 1),
            'selected_columns': selected_cols
        }
        return {
            'sampled_data': sampled_data,
            'sample_profile': sample_profile,
            'aqpp_artifacts': aqpp_artifacts
        }

    def process(self, data: TQAData, reasoning_plan: dict = None):
        self.logger.log_message(msg=f"Sampling for question: {data.question}")
        if reasoning_plan is None:
            return self._llm_sample(data)
        package = self._plan_sample(data, reasoning_plan)
        self.logger.log_message(msg=f"Sampled Table Shape: {package['sampled_data'].tbl.shape}")
        self.logger.log_message(msg=f"Sample Profile: {json.dumps(package['sample_profile'], ensure_ascii=False)}")
        return package
