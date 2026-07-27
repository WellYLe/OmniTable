from __future__ import annotations

"""
查询模板模块。

该模块封装 AVG 场景下的估计流程：
- 先在样本上构造用户条件与物化条件的差分估计；
- 再结合预计算的 SUM/COUNT 前缀立方体做补偿；
- 最终返回 AVG 估计值与置信区间。
"""

import math
from typing import List, Tuple

from .aqpp import Aqpp
from .common_content import CA, Condition, MTL_STRU, Settings, double_greater, double_leq, double_less


class QueryTemplate:
    @staticmethod
    def compute_difference_for_avg(
        sample: List[List[float]],
        user_demands: List[Condition],
        mtl_choices: List[Condition],
        ci_index: float,
        ufactor: float,
    ) -> float:
        sum_v = 0.0
        sum2 = 0.0
        row_num = len(sample[0])
        user_dim = len(user_demands)
        mpred = 0.0
        for ri in range(row_num):
            mmeet = True
            for ci in range(1, user_dim + 1):
                con_data = sample[ci][ri]
                if double_leq(con_data, mtl_choices[ci - 1].lb) or double_greater(con_data, mtl_choices[ci - 1].ub):
                    mmeet = False
                    break
            if mmeet:
                mpred += 1.0
        mfactor = row_num / mpred if mpred > 0 else 0.0
        for ri in range(row_num):
            umeet = True
            mmeet = True
            for ci in range(1, user_dim + 1):
                con_data = sample[ci][ri]
                if double_less(con_data, user_demands[ci - 1].lb) or double_greater(con_data, user_demands[ci - 1].ub):
                    umeet = False
                if double_leq(con_data, mtl_choices[ci - 1].lb) or double_greater(con_data, mtl_choices[ci - 1].ub):
                    mmeet = False
            udata = sample[0][ri] * ufactor if umeet else 0.0
            mdata = sample[0][ri] * mfactor if mmeet else 0.0
            data = udata - mdata
            sum_v += data
            sum2 += data * data
        variance = sum2 / row_num - (sum_v / row_num) * (sum_v / row_num)
        return ci_index * math.sqrt(max(variance, 0.0) / row_num)

    @staticmethod
    def compute_ufactor(sample: List[List[float]], user_demands: List[Condition]) -> float:
        row_num = len(sample[0])
        user_dim = len(user_demands)
        upred = 0.0
        for ri in range(row_num):
            umeet = True
            for ci in range(1, user_dim + 1):
                con_data = sample[ci][ri]
                if double_less(con_data, user_demands[ci - 1].lb) or double_greater(con_data, user_demands[ci - 1].ub):
                    umeet = False
            if umeet:
                upred += 1.0
        return row_num / upred if upred > 0 else 0.0

    @staticmethod
    def final_compute_difference_for_avg(
        sample: List[List[float]],
        user_demands: List[Condition],
        mtl_choices: List[Condition],
        ufactor: float,
        ci_index: float,
    ) -> List[Tuple[float, float]]:
        diff_sum = diff_sum2 = ssum = ssum2 = 0.0
        row_num = len(sample[0])
        user_dim = len(user_demands)
        mpred = 0.0
        for ri in range(row_num):
            mmeet = True
            for ci in range(1, user_dim + 1):
                con_data = sample[ci][ri]
                if double_leq(con_data, mtl_choices[ci - 1].lb) or double_greater(con_data, mtl_choices[ci - 1].ub):
                    mmeet = False
                    break
            if mmeet:
                mpred += 1.0
        mfactor = row_num / mpred if mpred > 0 else 0.0
        for ri in range(row_num):
            umeet = True
            mmeet = True
            for ci in range(1, user_dim + 1):
                con_data = sample[ci][ri]
                if double_less(con_data, user_demands[ci - 1].lb) or double_greater(con_data, user_demands[ci - 1].ub):
                    umeet = False
                if double_leq(con_data, mtl_choices[ci - 1].lb) or double_greater(con_data, mtl_choices[ci - 1].ub):
                    mmeet = False
            udata = sample[0][ri] * ufactor if umeet else 0.0
            mdata = sample[0][ri] * mfactor if mmeet else 0.0
            data = udata - mdata
            diff_sum += data
            diff_sum2 += data * data
            ssum += udata
            ssum2 += udata * udata
        diff_var = diff_sum2 / row_num - (diff_sum / row_num) * (diff_sum / row_num)
        diff_ci = ci_index * math.sqrt(max(diff_var, 0.0) / row_num)
        s_var = ssum2 / row_num - (ssum / row_num) * (ssum / row_num)
        s_ci = ci_index * math.sqrt(max(s_var, 0.0) / row_num)
        return [(ssum / row_num, s_ci), (diff_sum / row_num, diff_ci)]

    @staticmethod
    def sampling_for_avg(sample: List[List[float]], user_demands: List[Condition], ufactor: float, ci_index: float) -> Tuple[float, float]:
        row_num = len(sample[0])
        user_dim = len(user_demands)
        ssum = ssum2 = 0.0
        for ri in range(row_num):
            umeet = True
            for ci in range(1, user_dim + 1):
                con_data = sample[ci][ri]
                if double_less(con_data, user_demands[ci - 1].lb) or double_greater(con_data, user_demands[ci - 1].ub):
                    umeet = False
            udata = sample[0][ri] * ufactor if umeet else 0.0
            ssum += udata
            ssum2 += udata * udata
        s_var = ssum2 / row_num - (ssum / row_num) * (ssum / row_num)
        s_ci = ci_index * math.sqrt(max(s_var, 0.0) / row_num)
        return ssum / row_num, s_ci

    @staticmethod
    def _fill_point_choices_for_avg(
        col: int,
        ci_index: float,
        ufactor: float,
        small_sample: List[List[float]],
        all_rgs: List[List[Condition]],
        user_demands: List[Condition],
        o_min_ci: float,
        mtl_choices: List[Condition],
        final_mtl_choices: List[Condition],
    ) -> float:
        if col >= len(all_rgs):
            ci = QueryTemplate.compute_difference_for_avg(small_sample, user_demands, mtl_choices, ci_index, ufactor)
            if ci < o_min_ci:
                final_mtl_choices.clear()
                final_mtl_choices.extend([Condition(v.lb, v.ub, v.lb_id, v.ub_id) for v in mtl_choices])
                return ci
            return o_min_ci
        for choice in all_rgs[col]:
            mtl_choices[col] = choice
            o_min_ci = QueryTemplate._fill_point_choices_for_avg(
                col + 1, ci_index, ufactor, small_sample, all_rgs, user_demands, o_min_ci, mtl_choices, final_mtl_choices
            )
        return o_min_ci

    @staticmethod
    def aqpp_query_for_avg(
        query_id: int,
        par: Settings,
        sample: List[List[float]],
        small_sample: List[List[float]],
        mtl_points: List[List[CA]],
        mtl_res_avg_sum: MTL_STRU,
        mtl_res_avg_count: MTL_STRU,
        user_demands: List[Condition],
    ) -> Tuple[float, float]:
        dim = len(par.CONDITION_NAMES)
        all_rgs: List[List[Condition]] = []
        ufactor = QueryTemplate.compute_ufactor(sample, user_demands)
        aqpp_oper = Aqpp(par.SAMPLE_ROW_NUM, par.SAMPLE_RATE, par.CI_INDEX)
        aqpp_oper.gen_all_ranges(mtl_points, user_demands, all_rgs)
        for rgs in all_rgs:
            if len(rgs) < 1:
                return QueryTemplate.sampling_for_avg(sample, user_demands, ufactor, par.CI_INDEX)
        mtl_choices = [Condition() for _ in range(len(all_rgs))]
        final_mtl_choices: List[Condition] = []
        min_ci = float("inf")
        QueryTemplate._fill_point_choices_for_avg(
            0, par.CI_INDEX, ufactor, small_sample, all_rgs, user_demands, min_ci, mtl_choices, final_mtl_choices
        )
        final_diff_res = QueryTemplate.final_compute_difference_for_avg(sample, user_demands, final_mtl_choices, ufactor, par.CI_INDEX)
        spl_est_ci = final_diff_res[0]
        hybrid_est_ci = final_diff_res[1]
        if spl_est_ci[1] < hybrid_est_ci[1]:
            return spl_est_ci
        inds_sum = [0] * dim
        delta_sum = aqpp_oper.compute_mquery(0, inds_sum, mtl_res_avg_sum, final_mtl_choices, 0.0, 0)
        inds_count = [0] * dim
        delta_count = aqpp_oper.compute_mquery(0, inds_count, mtl_res_avg_count, final_mtl_choices, 0.0, 0)
        delta_avg = delta_sum / delta_count if delta_count > 0 else 0.0
        return hybrid_est_ci[0] + delta_avg, hybrid_est_ci[1]
