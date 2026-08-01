from __future__ import annotations

"""
StratifiedAqpp 核心模块（分层版本）。

与 Aqpp 的核心思想一致，但在估计与方差计算中显式使用样本概率，
从而适配非均匀抽样策略并降低偏差。
"""

import bisect
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .common_content import CA, Condition, MTL_STRU, double_greater, double_leq, double_less
from .stratified_sampling import StratifiedSampling

RGs = List[Condition]


@dataclass
class _Par:
    ci_index: float


class StratifiedAqpp:
    def __init__(self, ci_index: float) -> None:
        self.par = _Par(ci_index=ci_index)

    def aqpp_sum_query(
        self,
        query_id: int,
        sample: List[List[float]],
        sample_prob: List[float],
        small_sample: List[List[float]],
        small_sample_prob: List[float],
        mtl_points: List[List[CA]],
        mtl_res: MTL_STRU,
        user_demands: List[Condition],
    ) -> Tuple[float, float]:
        all_rgs: List[RGs] = []
        self.gen_all_ranges(mtl_points, user_demands, all_rgs)
        for rgs in all_rgs:
            if len(rgs) < 1:
                return StratifiedSampling(self.par.ci_index).sampling_for_sum_query(sample, sample_prob, user_demands)
        mtl_choices = [Condition() for _ in range(len(all_rgs))]
        final_mtl_choices: List[Condition] = []
        min_ci = float("inf")
        self.fill_materialize_choices(0, small_sample, small_sample_prob, all_rgs, user_demands, min_ci, mtl_choices, final_mtl_choices)
        final_diff_res: List[Tuple[float, float]] = []
        self.final_compute_difference(sample, sample_prob, user_demands, final_mtl_choices, final_diff_res)
        spl_sum_ci = final_diff_res[0]
        hybrid_sum_ci = final_diff_res[1]
        if spl_sum_ci[1] < hybrid_sum_ci[1]:
            return spl_sum_ci
        inds = [0 for _ in range(len(mtl_points))]
        sum2 = self.compute_mquery(0, inds, mtl_res, final_mtl_choices, 0.0, 0)
        return hybrid_sum_ci[0] + sum2, hybrid_sum_ci[1]

    def compute_mquery(
        self,
        col: int,
        inds: List[int],
        mtl_res: MTL_STRU,
        mtl_choices: Sequence[Condition],
        o_sum: float,
        minus_value: int,
    ) -> float:
        if col >= len(mtl_choices):
            t = 1
            for i in range(len(inds)):
                if inds[i] < 0:
                    return o_sum
                if inds[i] == mtl_choices[i].lb_id - minus_value:
                    t *= -1
            key = tuple(inds)
            if key in mtl_res:
                o_sum += t * mtl_res[key]
            return o_sum
        for i in range(2):
            inds[col] = mtl_choices[col].lb_id - minus_value if i == 0 else mtl_choices[col].ub_id
            o_sum = self.compute_mquery(col + 1, inds, mtl_res, mtl_choices, o_sum, minus_value)
        return o_sum

    def gen_condition(self, mtl_points: List[CA], lbid: int, ubid: int) -> Condition:
        return Condition(lb_id=lbid, ub_id=ubid, lb=(-float("inf") if lbid < 0 else mtl_points[lbid].condition_value), ub=mtl_points[ubid].condition_value)

    @staticmethod
    def _upper_bound(col: List[CA], value: float) -> int:
        return bisect.bisect_right([x.condition_value for x in col], value)

    @staticmethod
    def _lower_bound(col: List[CA], value: float) -> int:
        return bisect.bisect_left([x.condition_value for x in col], value)

    def gen_all_ranges(self, mtl_points: List[List[CA]], user_demands: List[Condition], o_all_rgs: List[RGs]) -> None:
        o_all_rgs.clear()
        for ci in range(len(user_demands)):
            col = mtl_points[ci]
            user_lb, user_ub = user_demands[ci].lb, user_demands[ci].ub
            lb_lbid = self._upper_bound(col, user_lb) - 1
            lb_ubid = self._lower_bound(col, user_lb)
            ub_lbid = self._upper_bound(col, user_ub) - 1
            ub_ubid = self._lower_bound(col, user_ub)
            if lb_ubid >= len(col):
                lb_ubid = -1
            if ub_ubid >= len(col):
                ub_ubid = -1
            if lb_lbid == lb_ubid and lb_lbid != -1:
                lb_lbid -= 1
            if ub_lbid == ub_ubid and ub_lbid != -1:
                if ub_ubid + 1 <= len(col) - 1:
                    ub_ubid += 1
                else:
                    ub_lbid -= 1
            rgs: RGs = []
            if lb_lbid < ub_lbid:
                rgs.append(self.gen_condition(col, lb_lbid, ub_lbid))
            if lb_lbid < ub_ubid:
                rgs.append(self.gen_condition(col, lb_lbid, ub_ubid))
            if lb_ubid != -1 and lb_ubid < ub_lbid:
                rgs.append(self.gen_condition(col, lb_ubid, ub_lbid))
            if lb_ubid != -1 and lb_ubid < ub_ubid:
                rgs.append(self.gen_condition(col, lb_ubid, ub_ubid))
            o_all_rgs.append(rgs)

    def compute_difference_for_sum(
        self,
        sample: List[List[float]],
        sample_prob: List[float],
        user_demands: List[Condition],
        mtl_choices: List[Condition],
    ) -> float:
        sum_v = 0.0
        sum2 = 0.0
        row_num = len(sample[0])
        for ri in range(row_num):
            umeet = True
            mmeet = True
            for ci in range(1, len(user_demands) + 1):
                con_data = sample[ci][ri]
                if double_less(con_data, user_demands[ci - 1].lb) or double_greater(con_data, user_demands[ci - 1].ub):
                    umeet = False
                if double_leq(con_data, mtl_choices[ci - 1].lb) or double_greater(con_data, mtl_choices[ci - 1].ub):
                    mmeet = False
            udata = sample[0][ri] / sample_prob[ri] if umeet else 0.0
            mdata = sample[0][ri] / sample_prob[ri] if mmeet else 0.0
            data = udata - mdata
            sum_v += data
            sum2 += data * data
        variance = sum2 / row_num - (sum_v / row_num) * (sum_v / row_num)
        return self.par.ci_index * math.sqrt(max(variance, 0.0) / row_num)

    def final_compute_difference(
        self,
        sample: List[List[float]],
        sample_prob: List[float],
        user_demands: List[Condition],
        mtl_choices: List[Condition],
        final_diff_res: List[Tuple[float, float]],
    ) -> None:
        hsum = hsum2 = ssum = ssum2 = 0.0
        row_num = len(sample[0])
        for ri in range(row_num):
            umeet = True
            mmeet = True
            for ci in range(1, len(user_demands) + 1):
                con_data = sample[ci][ri]
                if double_less(con_data, user_demands[ci - 1].lb) or double_greater(con_data, user_demands[ci - 1].ub):
                    umeet = False
                if double_leq(con_data, mtl_choices[ci - 1].lb) or double_greater(con_data, mtl_choices[ci - 1].ub):
                    mmeet = False
            udata = sample[0][ri] / sample_prob[ri] if umeet else 0.0
            mdata = sample[0][ri] / sample_prob[ri] if mmeet else 0.0
            data = udata - mdata
            hsum += data
            hsum2 += data * data
            ssum += udata
            ssum2 += udata * udata
        hvariance = hsum2 / row_num - (hsum / row_num) * (hsum / row_num)
        hci = self.par.ci_index * math.sqrt(max(hvariance, 0.0) / row_num)
        svariance = ssum2 / row_num - (ssum / row_num) * (ssum / row_num)
        sci = self.par.ci_index * math.sqrt(max(svariance, 0.0) / row_num)
        final_diff_res.clear()
        final_diff_res.append((ssum / row_num, sci))
        final_diff_res.append((hsum / row_num, hci))

    def fill_materialize_choices(
        self,
        col: int,
        small_sample: List[List[float]],
        small_sample_prob: List[float],
        all_rgs: List[RGs],
        user_demands: List[Condition],
        o_min_ci: float,
        mtl_choices: List[Condition],
        final_mtl_choices: List[Condition],
    ) -> float:
        if col >= len(all_rgs):
            ci = self.compute_difference_for_sum(small_sample, small_sample_prob, user_demands, mtl_choices)
            if ci < o_min_ci:
                final_mtl_choices.clear()
                final_mtl_choices.extend([Condition(v.lb, v.ub, v.lb_id, v.ub_id) for v in mtl_choices])
                return ci
            return o_min_ci
        for choice in all_rgs[col]:
            mtl_choices[col] = choice
            o_min_ci = self.fill_materialize_choices(
                col + 1, small_sample, small_sample_prob, all_rgs, user_demands, o_min_ci, mtl_choices, final_mtl_choices
            )
        return o_min_ci
