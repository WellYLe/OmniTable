from __future__ import annotations

"""
Aqpp 核心模块（非分层版本）。

主要流程：
1) 依据用户过滤条件与物化点生成候选区间组合；
2) 在小样本上搜索使差分估计置信区间最小的物化区间；
3) 在全样本上比较“纯采样估计”与“混合估计（采样差分 + 预计算补偿）”；
4) 返回更稳定的估计值与对应 CI。
"""

import bisect
import math
from dataclasses import dataclass
from itertools import product
from typing import List, Sequence, Tuple

from .common_content import CA, Condition, MTL_STRU, double_greater, double_leq, double_less
from .sampling import Sampling


# 单个维度上的候选区间集合类型。
RGs = List[Condition]


@dataclass
class _Par:
    """运行参数容器。

    sample_row_num: 样本行数（用于方差与误差尺度计算）
    sample_rate: 抽样率（用于把样本估计放大到总体）
    ci_index: 置信区间系数（如 95% 对应 1.96）
    """

    sample_row_num: int
    sample_rate: float
    ci_index: float


class Aqpp:
    """AQP++ 非分层 SUM 查询估计器。

    核心思想：
    - 在样本上做“用户条件 - 物化条件”的差分估计；
    - 用预计算立方体补上物化条件对应的确定性部分；
    - 与纯采样估计比较，选择 CI 更小的结果。
    """

    def __init__(self, sample_row_num: int, sample_rate: float, ci_index: float) -> None:
        """初始化估计器参数。"""
        self.par = _Par(sample_row_num=sample_row_num, sample_rate=sample_rate, ci_index=ci_index)

    def aqpp_sum_query(
        self,
        query_id: int,
        sample: List[List[float]],
        small_sample: List[List[float]],
        mtl_points: List[List[CA]],
        mtl_res: MTL_STRU,
        user_demands: List[Condition],
    ) -> Tuple[float, float]:
        """执行一次 SUM 查询估计。

        参数：
        - sample: 主样本（用于最终估计）
        - small_sample: 小样本（用于搜索更优物化区间）
        - mtl_points: 每个维度的物化点
        - mtl_res: 预计算前缀立方体（多维索引 -> 聚合值）
        - user_demands: 用户查询条件

        返回：
        - (est, ci): 估计值与置信区间半径

        步骤：
        1) 为每个维度生成可选区间；
        2) 若某维无可选区间，则回退纯采样；
        3) 在小样本上搜索 CI 最小的区间组合；
        4) 在主样本上比较纯采样与混合估计 CI；
        5) 若混合更优，再加上预计算补偿项。
        """
        all_rgs: List[RGs] = []
        self.gen_all_ranges(mtl_points, user_demands, all_rgs)
        if not all_rgs:
            return Sampling(self.par.sample_rate, self.par.ci_index).sampling_for_sum_query(sample, user_demands)
        for rgs in all_rgs:
            if len(rgs) < 1:
                return Sampling(self.par.sample_rate, self.par.ci_index).sampling_for_sum_query(sample, user_demands)

        mtl_choices = [Condition() for _ in range(len(all_rgs))]
        final_mtl_choices: List[Condition] = []
        min_ci = float("inf")
        self.fill_materialize_choices(0, small_sample, all_rgs, user_demands, min_ci, mtl_choices, final_mtl_choices)

        final_diff_res: List[Tuple[float, float]] = []
        self.final_compute_difference(sample, user_demands, final_mtl_choices, final_diff_res)
        spl_sum_ci = final_diff_res[0]
        hybrid_sum_ci = final_diff_res[1]

        if spl_sum_ci[1] < hybrid_sum_ci[1]:
            return spl_sum_ci
        if len(mtl_res) == 0:
            return -1.0, hybrid_sum_ci[1]

        inds = [0 for _ in range(len(mtl_points))]
        sum2 = self.compute_mquery(0, inds, mtl_res, final_mtl_choices, 0.0, 0)
        hybrid_est = hybrid_sum_ci[0] + sum2
        hybrid_ci = hybrid_sum_ci[1]

        # Sanity check: if hybrid estimate deviates too far from pure sampling,
        # the materialization compensation is unreliable — fall back to sampling.
        if spl_sum_ci[1] > 0 and abs(hybrid_est - spl_sum_ci[0]) > 3 * spl_sum_ci[1]:
            return spl_sum_ci

        return hybrid_est, hybrid_ci

    def compute_mquery(
        self,
        col: int,
        inds: List[int],
        mtl_res: MTL_STRU,
        mtl_choices: Sequence[Condition],
        o_sum: float,
        minus_value: int,
    ) -> float:
        """按 inclusion-exclusion 从前缀立方体取补偿值。

        该递归会遍历每个维度的上下边界组合（2^d 个顶点），
        并依据顶点奇偶性加减对应前缀值，得到目标超矩形聚合结果。
        """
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
        """根据物化点下标生成区间条件对象。"""
        return Condition(lb_id=lbid, ub_id=ubid, lb=(-float("inf") if lbid < 0 else mtl_points[lbid].condition_value), ub=mtl_points[ubid].condition_value)

    @staticmethod
    def _upper_bound(col: List[CA], value: float) -> int:
        """返回首个 > value 的位置（右边界二分）。"""
        arr = [x.condition_value for x in col]
        return bisect.bisect_right(arr, value)

    @staticmethod
    def _lower_bound(col: List[CA], value: float) -> int:
        """返回首个 >= value 的位置（左边界二分）。"""
        arr = [x.condition_value for x in col]
        return bisect.bisect_left(arr, value)

    def gen_all_ranges(self, mtl_points: List[List[CA]], user_demands: List[Condition], o_all_rgs: List[RGs]) -> None:
        """为每个维度生成候选物化区间集合。

        对每个维度最多构造 4 个候选区间（由用户上下界在物化点上的左右邻接组合而来），
        后续会在各维候选区间的笛卡尔组合中搜索最小 CI 方案。
        """
        o_all_rgs.clear()
        for ci in range(len(mtl_points)):
            if ci >= len(user_demands):
                user_lb, user_ub = -float("inf"), float("inf")
            else:
                user_lb, user_ub = user_demands[ci].lb, user_demands[ci].ub

            col = mtl_points[ci]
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

    def compute_difference_for_sum(self, sample: List[List[float]], user_demands: List[Condition], mtl_choices: List[Condition]) -> float:
        """计算差分随机变量 (U-M) 的 CI。

        U: 用户真实条件命中的聚合贡献
        M: 物化区间条件命中的聚合贡献

        该 CI 用于衡量“采样差分部分”的不确定性，
        在候选物化区间搜索阶段作为优化目标（越小越好）。
        """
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
                    break
            for ci in range(1, len(mtl_choices) + 1):
                con_data = sample[ci][ri]
                if double_leq(con_data, mtl_choices[ci - 1].lb) or double_greater(con_data, mtl_choices[ci - 1].ub):
                    mmeet = False
                    break

            udata = sample[0][ri] if umeet else 0.0
            mdata = sample[0][ri] if mmeet else 0.0
            data = udata - mdata
            sum_v += data
            sum2 += data * data

        variance = sum2 / row_num - (sum_v / row_num) * (sum_v / row_num)
        return self.par.ci_index * math.sqrt(max(variance, 0.0) / row_num) * row_num / self.par.sample_rate

    def final_compute_difference(
        self,
        sample: List[List[float]],
        user_demands: List[Condition],
        mtl_choices: List[Condition],
        final_diff_res: List[Tuple[float, float]],
    ) -> None:
        """同时计算纯采样与混合差分两套估计及其 CI。

        输出顺序：
        - final_diff_res[0] = (纯采样估计, 纯采样 CI)
        - final_diff_res[1] = (差分部分估计, 差分 CI)
        """
        hsum = hsum2 = ssum = ssum2 = 0.0
        row_num = len(sample[0])

        for ri in range(row_num):
            umeet = True
            mmeet = True
            for ci in range(1, len(user_demands) + 1):
                con_data = sample[ci][ri]
                if double_less(con_data, user_demands[ci - 1].lb) or double_greater(con_data, user_demands[ci - 1].ub):
                    umeet = False
                    break
            for ci in range(1, len(mtl_choices) + 1):
                con_data = sample[ci][ri]
                if double_leq(con_data, mtl_choices[ci - 1].lb) or double_greater(con_data, mtl_choices[ci - 1].ub):
                    mmeet = False
                    break

            udata = sample[0][ri] if umeet else 0.0
            mdata = sample[0][ri] if mmeet else 0.0
            data = udata - mdata
            hsum += data
            hsum2 += data * data
            ssum += udata
            ssum2 += udata * udata

        hvariance = hsum2 / row_num - (hsum / row_num) * (hsum / row_num)
        hci = self.par.ci_index * math.sqrt(max(hvariance, 0.0) / row_num) * row_num / self.par.sample_rate
        svariance = ssum2 / row_num - (ssum / row_num) * (ssum / row_num)
        sci = self.par.ci_index * math.sqrt(max(svariance, 0.0) / row_num) * row_num / self.par.sample_rate

        final_diff_res.clear()
        final_diff_res.append((ssum / self.par.sample_rate, sci))
        final_diff_res.append((hsum / self.par.sample_rate, hci))

    def fill_materialize_choices(
        self,
        col: int,
        small_sample: List[List[float]],
        all_rgs: List[RGs],
        user_demands: List[Condition],
        o_min_ci: float,
        mtl_choices: List[Condition],
        final_mtl_choices: List[Condition],
    ) -> float:
        """递归搜索各维区间组合，找到最小 CI 的物化选择。

        all_rgs[col] 中存放第 col 维可选区间，
        该函数遍历笛卡尔积并记录当前最优组合。
        """
        if col >= len(all_rgs):
            ci = self.compute_difference_for_sum(small_sample, user_demands, mtl_choices)
            if ci < o_min_ci:
                final_mtl_choices.clear()
                final_mtl_choices.extend([Condition(v.lb, v.ub, v.lb_id, v.ub_id) for v in mtl_choices])
                return ci
            return o_min_ci

        for choice in all_rgs[col]:
            mtl_choices[col] = choice
            o_min_ci = self.fill_materialize_choices(col + 1, small_sample, all_rgs, user_demands, o_min_ci, mtl_choices, final_mtl_choices)
        return o_min_ci
