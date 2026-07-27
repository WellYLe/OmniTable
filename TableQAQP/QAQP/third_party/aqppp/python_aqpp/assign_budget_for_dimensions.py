from __future__ import annotations

"""
跨维度预算分配模块。

目标是在总物化点预算固定时，为每个维度分配合适点数，
使整体误差上界尽可能小。核心做法是：
- 先构建每个维度“点数-误差”轮廓；
- 再通过二分误差阈值与约束调整，得到满足预算的点数组合。
"""

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .common_content import CA, Settings, double_geq, double_greater, double_leq
from .hill_climbing import CLB_ADJUST_MINVAR, CLB_EVEN_INIT, HillClimbing


@dataclass
class Point:
    mtl_num: int
    err: float
    a: float = -1.0
    b: float = -1.0


@dataclass
class ME:
    dim_id: int
    mtl_num: int
    err: float


class AssignBudgetForDimensions:
    def __init__(self, settings: Settings, uniform: bool) -> None:
        self.sample_rate = settings.SAMPLE_RATE
        self.uniform = uniform
        self.all_mtl_points = settings.ALL_MTL_POINTS
        self.piece_num = settings.EP_PIECE_NUM
        self.sample_row_num = settings.SAMPLE_ROW_NUM
        self.ci_index = settings.CI_INDEX
        self.climb_max_iter = settings.NF_MAX_ITER
        self.climb_init_distinct_even = settings.INIT_DISTINCT_EVEN

    def assign_budget(self, casample: List[List[CA]], adjust_way: int = CLB_ADJUST_MINVAR) -> List[int]:
        if len(casample) == 1:
            return [self.all_mtl_points]
        err_profiles = self.build_error_profiles(casample, adjust_way)
        return self.assign_budget_with_profile(casample, err_profiles)

    def assign_budget_with_profile(self, casample: List[List[CA]], err_profiles: List[List[Point]]) -> List[int]:
        dim = len(casample)
        init_max_err = 0.0
        left_mtl_res = [ME(i, err_profiles[i][0].mtl_num, err_profiles[i][0].err) for i in range(dim)] + [ME(-1, 1, 0.0)]
        right_mtl_res = [ME(i, err_profiles[i][-1].mtl_num, err_profiles[i][-1].err) for i in range(dim)] + [ME(-1, -1, 0.0)]
        for i in range(dim):
            init_max_err = max(init_max_err, err_profiles[i][0].err)
        left_mtl_res[dim] = ME(-1, 1, init_max_err)
        right_over_int = True
        self.binsearch_max_error(err_profiles, left_mtl_res, right_mtl_res, right_over_int)
        mtl_res = right_mtl_res if right_mtl_res[dim].mtl_num <= self.all_mtl_points else left_mtl_res
        act_product = mtl_res[dim].mtl_num
        mtl_res = sorted(mtl_res, key=lambda x: x.err, reverse=True)
        out = [0] * dim
        for ci in range(dim + 1):
            dim_id = mtl_res[ci].dim_id
            if dim_id == -1:
                continue
            cur_min_mtl = mtl_res[ci].mtl_num
            lb_other = act_product // max(cur_min_mtl, 1)
            out[dim_id] = min(len(casample[dim_id]), self.all_mtl_points // max(lb_other, 1))
            act_product = (act_product // max(cur_min_mtl, 1)) * out[dim_id]
        return out

    def find_min_points_num(self, err_profile: List[Point], err: float) -> int:
        if double_leq(err_profile[0].err, err):
            return err_profile[0].mtl_num
        if double_geq(err_profile[-1].err, err):
            return err_profile[-1].mtl_num
        pos = -1
        for i in range(len(err_profile) - 1):
            if double_geq(err_profile[i].err, err) and double_leq(err_profile[i + 1].err, err):
                pos = i
                break
        a = err_profile[pos].a
        b = err_profile[pos].b
        x = int((a / max(err - b, 1e-12)) ** 2.0)
        real_err = a / math.sqrt(max(x, 1)) + b
        max_mtl = err_profile[-1].mtl_num
        if double_greater(real_err, err) and x < max_mtl:
            x += 1
        return x

    def build_error_profile_1dim(self, cur_col: List[CA], adjust_way: int = CLB_ADJUST_MINVAR) -> List[Point]:
        k_min = 1
        climb = HillClimbing(self.sample_row_num, self.sample_rate, self.ci_index, self.climb_max_iter, self.climb_init_distinct_even)
        _, err_max, _ = climb.choose_points_1dim(cur_col, k_min, CLB_EVEN_INIT, adjust_way)
        k_max = len(cur_col)
        y_gap = (1.0 - 1.0 / math.sqrt(float(k_max))) / float(self.piece_num)
        out = [Point(k_min, err_max)]
        for pi in range(1, self.piece_num):
            cur_y = 1.0 - pi * y_gap
            cur_k = int((1.0 / cur_y) * (1.0 / cur_y))
            while cur_k <= out[pi - 1].mtl_num and cur_k < k_max:
                cur_k += 1
            _, cur_err, _ = climb.choose_points_1dim(cur_col, cur_k)
            if cur_err > out[pi - 1].err:
                cur_err = out[pi - 1].err
            out.append(Point(cur_k, cur_err))
            if cur_k >= k_max:
                break
        if k_max != out[-1].mtl_num:
            out.append(Point(k_max, 0.0))
        while len(out) < self.piece_num + 1:
            out.append(Point(out[-1].mtl_num, out[-1].err))
        for i in range(len(out) - 1):
            x1 = out[i].mtl_num
            x2 = out[i + 1].mtl_num
            y1 = out[i].err
            y2 = out[i + 1].err
            if x1 == x2:
                out[i].a = 0.0
                out[i].b = y1
                continue
            out[i].a = (y1 - y2) / (1.0 / math.sqrt(x1) - 1.0 / math.sqrt(x2))
            out[i].b = y1 - out[i].a / math.sqrt(x1)
        out[-1].a = -1
        out[-1].b = -1
        return out

    @staticmethod
    def infer_error_by_profile(err_profile: List[Point], mtl_num: int) -> float:
        if mtl_num >= err_profile[-1].mtl_num:
            return err_profile[-1].err
        pos = -1
        for i in range(len(err_profile) - 1):
            if err_profile[i].mtl_num <= mtl_num <= err_profile[i + 1].mtl_num:
                pos = i
                break
        a = err_profile[pos].a
        b = err_profile[pos].b
        return a / math.sqrt(max(mtl_num, 1)) + b

    def binsearch_max_error(self, err_profiles: List[List[Point]], left_mtl: List[ME], right_mtl: List[ME], right_over_int: bool) -> float:
        dim = len(err_profiles)
        left_err = left_mtl[dim].err
        right_err = right_mtl[dim].err
        l_product = left_mtl[dim].mtl_num
        r_product = right_mtl[dim].mtl_num
        if (not right_over_int) and l_product == r_product:
            return right_err
        mid_mtl = [ME(-1, 0, 0.0) for _ in range(dim + 1)]
        mid_err = (left_err + right_err) / 2.0
        mid_product = 1
        mid_over_int = False
        real_mid_err = 0.0
        for i in range(dim):
            tp = self.find_min_points_num(err_profiles[i], mid_err)
            mid_mtl[i] = ME(i, tp, self.infer_error_by_profile(err_profiles[i], tp))
            real_mid_err = max(real_mid_err, mid_mtl[i].err)
            if mid_product > (2**31 - 1) // max(tp, 1):
                mid_over_int = True
            else:
                mid_product *= tp
        mid_mtl[dim] = ME(-1, -1 if mid_over_int else mid_product, real_mid_err)
        if (not mid_over_int) and (self.all_mtl_points > mid_product):
            if (not mid_over_int) and mid_product == l_product:
                left_mtl[:] = mid_mtl
                return mid_err
            left_mtl[:] = mid_mtl
            return self.binsearch_max_error(err_profiles, left_mtl, right_mtl, right_over_int)
        if (not right_over_int) and r_product == mid_product:
            return left_err
        right_mtl[:] = mid_mtl
        right_over_int = mid_over_int
        return self.binsearch_max_error(err_profiles, left_mtl, right_mtl, right_over_int)

    def build_error_profiles(self, casample: List[List[CA]], adjust_way: int = CLB_ADJUST_MINVAR) -> List[List[Point]]:
        return [self.build_error_profile_1dim(casample[di], adjust_way) for di in range(len(casample))]
