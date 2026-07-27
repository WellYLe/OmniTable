from __future__ import annotations

"""
物化点选择优化模块。

通过多种初始化策略（均匀/随机/最大方差）与局部迭代调整，
在固定点数下选择更优分割点集合，尽量降低误差上界。
该模块是预算分配与 AQP 混合估计质量的关键基础。
"""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .common_content import CA, double_equal, double_geq, double_greater, double_less

CLB_EVEN_INIT = 0
CLB_RANDOM_INIT = 1
CLB_MAXVAR_INIT = 2
CLB_ADJUST_MINVAR = 3
CLB_ADJUST_NEARONLY = 4


@dataclass
class _Par:
    sample_rate: float
    sample_row_num: int
    ci_index: float
    climb_max_iter: int
    init_distinct_even: bool


class HillClimbing:
    def __init__(self, sample_row_num: int, sample_rate: float, ci_index: float, climb_max_iter: int, init_distinct_even: bool) -> None:
        self.par = _Par(sample_rate=sample_rate, sample_row_num=sample_row_num, ci_index=ci_index, climb_max_iter=climb_max_iter, init_distinct_even=init_distinct_even)
        self.rand = random.Random(0)

    @staticmethod
    def compute_sums(cur_col: List[CA]) -> Tuple[List[float], List[float]]:
        acc_sum = [cur_col[0].sum]
        acc_sqrsum = [cur_col[0].sqrsum]
        for i in range(1, len(cur_col)):
            acc_sum.append(acc_sum[i - 1] + cur_col[i].sum)
            acc_sqrsum.append(acc_sqrsum[i - 1] + cur_col[i].sqrsum)
        return acc_sum, acc_sqrsum

    def choose_points(
        self,
        ca_sample: List[List[CA]],
        mtl_nums: List[int],
        init_way: int = CLB_EVEN_INIT,
        adjust_way: int = CLB_ADJUST_MINVAR,
    ) -> Tuple[List[List[CA]], List[float], List[int]]:
        o_mtl_points: List[List[CA]] = [[] for _ in range(len(ca_sample))]
        o_max_errs = [0.0] * len(ca_sample)
        o_iter_nums = [0] * len(ca_sample)
        for di in range(len(ca_sample)):
            cur_mtl_num = min(len(ca_sample[di]), mtl_nums[di])
            mtl, err, it = self.choose_points_1dim(ca_sample[di], cur_mtl_num, init_way, adjust_way)
            o_mtl_points[di] = mtl
            o_max_errs[di] = err
            o_iter_nums[di] = it
        return o_mtl_points, o_max_errs, o_iter_nums

    def compute_range_variance(self, rg: Tuple[int, int], sum_acc: List[float], sqrsum_acc: List[float]) -> float:
        s, e = rg
        if s == 0:
            sum_v = sum_acc[e]
            sqr_v = sqrsum_acc[e]
        else:
            sum_v = sum_acc[e] - sum_acc[s - 1]
            sqr_v = sqrsum_acc[e] - sqrsum_acc[s - 1]
        var = sqr_v / self.par.sample_row_num - (sum_v / self.par.sample_row_num) * (sum_v / self.par.sample_row_num)
        return max(var, 0.0)

    def compute_relative_variance(self, up_id: int, down_id: int, pid: int, sum_acc: List[float], sqrsum_acc: List[float]) -> float:
        if down_id < 0:
            return self.compute_range_variance((up_id + 1, pid), sum_acc, sqrsum_acc)
        if up_id < 0:
            up_id = -1
        var1 = self.compute_range_variance((up_id + 1, pid), sum_acc, sqrsum_acc)
        var2 = self.compute_range_variance((pid, down_id - 1), sum_acc, sqrsum_acc)
        return min(var1, var2)

    def find_local_two_max_variances(
        self, up_id: int, down_id: int, sum_acc: List[float], sqrsum_acc: List[float]
    ) -> List[Tuple[int, float]]:
        if up_id < 0 and down_id < 0:
            return []
        p_start = 0 if up_id < 0 else up_id + 1
        p_end = len(sum_acc) if down_id < 0 else down_id
        max1: Tuple[int, float] = (-1, -float("inf"))
        max2: Tuple[int, float] = (-1, -float("inf"))
        for pid in range(p_start, p_end):
            rlt_var = self.compute_relative_variance(up_id, down_id, pid, sum_acc, sqrsum_acc)
            if rlt_var > max1[1]:
                max2 = max1
                max1 = (pid, rlt_var)
            elif rlt_var > max2[1]:
                max2 = (pid, rlt_var)
        res: List[Tuple[int, float]] = []
        if max1[0] >= 0:
            res.append(max1)
        if max2[0] >= 0:
            res.append(max2)
        return res

    @staticmethod
    def find_two_max_pieces(
        pieces: Dict[Tuple[int, int], List[Tuple[int, float]]]
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, float]]]:
        maxp1 = (-2, -2)
        maxp2 = (-2, -2)
        max_var1: Tuple[int, float] = (-1, -float("inf"))
        max_var2: Tuple[int, float] = (-1, -float("inf"))
        for key, vals in pieces.items():
            for v in vals:
                if v[1] > max_var1[1]:
                    max_var2 = max_var1
                    max_var1 = v
                    maxp2 = maxp1
                    maxp1 = key
                elif v[1] > max_var2[1]:
                    max_var2 = v
                    maxp2 = key
        max_vars_info: List[Tuple[int, float]] = []
        if max_var1[0] >= 0 and max_var1[1] >= 0:
            max_vars_info.append(max_var1)
        if max_var2[0] >= 0 and max_var2[1] >= 0:
            max_vars_info.append(max_var2)
        max_pieces: List[Tuple[int, int]] = []
        if maxp1[0] >= -1 and maxp1[1] >= -1:
            max_pieces.append(maxp1)
        if maxp2 != maxp1 and maxp2[0] >= -1 and maxp2[1] >= -1:
            max_pieces.append(maxp2)
        return max_pieces, max_vars_info

    def compute_max_error(
        self, pieces: Dict[Tuple[int, int], List[Tuple[int, float]]]
    ) -> Tuple[float, List[Tuple[int, float]]]:
        max_vars = [(-1, -float("inf")), (-1, -float("inf"))]
        for vals in pieces.values():
            for rg_info in vals:
                if rg_info[1] > max_vars[0][1]:
                    max_vars[1] = max_vars[0]
                    max_vars[0] = rg_info
                elif rg_info[1] > max_vars[1][1]:
                    max_vars[1] = rg_info
        max1 = max(max_vars[0][1], 0.0)
        max2 = max(max_vars[1][1], 0.0)
        err = self.par.ci_index * (math.sqrt(max1 / self.par.sample_row_num) + math.sqrt(max2 / self.par.sample_row_num)) * self.par.sample_row_num / self.par.sample_rate
        return err, max_vars

    def init_points_even(self, ca_sample: List[CA], mtl_point_num: int) -> List[CA]:
        mtl_num = min(mtl_point_num, len(ca_sample))
        res: List[CA] = []
        gap = max(1.0, self.par.sample_row_num / mtl_num)
        real_count = 0.0
        ideal_count = gap
        for ri in range(len(ca_sample)):
            real_count += ca_sample[ri].count
            if double_geq(real_count, ideal_count) or (len(ca_sample) - ri <= mtl_num - len(res)):
                res.append(ca_sample[ri])
                if len(res) >= mtl_num:
                    break
                ideal_count = gap * (len(res) + 1)
        res[-1] = ca_sample[-1]
        return sorted(res, key=lambda x: x.condition_value)

    def init_points_random(self, cur_col: List[CA], mtl_point_num: int) -> List[CA]:
        row_num = len(cur_col)
        mtl_num = min(mtl_point_num, row_num)
        ids = list(range(0, row_num - 1))
        self.rand.shuffle(ids)
        o = [cur_col[ids[i]] for i in range(mtl_num - 1)] + [cur_col[row_num - 1]]
        return sorted(o, key=lambda x: x.condition_value)

    def init_points_max_variance(self, cur_col: List[CA], mtl_point_num: int) -> List[CA]:
        row_num = len(cur_col)
        mtl_num = min(mtl_point_num, row_num)
        sum_acc, sum2_acc = self.compute_sums(cur_col)
        rg_var: Dict[Tuple[int, int], float] = {(0, row_num - 1): 0.0}
        mtl_ids: Set[int] = set()
        for _ in range(mtl_num):
            cur_rg = max(rg_var.items(), key=lambda x: x[1])[0]
            pos_vars = self.find_local_two_max_variances(cur_rg[0], cur_rg[1], sum_acc, sum2_acc)
            if len(pos_vars) > 0:
                pos_var = pos_vars[0]
            else:
                pos_var = ((cur_rg[0] + cur_rg[1]) // 2, -1.0)
            up_vars = self.find_local_two_max_variances(cur_rg[0], pos_var[0], sum_acc, sum2_acc)
            down_vars = self.find_local_two_max_variances(pos_var[0], cur_rg[1], sum_acc, sum2_acc)
            up_var = up_vars[0][1] if len(up_vars) > 0 else -1.0
            down_var = down_vars[0][1] if len(down_vars) > 0 else -1.0
            del rg_var[cur_rg]
            rg_var[(cur_rg[0], pos_var[0])] = up_var
            rg_var[(pos_var[0], cur_rg[1])] = down_var
            mtl_ids.add(pos_var[0])
        while len(mtl_ids) < mtl_point_num:
            mtl_ids.add(self.rand.randrange(0, row_num))
        o = [cur_col[i] for i in mtl_ids]
        o[-1] = cur_col[row_num - 1]
        return sorted(o, key=lambda x: x.condition_value)

    def find_remove_point(self, remove_max_var: Dict[int, List[Tuple[int, float]]], except_id: Set[int]) -> int:
        min_var = float("inf")
        min_pid = -1
        for pid, vals in remove_max_var.items():
            if len(vals) == 0 or pid in except_id:
                continue
            var = vals[0][1]
            if var < min_var:
                min_var = var
                min_pid = pid
        return min_pid

    def remove_point(
        self,
        pid: int,
        pieces: Dict[Tuple[int, int], List[Tuple[int, float]]],
        mtl_pre_next_id: Dict[int, Tuple[int, int]],
        remove_max_var: Dict[int, List[Tuple[int, float]]],
        sum_acc: List[float],
        sqrsum_acc: List[float],
    ) -> None:
        pre_id, next_id = mtl_pre_next_id[pid]
        pieces.pop((pre_id, pid), None)
        pieces.pop((pid, next_id), None)
        pieces[(pre_id, next_id)] = list(remove_max_var.get(pid, []))
        del mtl_pre_next_id[pid]
        if pre_id >= 0:
            mtl_pre_next_id[pre_id] = (mtl_pre_next_id[pre_id][0], next_id)
        if next_id >= 0:
            mtl_pre_next_id[next_id] = (pre_id, mtl_pre_next_id[next_id][1])
        remove_max_var.pop(pid, None)
        if pre_id >= 0:
            pn = mtl_pre_next_id[pre_id]
            remove_max_var[pre_id] = self.find_local_two_max_variances(pn[0], pn[1], sum_acc, sqrsum_acc)
        if next_id >= 0:
            pn = mtl_pre_next_id[next_id]
            remove_max_var[next_id] = self.find_local_two_max_variances(pn[0], pn[1], sum_acc, sqrsum_acc)

    def add_point(
        self,
        pid: int,
        rg: Tuple[int, int],
        pieces: Dict[Tuple[int, int], List[Tuple[int, float]]],
        mtl_pre_next_id: Dict[int, Tuple[int, int]],
        remove_max_var: Dict[int, List[Tuple[int, float]]],
        sum_acc: List[float],
        sqrsum_acc: List[float],
    ) -> None:
        pre_id, next_id = rg
        rg_info = pieces.pop(rg)
        new_rg1 = self.find_local_two_max_variances(pre_id, pid, sum_acc, sqrsum_acc)
        new_rg2 = self.find_local_two_max_variances(pid, next_id, sum_acc, sqrsum_acc)
        pieces[(pre_id, pid)] = new_rg1
        pieces[(pid, next_id)] = new_rg2
        if pre_id >= 0:
            mtl_pre_next_id[pre_id] = (mtl_pre_next_id[pre_id][0], pid)
        if next_id >= 0:
            mtl_pre_next_id[next_id] = (pid, mtl_pre_next_id[next_id][1])
        mtl_pre_next_id[pid] = rg
        remove_max_var[pid] = rg_info
        if pre_id >= 0:
            pn = mtl_pre_next_id[pre_id]
            remove_max_var[pre_id] = self.find_local_two_max_variances(pn[0], pn[1], sum_acc, sqrsum_acc)
        if next_id >= 0:
            pn = mtl_pre_next_id[next_id]
            remove_max_var[next_id] = self.find_local_two_max_variances(pn[0], pn[1], sum_acc, sqrsum_acc)

    def move(
        self,
        remove_id: int,
        pieces: Dict[Tuple[int, int], List[Tuple[int, float]]],
        mtl_pre_next_id: Dict[int, Tuple[int, int]],
        remove_max_var: Dict[int, List[Tuple[int, float]]],
        sum_acc: List[float],
        sqrsum_acc: List[float],
        real_move: bool,
    ) -> Tuple[int, float]:
        rg = mtl_pre_next_id[remove_id]
        self.remove_point(remove_id, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc)
        add_id = -1
        id_pie = (-1, -1)
        min_err = float("inf")
        max_pieces, _ = self.find_two_max_pieces(pieces)
        if len(max_pieces) == 1:
            maxp = max_pieces[0]
            for t_add_id, _ in pieces[maxp]:
                self.add_point(t_add_id, maxp, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc)
                t_max_err, _ = self.compute_max_error(pieces)
                self.remove_point(t_add_id, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc)
                if t_max_err < min_err:
                    add_id = t_add_id
                    id_pie = maxp
                    min_err = t_max_err
        else:
            for maxp in max_pieces:
                if len(pieces[maxp]) == 0:
                    continue
                t_add_id = pieces[maxp][0][0]
                self.add_point(t_add_id, maxp, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc)
                t_max_err, _ = self.compute_max_error(pieces)
                if t_max_err < min_err:
                    add_id = t_add_id
                    id_pie = maxp
                    min_err = t_max_err
                self.remove_point(t_add_id, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc)
        self.add_point(add_id, id_pie, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc)
        if not real_move:
            self.remove_point(add_id, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc)
            self.add_point(remove_id, rg, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc)
        return add_id, min_err

    @staticmethod
    def gen_points(remove_max_var: Dict[int, List[Tuple[int, float]]]) -> List[int]:
        return sorted(list(remove_max_var.keys()))

    def choose_points_1dim(
        self,
        cur_col: List[CA],
        mtl_point_num: int,
        init_way: int = CLB_EVEN_INIT,
        adjust_way: int = CLB_ADJUST_MINVAR,
    ) -> Tuple[List[CA], float, int]:
        if mtl_point_num >= len(cur_col):
            return list(cur_col), 0.0, 0
        if init_way == CLB_EVEN_INIT:
            cur_mtl_ca = self.init_points_even(cur_col, mtl_point_num)
        elif init_way == CLB_RANDOM_INIT:
            cur_mtl_ca = self.init_points_random(cur_col, mtl_point_num)
        else:
            cur_mtl_ca = self.init_points_max_variance(cur_col, mtl_point_num)
        cur_mtl = [v.id for v in cur_mtl_ca]
        mtl_pre_next_id: Dict[int, Tuple[int, int]] = {}
        mtl_pre_next_id[cur_mtl[0]] = (-1, cur_mtl[1] if mtl_point_num > 1 else -1)
        if mtl_point_num > 1:
            mtl_pre_next_id[cur_mtl[-1]] = (cur_mtl[-2], -1)
        for i in range(1, mtl_point_num - 1):
            mtl_pre_next_id[cur_mtl[i]] = (cur_mtl[i - 1], cur_mtl[i + 1])
        sum_acc, sqrsum_acc = self.compute_sums(cur_col)
        pieces: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
        pieces[(-1, cur_mtl[0])] = self.find_local_two_max_variances(-1, cur_mtl[0], sum_acc, sqrsum_acc)
        for i in range(1, mtl_point_num):
            pid = cur_mtl[i]
            pre_id = cur_mtl[i - 1]
            pieces[(pre_id, pid)] = self.find_local_two_max_variances(pre_id, pid, sum_acc, sqrsum_acc)
        pieces[(cur_mtl[-1], -1)] = self.find_local_two_max_variances(cur_mtl[-1], -1, sum_acc, sqrsum_acc)
        remove_max_var: Dict[int, List[Tuple[int, float]]] = {}
        for pid in cur_mtl:
            pn = mtl_pre_next_id[pid]
            remove_max_var[pid] = self.find_local_two_max_variances(pn[0], pn[1], sum_acc, sqrsum_acc)
        cur_err, _ = self.compute_max_error(pieces)
        force_mtl_points = {cur_mtl[-1]}
        iter_num = 0
        for iter_i in range(self.par.climb_max_iter):
            max_pieces, _ = self.find_two_max_pieces(pieces)
            move_candidate: Set[int] = set()
            for p in max_pieces:
                move_candidate.add(p[0])
                move_candidate.add(p[1])
            move_candidate |= force_mtl_points
            if adjust_way == CLB_ADJUST_MINVAR:
                remove_pid = self.find_remove_point(remove_max_var, move_candidate)
                move_candidate.add(remove_pid)
            move_candidate.discard(-1)
            move_candidate -= force_mtl_points
            min_err = (-1, float("inf"))
            min_id = -1
            for try_id in move_candidate:
                try_err = self.move(try_id, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc, False)
                if try_err[1] < min_err[1]:
                    min_err = try_err
                    min_id = try_id
            if double_less(min_err[1], cur_err) or (double_equal(min_err[1], cur_err) and min_err[0] != min_id):
                _, cur_err = self.move(min_id, pieces, mtl_pre_next_id, remove_max_var, sum_acc, sqrsum_acc, True)
                iter_num = iter_i + 1
            else:
                break
        final_mtl = self.gen_points(remove_max_var)
        o_mtl_points = [cur_col[pos] for pos in final_mtl]
        return o_mtl_points, cur_err, iter_num
