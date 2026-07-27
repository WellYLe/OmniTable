from __future__ import annotations

"""
预计算模块。

职责：
1) 将原始表数据按物化点映射到多维立方体单元；
2) 计算各单元聚合值；
3) 构造前缀和立方体，支持后续 inclusion-exclusion 快速查询补偿。
"""

import bisect
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .common_content import CA, DistId, MTL_STRU, double_greater, double_leq
from .tool import Tool


@dataclass
class _Par:
    db_name: str
    table_name: str
    aggregate_name: str
    condition_names: List[str]


class Precompute:
    def __init__(self, db_name: str, table_name: str, agg_name: str, condition_names: List[str]) -> None:
        self.par = _Par(db_name=db_name, table_name=table_name, aggregate_name=agg_name, condition_names=condition_names)

    def get_prefix_sum_cube(self, mtl_points: List[List[CA]], mtl_data: MTL_STRU) -> Tuple[MTL_STRU, float]:
        start = time.time()
        size_of_dimension = [len(v) for v in mtl_points]
        o_mtl_res = dict(mtl_data)
        dim = len(size_of_dimension)
        cur_ind = [0] * dim
        for i in range(dim - 1, -1, -1):
            self.compute_sum_cube(0, i, size_of_dimension, cur_ind, o_mtl_res)
        return o_mtl_res, time.time() - start

    def my_lower_bound(self, cur_col: List[CA], key: CA) -> int:
        values = [v.condition_value for v in cur_col]
        return bisect.bisect_left(values, key.condition_value)

    def compute_data_cube_from_table(
        self,
        mtl_points: List[List[CA]],
        table: List[List[float]],
    ) -> Tuple[MTL_STRU, float]:
        start_time = time.time()
        condition_dim = len(self.par.condition_names)
        cube_sizes = [len(v) for v in mtl_points]
        total_cube_size = 1
        for s in cube_sizes:
            total_cube_size *= s
        cube = [0.0] * total_cube_size
        for ri in range(len(table[0])):
            acc_data = table[0][ri]
            pos = [0] * condition_dim
            for ci in range(1, condition_dim + 1):
                cur_ca = CA(condition_value=table[ci][ri])
                pos[ci - 1] = self.my_lower_bound(mtl_points[ci - 1], cur_ca)
            idx = Tool.map_multidim_to_1dim(pos, cube_sizes)
            if idx >= 0:
                cube[idx] += acc_data
        o_mtl_data: MTL_STRU = {}
        for idx, val in enumerate(cube):
            if double_greater(val, 0):
                ind = Tool.map_1dim_to_multidim(idx, cube_sizes)
                o_mtl_data[tuple(ind)] = val
        return o_mtl_data, time.time() - start_time

    def compute_sum_cube(self, a: int, b: int, size_of_dimension: List[int], cur_ind: List[int], o_mtl_res: MTL_STRU) -> None:
        if a == len(size_of_dimension):
            key = tuple(cur_ind)
            if key not in o_mtl_res:
                o_mtl_res[key] = 0.0
            pre_ind = list(cur_ind)
            pre_ind[b] -= 1
            if pre_ind[b] >= 0:
                o_mtl_res[key] += o_mtl_res.get(tuple(pre_ind), 0.0)
            return
        for i in range(size_of_dimension[a]):
            cur_ind[a] = i
            self.compute_sum_cube(a + 1, b, size_of_dimension, cur_ind, o_mtl_res)
