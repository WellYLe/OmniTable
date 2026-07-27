from __future__ import annotations

"""
基础采样估计模块（非分层）。

给定样本与过滤条件，直接估计 SUM，并基于样本方差计算近似置信区间。
当 AQP 混合策略无法使用时，可作为回退方案。
"""

import math
from typing import List, Tuple

from .common_content import Condition, double_greater, double_less


class Sampling:
    def __init__(self, sample_rate: float, ci_index: float) -> None:
        self.sample_rate = sample_rate
        self.ci_index = ci_index

    def sampling_for_sum_query(self, sample: List[List[float]], demands: List[Condition]) -> Tuple[float, float]:# 基于样本抽样估计 SUM 查询结果
        """
        基于样本抽样估计 SUM 查询结果，并计算近似置信区间。

        参数:
        - sample: 输入样本，第一列是被聚合列，后续列是条件列。
        - demands: 过滤条件列表，每个条件包含 lb/ub 表示范围。

        返回:
        - (sum_est, ci)：估计的 SUM 值与置信区间（ci_index 倍标准差）。
        """
        row_num = len(sample[0])# 样本行数
        sum_val = 0.0# 估计的 SUM 值
        sum2 = 0.0# 估计的 SUM^2 值
        for rowi in range(row_num):
            flag = True
            for i in range(len(demands)):
                if double_less(sample[i + 1][rowi], demands[i].lb) or double_greater(sample[i + 1][rowi], demands[i].ub):
                    flag = False
                    break
            if not flag:
                continue
            sum_val += sample[0][rowi]
            sum2 += sample[0][rowi] * sample[0][rowi]
        variance = sum2 / row_num - (sum_val / row_num) * (sum_val / row_num)
        ci = self.ci_index * math.sqrt(max(variance, 0.0) / row_num) * row_num / self.sample_rate
        return sum_val / self.sample_rate, ci
