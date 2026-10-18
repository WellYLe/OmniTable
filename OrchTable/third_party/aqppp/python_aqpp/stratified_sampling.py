from __future__ import annotations

"""
分层采样估计模块。

输入每条样本的抽样概率 prob，使用 Horvitz-Thompson 风格加权（值 / prob）
估计 SUM，并给出对应置信区间。
"""

import math
from typing import List, Tuple

from .common_content import Condition, double_greater, double_less


class StratifiedSampling:
    def __init__(self, ci_index: float) -> None:
        self.ci_index = ci_index

    def sampling_for_sum_query(self, sample: List[List[float]], prob: List[float], demands: List[Condition]) -> Tuple[float, float]:
        row_num = len(sample[0])
        sum_val = 0.0
        sum2 = 0.0
        for rowi in range(row_num):
            flag = True
            for i in range(len(demands)):
                if double_less(sample[i + 1][rowi], demands[i].lb) or double_greater(sample[i + 1][rowi], demands[i].ub):
                    flag = False
                    break
            if not flag:
                continue
            data = sample[0][rowi] / prob[rowi]
            sum_val += data
            sum2 += data * data
        variance = sum2 / row_num - (sum_val / row_num) * (sum_val / row_num)
        ci = self.ci_index * math.sqrt(max(variance, 0.0) / row_num)
        return sum_val / row_num, ci
