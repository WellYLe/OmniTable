from __future__ import annotations

"""
Bootstrap 估计模块。

对给定查询条件下的统计量（sum/count/avg/variance/percentile）进行重采样，
通过经验分布构建置信区间，支持差分条件（当前条件减前置条件）的估计。
"""

import random
from typing import List

from .common_content import Condition, double_greater, double_less
from .tool import Tool


class Bootstrap:
    @staticmethod
    def stat_interface(data: List[float], cpt_fun: str, percentile: float = 0.5) -> float:
        if cpt_fun == "sum":
            return Tool.get_sum(data)
        if cpt_fun == "count":
            return float(len(data))
        if cpt_fun == "avg":
            return Tool.get_avg(data)
        if cpt_fun == "variance":
            return Tool.get_var(data)
        if cpt_fun == "percentile":
            return Tool.get_percentile(data, percentile)
        return -1.0

    @staticmethod
    def filter_data(org_data: List[List[float]], query_cond: List[Condition]) -> List[float]:
        odata: List[float] = []
        for ri in range(len(org_data[0])):
            meet = True
            for ci in range(len(query_cond)):
                if double_less(org_data[ci + 1][ri], query_cond[ci].lb) or double_greater(org_data[ci + 1][ri], query_cond[ci].ub):
                    meet = False
                    break
            if meet:
                odata.append(org_data[0][ri])
        return odata

    @staticmethod
    def estimate_condition(sample: List[List[float]], query_condition: List[List[Condition]], est_fun: str) -> float:
        spl_est = Bootstrap.stat_interface(Bootstrap.filter_data(sample, query_condition[0]), est_fun)
        pre_est = 0.0
        if len(query_condition) == 2:
            pre_est = Bootstrap.stat_interface(Bootstrap.filter_data(sample, query_condition[1]), est_fun)
        return spl_est - pre_est

    @staticmethod
    def bootstrap_estimator(
        sample: List[List[float]],
        sample_rate: float,
        query_condition: List[List[Condition]],
        est_fun: str,
        resample_num: int,
        ci_level: float,
        rand_seed: int,
    ) -> List[float]:
        est_value = Bootstrap.estimate_condition(sample, query_condition, est_fun)
        rand_gen = random.Random(rand_seed)
        diff: List[float] = []
        length = len(sample[0])
        for _ in range(resample_num):
            re_sample = [[0.0] * length for _ in range(len(sample))]
            for i in range(length):
                po = rand_gen.randrange(0, length)
                for ci in range(len(sample)):
                    re_sample[ci][i] = sample[ci][po]
            re_est_value = Bootstrap.estimate_condition(re_sample, query_condition, est_fun)
            diff.append(re_est_value - est_value)
        diff.sort()
        left_per = (1.0 - ci_level) / 2.0
        right_per = 1.0 - left_per
        ci_left = -Tool.get_percentile(diff, right_per)
        ci_right = -Tool.get_percentile(diff, left_per)
        res = [est_value, ci_left, ci_right]
        if est_fun in ("sum", "count"):
            res = [v / sample_rate for v in res]
        return res
