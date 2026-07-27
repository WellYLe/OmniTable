from __future__ import annotations

"""
工具函数模块。

提供数学统计、向量运算、分组采样、以及多维索引与一维索引互转等通用能力，
供预计算、采样和 AQP 估计等模块复用。
"""

import math
import os
import random
from typing import Dict, List, Tuple

from .common_content import CA, Condition, Group, double_equal, double_greater, double_less


class Tool:
    @staticmethod#这里用静态函数的作用是：不需要创建类的实例，直接调用函数，比如Tool.split("a,b,c", ",")
    def split(s: str, delim: str) -> List[str]:
        return s.split(delim)

    @staticmethod
    def mk_dir_recursively(dirpath: str) -> None:
        """递归创建目录，目录已存在时不报错。"""
        os.makedirs(dirpath, exist_ok=True)

    @staticmethod
    def compute_covariance(x: List[float], y: List[float]) -> float:
        """计算协方差风格统计量。

        实现采用双层循环累积 (xi-ex)*(yi-ey)，再按长度归一化。
        这是该项目内部使用的定义，不是常见的一一配对样本协方差公式。
        """
        ex = Tool.get_avg(x)
        ey = Tool.get_avg(y)
        cov = 0.0
        for xi in x:
            for yi in y:
                cov += (xi - ex) * (yi - ey)
        cov /= max(len(x), 1)
        cov /= max(len(y), 1)
        return cov

    @staticmethod
    def compute_correlation(x: List[float], y: List[float]) -> float:
        """计算相关性系数近似值。

        若某一侧标准差为 0，返回极小哨兵值表示“不可比较/无意义相关性”。
        """
        a = Tool.compute_covariance(x, y)
        sx = math.sqrt(Tool.get_var(x))
        sy = math.sqrt(Tool.get_var(y))
        if double_equal(sx, 0) or double_equal(sy, 0):
            return -10000000000.0
        return (a / sx) / sy

    @staticmethod
    def get_sum(data: List[float]) -> float:
        """求和。"""
        return sum(data)

    @staticmethod
    def multpily(vec: List[float], t: float) -> List[float]:
        """向量数乘，返回新向量。"""
        return [v * t for v in vec]

    @staticmethod
    def add_vec(o_vec1: List[float], vec2: List[float]) -> None:
        """向量按位相加，结果原地写回 o_vec1。"""
        for i in range(len(o_vec1)):
            o_vec1[i] += vec2[i]

    @staticmethod
    def add_scalar(o_vec: List[float], t: float) -> None:
        """向量每个元素加同一标量，原地修改。"""
        for i in range(len(o_vec)):
            o_vec[i] += t

    @staticmethod
    def get_avg(data: List[float]) -> float:
        """均值；空列表时分母保护为 1，返回 0。"""
        return Tool.get_sum(data) / max(len(data), 1)

    @staticmethod
    def get_var(data: List[float]) -> float:
        """方差（总体方差形式，除以 n）。"""
        if len(data) == 0:
            return 0.0
        ex = Tool.get_avg(data)
        return sum((v - ex) * (v - ex) for v in data) / len(data)

    @staticmethod
    def get_percentile(data: List[float], percent: float) -> float:
        """计算分位数（线性插值）。

        percent 通常在 [0,1]；实现会先排序，再在相邻点之间插值。
        """
        if len(data) == 0:
            return 0.0
        data_sort = sorted(data)
        pos = (len(data_sort) - 1) * percent
        kint = int(pos)
        kper = pos - kint
        if kint == len(data_sort) - 1:
            return data_sort[kint]
        return data_sort[kint] + kper * (data_sort[kint + 1] - data_sort[kint])

    @staticmethod
    def map_multidim_to_1dim(pos: List[int], dim_sizes: List[int]) -> int:
        """多维坐标转一维线性下标（行主序风格）。

        若维度数不匹配或任一坐标越界，返回 -1。
        """
        if len(pos) != len(dim_sizes):
            return -1
        cur_size = 1
        for i in range(len(pos)):
            if pos[i] >= dim_sizes[i]:
                return -1
            cur_size *= dim_sizes[i]
        one_dim_id = 0
        for i in range(len(pos)):
            cur_size //= dim_sizes[i]
            one_dim_id += pos[i] * cur_size
        return one_dim_id

    @staticmethod
    def map_1dim_to_multidim(idx: int, dim_sizes: List[int]) -> List[int]:
        """一维线性下标反解为多维坐标。

        若反解后某维越界，返回空列表。
        """
        td = idx
        dim = len(dim_sizes)
        o_pos = [0] * dim
        cur_size = 1
        for d in dim_sizes:
            cur_size *= d
        for i in range(dim):
            cur_size //= dim_sizes[i]
            o_pos[i] = td // cur_size
            td -= o_pos[i] * cur_size
            if o_pos[i] >= dim_sizes[i]:
                return []
        return o_pos

    @staticmethod
    def trans_sample(sample: List[List[float]], max_points_per_dim: int = 0) -> List[List[CA]]:
        """将原始样本转换为按维度聚合后的 CA 序列。

        输入 sample 约定：
        - sample[0] 为聚合值列
        - sample[1:] 为各条件维度列

        输出为每个条件维度一个 CA 列表：
        - 先按 condition_value 排序
        - 再将相同 condition_value 合并，累计 sum/sqrsum/count
        - 若 distinct 点数超过上限，等频降采样到上限数量

        max_points_per_dim: 每维物化点上限。0 表示自动（min(sqrt(N), 200)）。
        """
        row_num = len(sample[0]) if sample else 0
        if max_points_per_dim <= 0:
            max_points_per_dim = min(int(math.sqrt(row_num)), 200) if row_num > 0 else 50

        temp_casample: List[List[CA]] = [[] for _ in range(len(sample) - 1)]
        for ci in range(1, len(sample)):
            cur_col = []
            for ri in range(len(sample[ci])):
                cur_col.append(
                    CA(
                        condition_value=sample[ci][ri],
                        sum=sample[0][ri],
                        sqrsum=sample[0][ri] * sample[0][ri],
                    )
                )
            temp_casample[ci - 1] = cur_col
        o_casample: List[List[CA]] = [[] for _ in range(len(sample) - 1)]
        for ci in range(len(temp_casample)):
            temp_sorted = sorted(temp_casample[ci], key=lambda x: x.condition_value)
            cur: List[CA] = []
            first = temp_sorted[0]
            cur.append(CA(first.condition_value, first.sum, first.sqrsum, 1, 0))
            for ri in range(1, len(temp_sorted)):
                if double_greater(temp_sorted[ri].condition_value, cur[-1].condition_value):
                    ca = temp_sorted[ri]
                    cur.append(CA(ca.condition_value, ca.sum, ca.sqrsum, 1, len(cur)))
                else:
                    cur[-1].sum += temp_sorted[ri].sum
                    cur[-1].sqrsum += temp_sorted[ri].sqrsum
                    cur[-1].count += 1

            if len(cur) > max_points_per_dim:
                cur = Tool._downsample_points(cur, max_points_per_dim)

            o_casample[ci] = cur
        return o_casample

    @staticmethod
    def _downsample_points(points: List[CA], target_n: int) -> List[CA]:
        """等频降采样：保留首尾点，中间按等间距选取。"""
        n = len(points)
        if n <= target_n:
            return points
        indices = set()
        indices.add(0)
        indices.add(n - 1)
        for i in range(1, target_n - 1):
            idx = int(i * (n - 1) / (target_n - 1))
            indices.add(idx)
        sorted_indices = sorted(indices)
        result = []
        prev_idx = -1
        for i, idx in enumerate(sorted_indices):
            ca = CA(
                condition_value=points[idx].condition_value,
                sum=0.0,
                sqrsum=0.0,
                count=0,
                id=i,
            )
            start = prev_idx + 1 if prev_idx >= 0 else 0
            for j in range(start, idx + 1):
                ca.sum += points[j].sum
                ca.sqrsum += points[j].sqrsum
                ca.count += points[j].count
            prev_idx = idx
            result.append(ca)
        if prev_idx < n - 1:
            for j in range(prev_idx + 1, n):
                result[-1].sum += points[j].sum
                result[-1].sqrsum += points[j].sqrsum
                result[-1].count += points[j].count
        return result

    @staticmethod
    def read_queries_from_file(query_file_full_name: str, query_dim: int) -> List[List[Condition]]:
        """从文本文件读取查询条件。

        文件按数字顺序存放 lb/ub：每 2*query_dim 个数字组成一条查询。
        返回二维列表，外层是查询，内层是各维 Condition。
        """
        values: List[float] = []
        with open(query_file_full_name, "r", encoding="utf-8") as infile:
            for line in infile:
                for tok in line.strip().split():
                    values.append(float(tok))
        out: List[List[Condition]] = []
        for i, v in enumerate(values):
            if i % (2 * query_dim) == 0:
                out.append([Condition() for _ in range(query_dim)])
            if i % 2 == 0:
                out[-1][(i % (2 * query_dim)) // 2].lb = v
            else:
                out[-1][(i % (2 * query_dim)) // 2].ub = v
        return out

    @staticmethod
    def save_query_file(query_file_full_name: str, user_queries: List[List[Condition]]) -> None:
        """将查询条件写回文件，格式与 read_queries_from_file 对应。"""
        with open(query_file_full_name, "w", encoding="utf-8") as query_file:
            for q in user_queries:
                line = "\t".join(f"{cond.lb}\t{cond.ub}" for cond in q)
                query_file.write(line + "\n")

    @staticmethod
    def estimate_selectively(sample: List[List[float]], demands: List[Condition]) -> Tuple[int, float]:
        """估计查询选择率。

        返回：
        - 命中行数 counter
        - 命中比例 counter / row_num
        """
        row_num = len(sample[0])
        counter = 0
        for rowi in range(row_num):
            meet = True
            for i in range(len(demands)):
                if double_less(sample[i + 1][rowi], demands[i].lb) or double_greater(sample[i + 1][rowi], demands[i].ub):
                    meet = False
                    break
            if meet:
                counter += 1
        return counter, counter / max(row_num, 1)

    @staticmethod
    def not_all_group_has(demands: List[Condition], groups: Dict[Tuple[int, ...], Group]) -> bool:
        """检查是否存在“某个组完全无命中行”。

        返回 True 表示至少一个组对当前查询没有任何覆盖，
        这类查询通常不适合用于需要全组可估计的实验设置。
        """
        for gp in groups.values():
            sample = gp.sample
            row_num = len(sample[0])
            counter = 0
            for rowi in range(row_num):
                meet = True
                for i in range(len(demands)):
                    if sample[i + 1][rowi] < demands[i].lb or sample[i + 1][rowi] > demands[i].ub:
                        meet = False
                        break
                if meet:
                    counter += 1
            if counter == 0:
                return True
        return False

    @staticmethod
    def not_group(demands: List[Condition], groups: Dict[Tuple[int, ...], Group]) -> bool:
        """判断查询尾部维度是否能映射到现有 group 键。

        约束逻辑：用于映射 group 的维度必须是点查询（lb==ub），
        并且其离散取整后键值需要存在于 groups。
        """
        gp_len = len(next(iter(groups.keys())))
        idx: List[int] = []
        for i in range(len(demands) - gp_len, len(demands)):
            if not double_equal(demands[i].lb, demands[i].ub):
                return True
            idx.append(round(demands[i].lb))
        return tuple(idx) not in groups

    @staticmethod
    def gen_user_queries(
        sample: List[List[float]],
        casample: List[List[CA]],
        seed: int,
        query_num: int,
        query_selectively_range: Tuple[float, float],
        groups: Dict[Tuple[int, ...], Group],
    ) -> List[List[Condition]]:
        """随机生成用户查询条件集合。

        生成步骤：
        1) 每个维度随机抽两个候选点，构造 [lb, ub] 区间；
        2) 过滤选择率不在目标区间的查询；
        3) 若启用分组约束，要求查询可映射到现有 group 且各组都有命中；
        4) 直到收集到 query_num 条或达到尝试上限。
        """
        rand_gen = random.Random(seed)
        min_sel, max_sel = query_selectively_range
        dim = len(casample)
        out: List[List[Condition]] = []
        query_id = 0
        for _ in range(1000):
            for _ in range(query_num):
                if query_id >= query_num:
                    return out
                cur_query = [Condition() for _ in range(dim)]
                for cond in range(dim):
                    cur_len = len(casample[cond])
                    id1 = rand_gen.randrange(0, cur_len)
                    id2 = rand_gen.randrange(0, cur_len)
                    lbid, ubid = min(id1, id2), max(id1, id2)
                    cur_query[cond].lb = casample[cond][lbid].condition_value
                    cur_query[cond].ub = casample[cond][ubid].condition_value
                _, sel = Tool.estimate_selectively(sample, cur_query)
                if sel < min_sel or sel > max_sel:
                    continue
                if len(groups) > 0 and (Tool.not_group(cur_query, groups) or Tool.not_all_group_has(cur_query, groups)):
                    continue
                out.append(cur_query)
                query_id += 1
        return out
