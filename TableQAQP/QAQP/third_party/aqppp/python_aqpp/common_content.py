from __future__ import annotations

"""
公共内容模块：
1) 定义全局配置 Settings；
2) 定义查询条件、候选分割点、采样分组等核心数据结构；
3) 提供浮点比较工具，统一容差语义，避免边界判断不一致。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# 浮点比较容差阈值：用于替代直接 == 比较，降低浮点误差导致的边界抖动。
DB_EQUAL_THRESHOLD = 1e-10

# Materialization 结果结构：
# key: 多维索引（每个维度一个下标）
# value: 对应单元格的聚合值（如 sum）
MTL_STRU = Dict[Tuple[int, ...], float]

# 分布标识结构：列表中的每个元素对应一组“类别->编号”的映射。
# 该类型在分组/离散化相关逻辑中用于统一表示维度编码。
DistId = List[Dict[str, int]]


@dataclass
class Settings:
    """全局运行参数集合。

    覆盖数据源、采样率、置信区间参数、物化点预算、优化迭代次数等。
    大多数算法模块会从这里读取统一配置，避免硬编码散落。
    """

    # 数据源配置
    DB_NAME: str = "skew_s100_z2.dbo"# 数据库名称
    TABLE_NAME: str = "lineitem"# 表名称
    SAMPLE_NAME: str = "sample"# 样本表名称
    SUB_SAMPLE_NAME: str = "sub_sample"# 子样本表名称
    CREATE_DB_SAMPLES: bool = True# 是否创建样本表

    # 采样配置
    SAMPLE_RATE: float = 0.0005# 样本抽样率
    SUB_SAMPLE_RATE: float = 0.1# 子样本抽样率，子样本的作用是快速估计误差上界

    # 查询配置（被聚合列 + 条件列）
    AGGREGATE_NAME: str = "L_EXTENDEDPRICE"# 聚合列名称
    CONDITION_NAMES: List[str] = field(default_factory=lambda: ["L_ORDERKEY", "L_SUPPKEY"])# 条件列名称
    GROUPBY_LEN: int = 0

    # 统计/误差控制参数
    CI_INDEX: float = 1.96# 置信区间索引（如 1.96 对应 95% 置信区间）
    SAMPLE_ROW_NUM: int = -1# 样本行数（-1 表示未指定，会在运行时动态计算）

    # 点选择与预算配置
    NF_MAX_ITER: int = 1000# 最大迭代次数
    ALL_MTL_POINTS: int = 50000# 总物化点预算
    EP_PIECE_NUM: int = 20  # 误差分段数
    INIT_DISTINCT_EVEN: bool = False# 是否均匀初始化不同值点

    # 随机种子
    RAND_SEED: int | None = None  # 随机种子：None 表示每次运行时随机生成，确保实验可重复性由外部控制


@dataclass
class Condition:
    """单个维度的过滤条件。

    lb/ub: 连续值边界
    lb_id/ub_id: 对应在物化点数组中的下标边界（用于立方体索引与补偿计算）
    """

    lb: float = 0.0
    ub: float = 0.0
    lb_id: int = 0
    ub_id: int = 0


@dataclass
class CA:
    """候选分割点（Candidate）及其统计量。

    condition_value: 该点在条件轴上的值
    sum/sqrsum/count: 该点相关样本的聚合统计，供方差与误差估计使用
    id: 点编号（在某些算法中用于追踪与映射）
    """

    condition_value: float = 0.0
    sum: float = 0.0
    sqrsum: float = 0.0
    count: int = 0
    id: int = 0


@dataclass
class Group:
    """样本分组容器。

    sample: 主样本（通常用于最终估计）
    small_sample: 小样本（通常用于快速搜索最优区间/点）
    sample_rate/small_sample_rate: 对应抽样率
    """

    sample: List[List[float]]
    small_sample: List[List[float]]
    sample_rate: float
    small_sample_rate: float


def ca_compare(a: CA, b: CA) -> bool:
    """比较两个候选点的条件值大小（a < b）。

    使用统一浮点比较函数，避免直接比较导致边界不稳定。
    """
    return double_less(a.condition_value, b.condition_value)


def double_equal(a: float, b: float) -> bool:
    """近似相等：|a-b| <= 阈值。"""
    return abs(a - b) <= DB_EQUAL_THRESHOLD


def double_leq(a: float, b: float) -> bool:
    """近似小于等于：a <= b + eps。"""
    return a - b <= DB_EQUAL_THRESHOLD


def double_geq(a: float, b: float) -> bool:
    """近似大于等于：a >= b - eps。"""
    return a - b >= -DB_EQUAL_THRESHOLD


def double_greater(a: float, b: float) -> bool:
    """严格大于（带容差）：a > b + eps。"""
    return a - b > DB_EQUAL_THRESHOLD


def double_less(a: float, b: float) -> bool:
    """严格小于（带容差）：a < b - eps。"""
    return a - b < -DB_EQUAL_THRESHOLD
