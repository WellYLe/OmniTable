from __future__ import annotations

"""
配置读取模块。

读取简单的 key=value 文本配置文件，解析为内存字典结构，
用于实验参数或运行时选项的轻量管理。
"""

from dataclasses import dataclass, field
from typing import Dict

from .tool import Tool


@dataclass
class Configuration:
    conf: Dict[str, str] = field(default_factory=dict)

    @staticmethod
    def read_config(fname: str) -> "Configuration":
        conf = Configuration()
        with open(fname, "r", encoding="utf-8") as infile:
            for raw in infile:
                line = raw.strip()
                if not line:
                    continue
                split_result = Tool.split(line, "=")
                if len(split_result) >= 2:
                    conf.conf[split_result[0]] = split_result[1]
        return conf
