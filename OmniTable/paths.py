"""Repository-local paths used by OmniTable scripts and integrations."""

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PACKAGE_ROOT / "data"
TQABENCH_ROOT = DATA_ROOT / "TQA-Bench"
LONGTABLEBENCH_ROOT = DATA_ROOT / "LongTableBench"
WIKITQ_ROOT = DATA_ROOT / "ReAcTable" / "dataset" / "WikiTableQuestions"
WIKITQ4K_ROOT = DATA_ROOT / "AixelAsk" / "dataset" / "WikiTQ-4k"
TPCH_ROOT = DATA_ROOT / "TPCH2GB"
TPCH_DB = TPCH_ROOT / "tpch2g.db"


def as_path(value):
    """Return a normalized Path while preserving user-provided overrides."""
    return Path(value).expanduser().resolve()
