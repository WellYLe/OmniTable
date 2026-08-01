"""
Benchmark-aware prompt dispatcher.

Automatically selects the correct DEMO/QUERY prompts based on the benchmark
being evaluated (tqa, longtablebench, databench).
"""

# ── TQA-Bench (default / original) ──────────────────────────────────────────
from .reasoner_prompt import (
    DEMO_REASONER as DEMO_REASONER_TQA,
    DEMO_MODIFY_REASONER as DEMO_MODIFY_REASONER_TQA,
)
from .executor_prompt import DEMO_EXECUTOR as DEMO_EXECUTOR_TQA

# ── LongTableBench ───────────────────────────────────────────────────────────
from .reasoner_prompt_longtablebench import (
    DEMO_REASONER_LTB,
    DEMO_MODIFY_REASONER_LTB,
)
from .executor_prompt_longtablebench import DEMO_EXECUTOR_LTB

# ── DataBench ────────────────────────────────────────────────────────────────
from .reasoner_prompt_databench import (
    DEMO_REASONER_DB,
    DEMO_MODIFY_REASONER_DB,
)
from .executor_prompt_databench import DEMO_EXECUTOR_DB

# ── WikiTQ ──────────────────────────────────────────────────────────────────
from .reasoner_prompt_wikitq import (
    DEMO_REASONER_WIKITQ,
    DEMO_MODIFY_REASONER_WIKITQ,
)
from .executor_prompt_wikitq import DEMO_EXECUTOR_WIKITQ

# ── Query templates (shared across all benchmarks) ──────────────────────────
from .reasoner_prompt import QUERY_REASONER, QUERY_MODIFY_REASONER
from .executor_prompt import (
    QUERY_EXECUTOR, QUERY_REACT_EXECUTOR, QUERY_SQL, QUERY_CODE,
)


_REGISTRY = {
    'tqa': {
        'demo_reasoner': DEMO_REASONER_TQA,
        'demo_modify_reasoner': DEMO_MODIFY_REASONER_TQA,
        'demo_executor': DEMO_EXECUTOR_TQA,
    },
    'longtablebench': {
        'demo_reasoner': DEMO_REASONER_LTB,
        'demo_modify_reasoner': DEMO_MODIFY_REASONER_LTB,
        'demo_executor': DEMO_EXECUTOR_LTB,
    },
    'databench': {
        'demo_reasoner': DEMO_REASONER_DB,
        'demo_modify_reasoner': DEMO_MODIFY_REASONER_DB,
        'demo_executor': DEMO_EXECUTOR_DB,
    },
    'wikitq': {
        'demo_reasoner': DEMO_REASONER_WIKITQ,
        'demo_modify_reasoner': DEMO_MODIFY_REASONER_WIKITQ,
        'demo_executor': DEMO_EXECUTOR_WIKITQ,
    },
}


def get_prompts(benchmark: str) -> dict:
    """
    Return the prompt dict for the given benchmark.

    Keys: demo_reasoner, demo_modify_reasoner, demo_executor
    Falls back to TQA prompts for unknown benchmarks.
    """
    key = benchmark.lower().strip() if benchmark else 'tqa'
    # Normalize common aliases
    if key in ('ltb', 'longtable', 'longtablebench'):
        key = 'longtablebench'
    elif key in ('db', 'databench'):
        key = 'databench'
    elif key in ('tqa', 'tqabench', 'tqa-bench'):
        key = 'tqa'
    elif key in ('wikitq', 'wiki_tq', 'wikitablequestions', 'wikitq4k', 'wiki_tq_4k', 'wikitablequestions4k'):
        key = 'wikitq'
    return _REGISTRY.get(key, _REGISTRY['tqa'])
