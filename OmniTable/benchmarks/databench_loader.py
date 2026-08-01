"""
DataBench loader for OmniTable.

Loads QA pairs from the cardiffnlp/databench HuggingFace dataset and
converts the associated Parquet tables to temporary SQLite databases
compatible with OmniTable's process() interface.

Prerequisites:
    pip install datasets huggingface_hub pandas

Usage example:
    tasks = load_databench_tasks(
        split='semeval_dev',
        limit=50,
        use_sample=False,
    )
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import sqlite3
import tempfile
from typing import Optional

import pandas as pd


def _sqlite_column_key(column) -> str:
    """SQLite treats identifiers as case-insensitive for duplicate checks."""
    return str(column).strip().casefold()


def _dedupe_columns(columns) -> list:
    """Make column names unique for SQLite while preserving first occurrences."""
    seen_counts = {}
    used_keys = set()
    new_cols = []
    for col in columns:
        base = str(col) if str(col).strip() else 'column'
        base_key = _sqlite_column_key(base)
        count = seen_counts.get(base_key, 0) + 1
        candidate = base if count == 1 else f'{base}__{count}'

        while _sqlite_column_key(candidate) in used_keys:
            count += 1
            candidate = f'{base}__{count}'

        seen_counts[base_key] = count
        used_keys.add(_sqlite_column_key(candidate))
        new_cols.append(candidate)
    return new_cols


_SPLITS = {
    'train':       ('qa',       'train'),
    'semeval_train': ('semeval', 'train'),
    'semeval_dev':   ('semeval', 'dev'),
    'semeval_test':  ('semeval', 'test'),
}

_HF_REPO = 'cardiffnlp/databench'


def _parquet_to_sqlite(df: pd.DataFrame, tmp_dir: str) -> str:
    """
    Write a DataFrame into a fresh SQLite database.
    The table is named 'data' and a view 'w' aliases it for NL2SQL compatibility.
    Returns the path to the .db file.
    """
    db_fd, db_path = tempfile.mkstemp(suffix='.db', dir=tmp_dir)
    os.close(db_fd)
    # Convert object columns containing lists/bytes to strings to avoid BLOB serialization
    df = df.copy()
    df.columns = _dedupe_columns(df.columns)
    def _safe_stringify(x):
        if isinstance(x, bytes):
            try:
                decoded = x.decode('utf-8')
                if decoded.isprintable() or '\n' in decoded or '\t' in decoded:
                    return decoded
            except (UnicodeDecodeError, ValueError):
                pass
            return None
        elif hasattr(x, 'dtype') and hasattr(x, 'tolist'):
            # numpy array
            return str(x.tolist())
        elif isinstance(x, (list, dict)):
            return str(x)
        return x

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(_safe_stringify)
    conn = sqlite3.connect(db_path)
    df.to_sql('data', conn, if_exists='replace', index=False)
    conn.execute('CREATE VIEW w AS SELECT * FROM data')
    conn.commit()
    conn.close()
    return db_path


def _infer_answer_type(answer_raw) -> str:
    """Infer answer_type from the raw answer value."""
    if answer_raw is None:
        return 'free_form'
    s = str(answer_raw).strip()
    # Python-style list (e.g. "['a', 'b']")
    if s.startswith('['):
        return 'list'
    # Bool
    if s.lower() in ('true', 'false'):
        return 'bool'
    # Number
    try:
        float(s.replace(',', ''))
        return 'number'
    except ValueError:
        pass
    return 'free_form'


def load_databench_tasks(
    split: str = 'semeval_dev',
    limit: Optional[int] = None,
    use_sample: bool = False,
    tmp_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> list:
    """
    Load DataBench questions as OmniTable-compatible task dicts.

    Args:
        split:      One of 'train', 'semeval_train', 'semeval_dev', 'semeval_test'
        limit:      Max questions to load (None = all)
        use_sample: If True, use sample.parquet instead of all.parquet
                    (much smaller, faster, but less realistic)
        tmp_dir:    Where to write temp SQLite files (None → system temp)
        cache_dir:  HuggingFace datasets cache directory

    Returns:
        List of task dicts with keys:
          task_id, question, answer, qtype, dataset_id,
          db_path (SQLite path), choices (None), benchmark
    """
    assert split in _SPLITS, (
        f'split must be one of {list(_SPLITS.keys())}'
    )

    from datasets import load_dataset  # lazy import

    hf_name, hf_split = _SPLITS[split]
    qa_ds = load_dataset(_HF_REPO, name=hf_name, split=hf_split,
                         cache_dir=cache_dir)

    if tmp_dir is None:
        tmp_dir = tempfile.gettempdir()
    os.makedirs(tmp_dir, exist_ok=True)

    # Cache SQLite paths by dataset_id to avoid re-creating for every question
    db_cache: dict = {}
    parquet_variant = 'sample' if use_sample else 'all'

    tasks = []
    for i, row in enumerate(qa_ds):
        ds_id   = row['dataset']   # e.g. '001_Forbes'
        question = row.get('question', '')
        # 'answer' may be missing in test split
        answer_raw = row.get('answer', None)
        answer = [str(answer_raw)] if answer_raw is not None else []
        answer_type = _infer_answer_type(answer_raw)

        # Build / reuse SQLite for this dataset table
        if ds_id not in db_cache:
            parquet_url = (
                f'hf://datasets/{_HF_REPO}/data/{ds_id}/{parquet_variant}.parquet'
            )
            try:
                df = pd.read_parquet(parquet_url)
            except Exception as e:
                print(f'[DataBench] Warning: could not load {parquet_url}: {e}')
                continue
            db_cache[ds_id] = _parquet_to_sqlite(df, tmp_dir)

        tasks.append({
            'task_id':    f'DB-{split}-{i}',
            'question':   question,
            'answer':     answer,
            'qtype':      answer_type,
            'answer_type': answer_type,
            'dataset_id': ds_id,
            'db_path':    db_cache[ds_id],
            'choices':    None,        # DataBench is free-form
            'table_name': 'data',
            'benchmark':  'databench',
            'split':      split,
        })

        if limit and len(tasks) >= limit:
            break

    return tasks
