"""
WikiTQ-4k loader for OmniTable.

Data format (JSONL):
  {"statement": "...", "table_text": [["col1","col2",...], ["v1","v2",...], ...]}

The first row of table_text is the header; remaining rows are data.
Each table is written to a temporary SQLite as table 'w'.
"""
import json
import os
import sqlite3
import tempfile
import pandas as pd
from typing import Optional

SMALL_TABLE_THRESHOLD = 500


def _table_text_to_sqlite(table_text: list, tmp_dir: str) -> tuple:
    """Convert inline table_text (list of lists) to a SQLite db. Returns (db_path, row_count)."""
    headers = [str(h).strip().replace('\n', ' ').replace('\xa0', ' ') for h in table_text[0]]
    rows = table_text[1:]

    # Deduplicate and fill empty column names
    seen = {}
    clean_headers = []
    for i, h in enumerate(headers):
        h = h if h else f'col_{i}'
        if h in seen:
            seen[h] += 1
            h = f"{h}_{seen[h]}"
        else:
            seen[h] = 0
        clean_headers.append(h)

    df = pd.DataFrame(rows, columns=clean_headers)
    # Infer numeric types so SQL comparisons work correctly
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors='coerce')
        if converted.notna().all():
            df[col] = converted

    db_fd, db_path = tempfile.mkstemp(suffix='.db', dir=tmp_dir)
    os.close(db_fd)
    conn = sqlite3.connect(db_path)
    df.to_sql('w', conn, if_exists='replace', index=False)
    conn.commit()
    conn.close()
    return db_path, len(df)


def load_wikitq4k_tasks(
    wikitq4k_root: str,
    split: str = 'test',
    limit: Optional[int] = None,
    tmp_dir: Optional[str] = None,
) -> list:
    """
    Load WikiTQ-4k questions as OmniTable-compatible task dicts.

    Args:
        wikitq4k_root: Directory containing train/valid/test.jsonl
        split: 'train', 'valid', or 'test'
        limit: Max number of tasks to load
        tmp_dir: Directory for temporary SQLite files
    """
    split_files = {
        'train': ['train.jsonl'],
        'valid': ['valid.jsonl'],
        'test': ['test.jsonl'],
        'test&valid': ['test&valid.jsonl'],
        'all': ['train.jsonl', 'valid.jsonl', 'test.jsonl'],
    }
    assert split in split_files, f'split must be one of {list(split_files.keys())}'

    if tmp_dir is None:
        tmp_dir = tempfile.gettempdir()
    os.makedirs(tmp_dir, exist_ok=True)

    tasks = []
    for fname in split_files[split]:
        jsonl_path = os.path.join(wikitq4k_root, fname)
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f'WikiTQ-4k data file not found: {jsonl_path}')
        split_tag = fname.replace('.jsonl', '')
        with open(jsonl_path, encoding='utf-8') as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                question = record['statement']
                table_text = record['table_text']
                if len(table_text) < 2:
                    continue
                db_path, row_count = _table_text_to_sqlite(table_text, tmp_dir)
                tasks.append({
                    'task_id': f'WikiTQ4k-{split_tag}-{idx}',
                    'question': question,
                    'answer': record.get('answer', ''),
                    'qtype': 'free_form',
                    'answer_type': 'free_form',
                    'db_path': db_path,
                    'choices': None,
                    'table_name': 'w',
                    'benchmark': 'wikitq4k',
                    'skip_sampling': row_count < SMALL_TABLE_THRESHOLD,
                    'row_count': row_count,
                })
                if limit and len(tasks) >= limit:
                    return tasks
    return tasks
