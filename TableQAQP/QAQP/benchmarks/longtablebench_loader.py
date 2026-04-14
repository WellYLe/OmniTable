"""
LongTableBench loader for QAQP.

Loads questions from LongTableBench JSON files and converts CSV tables to
temporary SQLite databases compatible with QAQP's process() interface.

Table layout in SQLite:
  - Each CSV is loaded as a table with its real filename (sans .csv)
  - A view 'w' is created pointing to the first highlighted table
    (for single-table NL2SQL compatibility)
"""
import os
import json
import sqlite3
import tempfile
import pandas as pd
from typing import Optional


_VALID_SPLITS = ('32k', '16k', '8k', 'inf')
_VALID_KINDS  = ('single', 'multi')


def _csvs_to_sqlite(csv_dir: str, highlighted: list, tmp_dir: str) -> str:
    """
    Load all CSV files in *csv_dir* into a fresh SQLite database.
    Returns the path to the .db file.
    """
    db_fd, db_path = tempfile.mkstemp(suffix='.db', dir=tmp_dir)
    os.close(db_fd)
    conn = sqlite3.connect(db_path)
    primary_table = None
    _RESERVED = {'sqlite_sequence', 'sqlite_stat1', 'sqlite_stat2', 'sqlite_stat3', 'sqlite_stat4'}
    for fname in os.listdir(csv_dir):
        if not fname.endswith('.csv'):
            continue
        tname = fname[:-4]
        if tname.lower() in _RESERVED:
            continue
        try:
            df = pd.read_csv(os.path.join(csv_dir, fname), encoding='utf-8', low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(os.path.join(csv_dir, fname), encoding='latin-1', low_memory=False)
        df.to_sql(tname, conn, if_exists='replace', index=False)
        # Track the first highlighted table to expose as 'w'
        if primary_table is None and highlighted and tname in highlighted:
            primary_table = tname
    # Fall back: first CSV alphabetically
    if primary_table is None:
        csvs = sorted(f[:-4] for f in os.listdir(csv_dir) if f.endswith('.csv'))
        if csvs:
            primary_table = csvs[0]
    if primary_table:
        try:
            conn.execute(f'DROP VIEW IF EXISTS w')
            conn.execute(f'CREATE VIEW w AS SELECT * FROM "{primary_table}"')
        except Exception:
            pass
    conn.commit()
    conn.close()
    return db_path


def load_longtablebench_tasks(
    ltb_root: str,
    split: str = '32k',
    kind: str = 'single',
    limit: Optional[int] = None,
    qtype_filter: Optional[str] = None,
    tmp_dir: Optional[str] = None,
) -> list:
    """
    Load LongTableBench questions as QAQP-compatible task dicts.

    Args:
        ltb_root:      Root of LongTableBench repo
                       (e.g. 'C:/Users/.../LongTableBench')
        split:         Context-window size label: '32k' or '16k'
        kind:          'single' or 'multi'
        limit:         Max questions to load (None = all)
        qtype_filter:  E.g. 'EM', 'FR', 'EKF', 'BCF', 'FCM', 'INI'
        tmp_dir:       Where to write temp SQLite files
                       (None → system temp dir)

    Returns:
        List of task dicts with keys:
          task_id, question_id, question, answer, qtype,
          is_multi_table, highlighted_table,
          db_path (SQLite path), choices (None for LTB)
    """
    assert split in _VALID_SPLITS, f'split must be one of {_VALID_SPLITS}'
    assert kind  in _VALID_KINDS,  f'kind must be one of {_VALID_KINDS}'

    questions_file = os.path.join(
        ltb_root, 'datasets', 'questions', split,
        f'longtablebench_{kind}.json'
    )
    with open(questions_file, encoding='utf-8') as f:
        questions = json.load(f)

    tables_root = os.path.join(ltb_root, 'datasets', 'tables')
    if tmp_dir is None:
        tmp_dir = tempfile.gettempdir()
    os.makedirs(tmp_dir, exist_ok=True)

    tasks = []
    for q in questions:
        qtype = q.get('question_type', 'unknown')
        if qtype_filter and qtype.upper() != qtype_filter.upper():
            continue

        db_rel   = q['db_path']   # e.g. 'BIRD/all_database_csv_multi_32k'
        db_id    = q['db_id']     # e.g. 'student_club-BIRD_trans-ms-EKF-5'
        csv_dir  = os.path.join(tables_root, db_rel, db_id)
        if not os.path.isdir(csv_dir):
            continue

        highlighted = q.get('highlighted_table', [])
        db_path = _csvs_to_sqlite(csv_dir, highlighted, tmp_dir)

        # BCF answers are ID lists — use list comparison (order-insensitive)
        answer_type = 'list' if qtype.upper() == 'BCF' else 'free_form'

        tasks.append({
            'task_id':          f'LTB-{q["question_id"]}',
            'question_id':      q['question_id'],
            'question':         q['question'],
            'answer':           q['answer'],          # list of ground-truth strings
            'qtype':            qtype,
            'answer_type':      answer_type,
            'is_multi_table':   q.get('is_multi_table', False),
            'highlighted_table': highlighted,
            'db_path':          db_path,
            'choices':          None,                 # LTB is free-form
            'table_name':       highlighted[0] if highlighted and not q.get('is_multi_table') else None,
            'benchmark':        'longtablebench',
            'split':            split,
        })

        if limit and len(tasks) >= limit:
            break

    return tasks
