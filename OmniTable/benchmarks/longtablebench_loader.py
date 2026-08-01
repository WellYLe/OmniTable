"""
LongTableBench loader for OmniTable.

Loads questions from LongTableBench JSON files and converts CSV tables to
temporary SQLite databases compatible with OmniTable's process() interface.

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
_VALID_KINDS = ('single', 'multi')


def _load_csvs_into_conn(conn, csv_dir: str, highlighted: list):
    """Load all CSVs from csv_dir into conn. Returns (primary_table, total_rows)."""
    reserved = {'sqlite_sequence', 'sqlite_stat1', 'sqlite_stat2', 'sqlite_stat3', 'sqlite_stat4'}
    primary_table = None
    total_rows = 0
    for fname in os.listdir(csv_dir):
        if not fname.endswith('.csv'):
            continue
        tname = fname[:-4]
        if tname.lower() in reserved:
            continue
        try:
            df = pd.read_csv(os.path.join(csv_dir, fname), encoding='utf-8', low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(os.path.join(csv_dir, fname), encoding='latin-1', low_memory=False)
        df.to_sql(tname, conn, if_exists='replace', index=False)
        total_rows += len(df)
        if primary_table is None and highlighted and tname in highlighted:
            primary_table = tname
    return primary_table, total_rows


def _csvs_to_sqlite(csv_dir: str, highlighted: list, tmp_dir: str) -> str:
    """
    Load all CSV files in *csv_dir* into a fresh SQLite database.
    Returns the path to the .db file.
    """
    db_fd, db_path = tempfile.mkstemp(suffix='.db', dir=tmp_dir)
    os.close(db_fd)
    conn = sqlite3.connect(db_path)
    primary_table = None

    primary_table, total_rows = _load_csvs_into_conn(conn, csv_dir, highlighted)

    # If all tables are empty and path contains '_multi', try the '_single' sibling
    if total_rows == 0 and '_multi' in csv_dir:
        alt_dir = csv_dir.replace('_multi', '_single', 1)
        if os.path.isdir(alt_dir):
            # Wipe and reload from the single-table directory
            conn.close()
            os.unlink(db_path)
            db_fd, db_path = tempfile.mkstemp(suffix='.db', dir=tmp_dir)
            os.close(db_fd)
            conn = sqlite3.connect(db_path)
            primary_table, _ = _load_csvs_into_conn(conn, alt_dir, highlighted)

    # Fall back: first CSV alphabetically
    if primary_table is None:
        active_dir = csv_dir
        if total_rows == 0 and '_multi' in csv_dir:
            alt_dir = csv_dir.replace('_multi', '_single', 1)
            if os.path.isdir(alt_dir):
                active_dir = alt_dir
        csvs = sorted(f[:-4] for f in os.listdir(active_dir) if f.endswith('.csv'))
        if csvs:
            primary_table = csvs[0]

    if primary_table:
        try:
            conn.execute('DROP VIEW IF EXISTS w')
            conn.execute(f'CREATE VIEW w AS SELECT * FROM "{primary_table}"')
        except Exception:
            pass

    conn.commit()
    conn.close()
    return db_path


def _build_task(
    q: dict,
    split: str,
    question_id: str,
    question: str,
    answer,
    qtype: str,
    highlighted: list,
    db_path: str,
    round_idx: Optional[int] = None,
) -> dict:
    # Keep historical behavior: BCF uses list-style matching.
    answer_type = 'list' if qtype.upper() == 'BCF' else 'free_form'
    task_id = f'LTB-{question_id}'
    if round_idx is not None:
        task_id = f'{task_id}-R{round_idx}'

    return {
        'task_id': task_id,
        'question_id': question_id,
        'question': question,
        'answer': answer,
        'qtype': qtype,
        'answer_type': answer_type,
        'is_multi_table': q.get('is_multi_table', False),
        'highlighted_table': highlighted,
        'db_path': db_path,
        'choices': None,  # LTB is free-form
        'table_name': highlighted[0] if highlighted and not q.get('is_multi_table') else None,
        'benchmark': 'longtablebench',
        'split': split,
        'round': round_idx,
    }


def load_longtablebench_tasks(
    ltb_root: str,
    split: str = '32k',
    kind: str = 'single',
    limit: Optional[int] = None,
    qtype_filter: Optional[str] = None,
    tmp_dir: Optional[str] = None,
) -> list:
    """
    Load LongTableBench questions as OmniTable-compatible task dicts.

    Args:
        ltb_root:      Root of LongTableBench data
                       (e.g. 'data/LongTableBench')
        split:         Context-window size label: '32k' or '16k'
        kind:          'single' or 'multi'
        limit:         Max questions to load (None = all)
        qtype_filter:  E.g. 'EM', 'FR', 'EKF', 'BCF', 'FCM', 'INI'
        tmp_dir:       Where to write temp SQLite files
                       (None -> system temp dir)

    Returns:
        List of task dicts with keys:
          task_id, question_id, question, answer, qtype,
          is_multi_table, highlighted_table,
          db_path (SQLite path), choices (None for LTB)

        Supports both LTB schemas:
          1) single-turn entries with top-level question/answer
          2) multi-turn entries with a QA list
    """
    assert split in _VALID_SPLITS, f'split must be one of {_VALID_SPLITS}'
    assert kind in _VALID_KINDS, f'kind must be one of {_VALID_KINDS}'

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

        db_rel = q['db_path']
        db_id = q['db_id']
        csv_dir = os.path.join(tables_root, db_rel, db_id)
        if not os.path.isdir(csv_dir):
            continue

        highlighted = q.get('highlighted_table', [])
        db_path = _csvs_to_sqlite(csv_dir, highlighted, tmp_dir)
        question_id = q.get('question_id')

        # Schema A: top-level single-turn question/answer
        if 'question' in q and 'answer' in q:
            tasks.append(_build_task(
                q=q,
                split=split,
                question_id=question_id,
                question=q['question'],
                answer=q['answer'],
                qtype=qtype,
                highlighted=highlighted,
                db_path=db_path,
            ))
            if limit and len(tasks) >= limit:
                break
            continue

        # Schema B: multi-turn QA list
        qa_rounds = q.get('QA')
        if isinstance(qa_rounds, list):
            for idx, qa in enumerate(qa_rounds, start=1):
                if not isinstance(qa, dict):
                    continue
                if 'question' not in qa or 'answer' not in qa:
                    continue

                round_idx = qa.get('round', idx)
                tasks.append(_build_task(
                    q=q,
                    split=split,
                    question_id=question_id,
                    question=qa['question'],
                    answer=qa['answer'],
                    qtype=qtype,
                    highlighted=highlighted,
                    db_path=db_path,
                    round_idx=round_idx,
                ))
                if limit and len(tasks) >= limit:
                    break
            if limit and len(tasks) >= limit:
                break

    return tasks
