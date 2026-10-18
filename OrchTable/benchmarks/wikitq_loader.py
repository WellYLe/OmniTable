"""
WikiTableQuestions (WikiTQ) loader for OmniTable.

Loads questions from the pristine-unseen-tables.tsv file and converts
individual CSV tables to temporary SQLite databases.

Table layout in SQLite:
  - The CSV is loaded as table 'w'
"""
import os
import csv
import sqlite3
import tempfile
import pandas as pd
from typing import Optional


def _csv_to_sqlite(csv_path: str, tmp_dir: str) -> tuple:
    """
    Load a single CSV file into a fresh SQLite database.
    Returns (db_path, row_count).
    """
    db_fd, db_path = tempfile.mkstemp(suffix='.db', dir=tmp_dir)
    os.close(db_fd)

    try:
        df = pd.read_csv(csv_path, encoding='utf-8', low_memory=False, on_bad_lines='skip')
    except pd.errors.ParserError:
        df = pd.read_csv(csv_path, encoding='utf-8',
                         on_bad_lines='skip', quoting=csv.QUOTE_NONE, engine='python')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(csv_path, encoding='latin-1', low_memory=False, on_bad_lines='skip')
        except pd.errors.ParserError:
            df = pd.read_csv(csv_path, encoding='latin-1',
                             on_bad_lines='skip', quoting=csv.QUOTE_NONE, engine='python')

    df.columns = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in df.columns]

    conn = sqlite3.connect(db_path)
    df.to_sql('w', conn, if_exists='replace', index=False)
    conn.commit()
    conn.close()
    return db_path, len(df)


# Row threshold: tables smaller than this skip sampling
SMALL_TABLE_THRESHOLD = 500


def load_wikitq_tasks(
    wikitq_root: str,
    split: str = 'unseen',
    limit: Optional[int] = None,
    tmp_dir: Optional[str] = None,
) -> list:
    """
    Load WikiTQ questions as OmniTable-compatible task dicts.
    """
    split_files = {
        'unseen': 'pristine-unseen-tables.tsv',
        'seen': 'pristine-seen-tables.tsv',
    }
    assert split in split_files, f'split must be one of {list(split_files.keys())}'

    tsv_path = os.path.join(wikitq_root, 'data', split_files[split])
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f'WikiTQ data file not found: {tsv_path}')

    if tmp_dir is None:
        tmp_dir = tempfile.gettempdir()
    os.makedirs(tmp_dir, exist_ok=True)

    tasks = []
    with open(tsv_path, encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            qid = row['id']
            question = row['utterance']
            answer = row['targetValue']
            csv_rel = row['context']  # e.g. csv/203-csv/733.csv

            csv_path = os.path.join(wikitq_root, csv_rel)
            if not os.path.exists(csv_path):
                continue

            db_path, row_count = _csv_to_sqlite(csv_path, tmp_dir)
            skip_sampling = row_count < SMALL_TABLE_THRESHOLD

            tasks.append({
                'task_id': f'WikiTQ-{qid}',
                'question': question,
                'answer': answer,
                'qtype': 'free_form',
                'answer_type': 'free_form',
                'db_path': db_path,
                'choices': None,
                'table_name': 'w',
                'benchmark': 'wikitq',
                'skip_sampling': skip_sampling,
                'row_count': row_count,
            })

            if limit and len(tasks) >= limit:
                break

    return tasks
