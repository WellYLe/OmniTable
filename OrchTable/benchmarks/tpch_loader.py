"""TPC-H natural-language tasks, analytical views, and exact evaluation references."""
import argparse
import json
import math
import os
from pathlib import Path
import sqlite3
import time
from typing import Optional

import pandas as pd

_TABLE_SCHEMAS = {'lineitem': ['l_orderkey', 'l_partkey', 'l_suppkey', 'l_linenumber', 'l_quantity', 'l_extendedprice', 'l_discount', 'l_tax', 'l_returnflag', 'l_linestatus', 'l_shipdate', 'l_commitdate', 'l_receiptdate', 'l_shipinstruct', 'l_shipmode', 'l_comment'], 'orders': ['o_orderkey', 'o_custkey', 'o_orderstatus', 'o_totalprice', 'o_orderdate', 'o_orderpriority', 'o_clerk', 'o_shippriority', 'o_comment'], 'customer': ['c_custkey', 'c_name', 'c_address', 'c_nationkey', 'c_phone', 'c_acctbal', 'c_mktsegment', 'c_comment'], 'part': ['p_partkey', 'p_name', 'p_mfgr', 'p_brand', 'p_type', 'p_size', 'p_container', 'p_retailprice', 'p_comment'], 'supplier': ['s_suppkey', 's_name', 's_address', 's_nationkey', 's_phone', 's_acctbal', 's_comment'], 'partsupp': ['ps_partkey', 'ps_suppkey', 'ps_availqty', 'ps_supplycost', 'ps_comment'], 'nation': ['n_nationkey', 'n_name', 'n_regionkey', 'n_comment'], 'region': ['r_regionkey', 'r_name', 'r_comment']}

_VIEW_SQLS = {'view_q3': '\n        SELECT l_orderkey, l_extendedprice * (1 - l_discount) AS revenue,\n               o_orderdate, o_shippriority, c_mktsegment, l_shipdate\n        FROM customer, orders, lineitem\n        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey\n    ', 'view_q6': '\n        SELECT l_extendedprice, l_discount, l_quantity, l_shipdate\n        FROM lineitem\n    ', 'view_q10': "\n        SELECT c_custkey, c_name, l_extendedprice, l_discount,\n               c_acctbal, n_name, o_orderdate\n        FROM customer, orders, lineitem, nation\n        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey\n          AND l_returnflag = 'R' AND c_nationkey = n_nationkey\n    ", 'view_q11': "\n        SELECT ps_partkey, ps_supplycost * ps_availqty AS value\n        FROM partsupp, supplier, nation\n        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey\n          AND n_name = 'GERMANY'\n    ", 'view_q12': "\n        SELECT o_orderkey, l_shipmode, o_orderpriority, l_receiptdate\n        FROM orders, lineitem\n        WHERE o_orderkey = l_orderkey\n          AND l_shipmode IN ('MAIL','SHIP')\n          AND l_commitdate < l_receiptdate\n          AND l_shipdate < l_commitdate\n    ", 'view_q13': "\n        SELECT c_custkey,\n               COUNT(o_orderkey) AS c_count\n        FROM customer LEFT JOIN orders\n          ON c_custkey = o_custkey\n         AND o_comment NOT LIKE '%special%requests%'\n        GROUP BY c_custkey\n    ", 'view_q14': '\n        SELECT p_type, l_extendedprice, l_discount, l_shipdate\n        FROM lineitem, part\n        WHERE l_partkey = p_partkey\n    ', 'view_q18': '\n        SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, l_quantity\n        FROM customer, orders, lineitem\n        WHERE o_orderkey IN (\n          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING SUM(l_quantity) > 300\n        )\n        AND c_custkey = o_custkey AND o_orderkey = l_orderkey\n    ', 'view_q19': "\n        SELECT l_extendedprice, l_discount, l_quantity, p_size, p_brand\n        FROM lineitem, part\n        WHERE p_partkey = l_partkey\n          AND l_shipmode IN ('AIR','AIR REG')\n          AND l_shipinstruct = 'DELIVER IN PERSON'\n          AND p_brand IN ('Brand#12','Brand#23','Brand#34')\n    "}

_TASK_DEFINITIONS = json.loads(Path(__file__).with_name('tpch_tasks.json').read_text(encoding='utf-8'))
_QUESTIONS = {task['id']: task['question'] for task in _TASK_DEFINITIONS}
_REFERENCE_SQL = {task['id']: task['reference_sql'] for task in _TASK_DEFINITIONS}
_QTYPES = {task['id']: 'aggregation' for task in _TASK_DEFINITIONS}

def setup_tpch_db(tpch_root: str, db_path: str, chunk_size: int = 200_000,
                  materialize_views: bool = True) -> None:
    """
    Import all .tbl files into SQLite and prepare reusable analytical relations.
    Existing materialized tables are kept on repeated runs.
    """
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    table_dir = os.path.join(tpch_root, 'table')
    if not os.path.isdir(table_dir):
        table_dir = tpch_root
    conn = sqlite3.connect(db_path)
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')

    # Import raw tables
    for tbl_name, columns in _TABLE_SCHEMAS.items():
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl_name,)
        )
        if cur.fetchone():
            print(f'  [skip] table {tbl_name} already exists')
            continue

        tbl_file = os.path.join(table_dir, f'{tbl_name}.tbl')
        if not os.path.exists(tbl_file):
            print(f'  [warn] {tbl_file} not found, skipping')
            continue

        print(f'  importing {tbl_name}...')
        first = True
        for chunk in pd.read_csv(
            tbl_file, sep='|', header=None,
            names=columns + ['_trailing'],
            usecols=columns,
            chunksize=chunk_size,
            engine='python',
        ):
            chunk.to_sql(tbl_name, conn,
                         if_exists='replace' if first else 'append',
                         index=False)
            first = False
        conn.commit()
        print(f'    done.')

    # Build the shared analytical relations before online query timing.
    for view_name, view_sql in _VIEW_SQLS.items():
        cur = conn.execute(
            "SELECT type FROM sqlite_master WHERE type IN ('view', 'table') AND name=?", (view_name,)
        )
        existing = cur.fetchone()
        if existing and existing[0] == 'table':
            continue
        try:
            conn.execute('BEGIN')
            if existing:
                conn.execute(f'DROP VIEW "{view_name}"')
            if materialize_views:
                conn.execute(f'CREATE TABLE "{view_name}" AS {view_sql}')
            else:
                conn.execute(f'CREATE VIEW "{view_name}" AS {view_sql}')
            conn.commit()
        except Exception:
            conn.rollback()
            conn.close()
            raise
        print(f'  created {"table" if materialize_views else "view"} {view_name}')

    conn.close()
    print('setup_tpch_db complete.')



def _database_signature(db_path):
    signatures = []
    for suffix in ('', '-wal'):
        path = Path(str(db_path) + suffix)
        info = path.stat() if path.exists() else None
        signatures.append([info.st_size, info.st_mtime_ns] if info else None)
    return signatures


def _load_references(db_path, tasks, timeout_per_query=120):
    cache_path = Path(str(db_path) + '.omnitable-gold.json')
    signature = _database_signature(db_path)
    sqls = {task['id']: task['reference_sql'] for task in tasks}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding='utf-8'))
            if cached.get('database_signature') == signature and cached.get('reference_sql') == sqls:
                return cached['answers']
        except (ValueError, OSError, KeyError):
            pass
    answers = {}
    conn = sqlite3.connect(db_path)
    try:
        conn.execute('PRAGMA query_only=ON')
        for task in tasks:
            started = time.monotonic()
            conn.set_progress_handler(lambda: int(time.monotonic() - started > timeout_per_query), 10000)
            try:
                row = conn.execute(task['reference_sql']).fetchone()
            except sqlite3.Error as error:
                raise RuntimeError(f"Reference evaluation failed for {task['id']}: {error}") from error
            if row is None or row[0] is None or not math.isfinite(float(row[0])):
                raise ValueError(f"No finite numerical reference for {task['id']}; check the dataset and views")
            answers[task['id']] = row[0]
        conn.set_progress_handler(None, 0)
    finally:
        conn.close()
    cache = {'database_signature': signature, 'reference_sql': sqls, 'answers': answers}
    temporary = Path(str(cache_path) + '.tmp')
    temporary.write_text(json.dumps(cache, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, cache_path)
    return answers


def load_tpch_tasks(tpch_root: str, db_path: str, limit: Optional[int] = None,
                    force_aqp: bool = False, sample_budget: int = 2000,
                    aqp_max_rows: int = 500000) -> list:
    """Load the 35 natural-language tasks and references for the supplied database."""
    if not os.path.isfile(db_path):
        raise FileNotFoundError('TPC-H database not found. Prepare it with the tpch_loader module first.')
    if limit is not None and limit <= 0:
        return []
    selected = _TASK_DEFINITIONS[:limit] if limit is not None else _TASK_DEFINITIONS
    conn = sqlite3.connect(db_path)
    try:
        relations = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        missing = {task['table_name'] for task in selected} - relations
        if missing:
            raise ValueError('Missing TPC-H population views: ' + ', '.join(sorted(missing)))
    finally:
        conn.close()
    references = _load_references(db_path, selected)
    return [{
        'task_id': 'tpch-' + task['id'], 'benchmark': 'tpch',
        'question': task['question'], 'answer': [str(references[task['id']])],
        'answer_type': task['answer_type'], 'qtype': _QTYPES[task['id']],
        'db_path': db_path, 'table_name': task['table_name'], 'choices': None,
        'skip_sampling': False, 'force_aqp': force_aqp,
        'sample_budget': sample_budget, 'aqp_max_rows': aqp_max_rows,
    } for task in selected]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare TPC-H tables and analytical views')
    parser.add_argument('--tpch-root', required=True)
    parser.add_argument('--db-path', required=True)
    parser.add_argument('--virtual-views', action='store_true')
    args = parser.parse_args()
    setup_tpch_db(args.tpch_root, args.db_path, materialize_views=not args.virtual_views)
