"""
TPC-H loader for OmniTable.

Workflow:
1. Import 8 .tbl files into a single SQLite (tpch.db)
2. Create pre-joined views for each query (view_qN)
3. Parse answers/*.txt -> gold answers
4. Return task dicts compatible with OmniTable.process()

Usage:
    # First-time setup (slow, ~1-2 min for 1.1GB data):
    from benchmarks.tpch_loader import setup_tpch_db, load_tpch_tasks
    setup_tpch_db(tpch_root, db_path)   # only needed once

    # Load tasks:
    tasks = load_tpch_tasks(tpch_root, db_path)
"""
import os
import re
import sqlite3
import pandas as pd
from typing import Optional

# ---------------------------------------------------------------------------
# Table schemas (column names for .tbl files, which have no header)
# ---------------------------------------------------------------------------
_TABLE_SCHEMAS = {
    'lineitem': ['l_orderkey','l_partkey','l_suppkey','l_linenumber','l_quantity',
                 'l_extendedprice','l_discount','l_tax','l_returnflag','l_linestatus',
                 'l_shipdate','l_commitdate','l_receiptdate','l_shipinstruct','l_shipmode','l_comment'],
    'orders':   ['o_orderkey','o_custkey','o_orderstatus','o_totalprice','o_orderdate',
                 'o_orderpriority','o_clerk','o_shippriority','o_comment'],
    'customer': ['c_custkey','c_name','c_address','c_nationkey','c_phone',
                 'c_acctbal','c_mktsegment','c_comment'],
    'part':     ['p_partkey','p_name','p_mfgr','p_brand','p_type','p_size',
                 'p_container','p_retailprice','p_comment'],
    'supplier': ['s_suppkey','s_name','s_address','s_nationkey','s_phone',
                 's_acctbal','s_comment'],
    'partsupp': ['ps_partkey','ps_suppkey','ps_availqty','ps_supplycost','ps_comment'],
    'nation':   ['n_nationkey','n_name','n_regionkey','n_comment'],
    'region':   ['r_regionkey','r_name','r_comment'],
}

# ---------------------------------------------------------------------------
# Pre-joined view definitions (flat join, no GROUP BY — agent does aggregation)
# Each view exposes the raw rows needed for the query's aggregation.
# ---------------------------------------------------------------------------
_VIEW_SQLS = {
    # q3: JOIN only, no date/segment filter — agent applies filters via AQP
    'view_q3': """
        SELECT l_orderkey, l_extendedprice * (1 - l_discount) AS revenue,
               o_orderdate, o_shippriority, c_mktsegment, l_shipdate
        FROM customer, orders, lineitem
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
    """,
    # q4: string filter on EXISTS kept; date range left for agent
    'view_q4': """
        SELECT DISTINCT o_orderkey, o_orderpriority, o_orderdate
        FROM orders
        WHERE EXISTS (
            SELECT 1 FROM lineitem
            WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate
        )
    """,
    # q5: string filter r_name='ASIA' kept; date range left for agent
    'view_q5': """
        SELECT n_name, l_extendedprice, l_discount, o_orderdate
        FROM customer, orders, lineitem, supplier, nation, region
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
          AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
          AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
          AND r_name = 'ASIA'
    """,
    # q6: no filter — all conditions are numeric ranges, left for agent
    'view_q6': """
        SELECT l_extendedprice, l_discount, l_quantity, l_shipdate
        FROM lineitem
    """,
    # q7: string filter on nation names kept; date range left for agent
    'view_q7': """
        SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
               l_shipdate,
               l_extendedprice * (1 - l_discount) AS volume
        FROM supplier, lineitem, orders, customer,
             nation n1, nation n2
        WHERE s_suppkey = l_suppkey AND o_orderkey = l_orderkey
          AND c_custkey = o_custkey
          AND s_nationkey = n1.n_nationkey AND c_nationkey = n2.n_nationkey
          AND ((n1.n_name='FRANCE' AND n2.n_name='GERMANY')
            OR (n1.n_name='GERMANY' AND n2.n_name='FRANCE'))
    """,
    # q8: string filters on r_name and p_type kept; date range left for agent
    'view_q8': """
        SELECT o_orderdate,
               l_extendedprice * (1 - l_discount) AS volume,
               n2.n_name AS nation
        FROM part, supplier, lineitem, orders, customer,
             nation n1, nation n2, region
        WHERE p_partkey = l_partkey AND s_suppkey = l_suppkey
          AND l_orderkey = o_orderkey AND o_custkey = c_custkey
          AND c_nationkey = n1.n_nationkey AND n1.n_regionkey = r_regionkey
          AND r_name = 'AMERICA' AND s_nationkey = n2.n_nationkey
          AND p_type = 'ECONOMY ANODIZED STEEL'
    """,
    # q9: string filter p_name LIKE '%green%' kept; no numeric range filters
    'view_q9': """
        SELECT n_name AS nation, o_orderdate,
               l_extendedprice*(1-l_discount) - ps_supplycost*l_quantity AS amount
        FROM part, supplier, lineitem, partsupp, orders, nation
        WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey
          AND ps_partkey = l_partkey AND p_partkey = l_partkey
          AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey
          AND p_name LIKE '%green%'
    """,
    # q10: string filter l_returnflag='R' kept; date range left for agent
    'view_q10': """
        SELECT c_custkey, c_name, l_extendedprice, l_discount,
               c_acctbal, n_name, o_orderdate
        FROM customer, orders, lineitem, nation
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
          AND l_returnflag = 'R' AND c_nationkey = n_nationkey
    """,
    # q11: string filter n_name='GERMANY' kept; no numeric range filters
    'view_q11': """
        SELECT ps_partkey, ps_supplycost * ps_availqty AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey
          AND n_name = 'GERMANY'
    """,
    # q12: string filters on shipmode kept; date range left for agent
    'view_q12': """
        SELECT l_shipmode, o_orderpriority, l_receiptdate
        FROM orders, lineitem
        WHERE o_orderkey = l_orderkey
          AND l_shipmode IN ('MAIL','SHIP')
          AND l_commitdate < l_receiptdate
          AND l_shipdate < l_commitdate
    """,
    # q13: GROUP BY view — agent counts over c_count distribution
    'view_q13': """
        SELECT c_custkey,
               COUNT(o_orderkey) AS c_count
        FROM customer LEFT JOIN orders
          ON c_custkey = o_custkey
         AND o_comment NOT LIKE '%special%requests%'
        GROUP BY c_custkey
    """,
    # q14: no string filter needed; date range left for agent
    'view_q14': """
        SELECT p_type, l_extendedprice, l_discount, l_shipdate
        FROM lineitem, part
        WHERE l_partkey = p_partkey
    """,
    # q15: date range left for agent
    'view_q15': """
        SELECT l_suppkey AS supplier_no,
               l_extendedprice * (1 - l_discount) AS line_revenue,
               l_shipdate
        FROM lineitem
    """,
    # q16: string filters kept; no numeric range filters needed
    'view_q16': """
        SELECT p_brand, p_type, p_size, ps_suppkey
        FROM partsupp, part
        WHERE p_partkey = ps_partkey
          AND p_brand <> 'Brand#45'
          AND p_type NOT LIKE 'MEDIUM POLISHED%'
          AND p_size IN (49,14,23,45,19,3,36,9)
          AND ps_suppkey NOT IN (
            SELECT s_suppkey FROM supplier WHERE s_comment LIKE '%Customer%Complaints%'
          )
    """,
    # q18: HAVING filter kept (structural); no numeric range filters
    'view_q18': """
        SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, l_quantity
        FROM customer, orders, lineitem
        WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING SUM(l_quantity) > 300
        )
        AND c_custkey = o_custkey AND o_orderkey = l_orderkey
    """,
    # q19: string filters on brand/container/shipmode kept; numeric ranges left for agent
    'view_q19': """
        SELECT l_extendedprice, l_discount, l_quantity, p_size, p_brand
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND l_shipmode IN ('AIR','AIR REG')
          AND l_shipinstruct = 'DELIVER IN PERSON'
          AND p_brand IN ('Brand#12','Brand#23','Brand#34')
    """,
    # q22: string filter on cntrycode kept; acctbal threshold left for agent
    'view_q22': """
        SELECT SUBSTR(c_phone, 1, 2) AS cntrycode, c_acctbal
        FROM customer
        WHERE SUBSTR(c_phone, 1, 2) IN ('13','31','23','29','30','18','17')
          AND NOT EXISTS (SELECT 1 FROM orders WHERE o_custkey = c_custkey)
    """,
}

# ---------------------------------------------------------------------------
# Gold answers (parsed from answers/*.txt, extracted key aggregation value)
# gold_extractor: callable(db_conn) -> float  (runs on the full DB)
# For static values already known, we store them directly.
# ---------------------------------------------------------------------------
_GOLD_ANSWERS = {
    'q3':  ('number', 406181.0111),
    'q4':  ('number', 52523),
    'q5':  ('number', 111004082.3394),
    'q6':  ('number', 123141078.2283),
    'q7':  ('number', 214325111.7333),
    'q8':  ('number', 0.03443589040665479743),
    'q9':  ('number', 7540461036.1232),
    'q10': ('number', 734235.2455),
    'q11': ('number', 17538456.86),
    'q12': ('number', 12404),
    'q13': ('number', 50005),
    'q14': ('number', 16.3807786263955401),
    'q15': ('number', 1772627.2087),
    'q16': ('number', 28),
    'q18': ('number', 555285.16),
    'q19': ('number', 6167686.1156),
}

# ---------------------------------------------------------------------------
# Question for each query (natural language, fixed)
# ---------------------------------------------------------------------------
_QUESTIONS = {
    'q3':  "Execute exactly: SELECT MAX(revenue) FROM (SELECT l_orderkey, SUM(l_extendedprice*(1-l_discount)) AS revenue FROM view_q3 WHERE c_mktsegment='BUILDING' AND o_orderdate<'1995-03-15' AND l_shipdate>'1995-03-15' GROUP BY l_orderkey). Return the single number.",
    'q4':  "Execute exactly: SELECT COUNT(DISTINCT o_orderkey) FROM view_q4 WHERE o_orderdate BETWEEN '1993-07-01' AND '1993-09-30'. Return the single integer result. Do NOT query lineitem directly.",
    'q5':  "Execute exactly: SELECT MAX(s) FROM (SELECT n_name, SUM(l_extendedprice*(1-l_discount)) AS s FROM view_q5 WHERE o_orderdate BETWEEN '1994-01-01' AND '1994-12-31' GROUP BY n_name). Return the single number.",
    'q6':  "Execute exactly: SELECT SUM(l_extendedprice*l_discount) FROM view_q6 WHERE l_shipdate BETWEEN '1994-01-01' AND '1994-12-31' AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24. Return the single number.",
    'q7':  "Execute exactly: SELECT SUM(volume) FROM view_q7 WHERE l_shipdate BETWEEN '1995-01-01' AND '1996-12-31'. Return the single number.",
    'q8':  "Execute exactly: SELECT SUM(CASE WHEN nation='BRAZIL' THEN volume ELSE 0 END)*1.0/SUM(volume) FROM view_q8 WHERE o_orderdate BETWEEN '1995-01-01' AND '1996-12-31'. Return the single number.",
    'q9':  "Execute exactly: SELECT SUM(amount) FROM view_q9. Return the single number.",
    'q10': "Execute exactly: SELECT MAX(s) FROM (SELECT c_custkey, SUM(l_extendedprice*(1-l_discount)) AS s FROM view_q10 WHERE o_orderdate BETWEEN '1993-10-01' AND '1993-12-31' GROUP BY c_custkey). Return the single number.",
    'q11': "Execute exactly: SELECT MAX(value) FROM view_q11. Return the single number.",
    'q12': "Execute exactly: SELECT COUNT(DISTINCT o_orderkey) FROM view_q12 WHERE l_receiptdate BETWEEN '1994-01-01' AND '1994-12-31' AND o_orderpriority IN ('1-URGENT','2-HIGH'). Return the single integer.",
    'q13': "Execute exactly: SELECT COUNT(*) FROM view_q13 WHERE c_count=0. Return the single integer.",
    'q14': "Execute exactly: SELECT 100.0*SUM(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice*(1-l_discount) ELSE 0 END)/SUM(l_extendedprice*(1-l_discount)) FROM view_q14 WHERE l_shipdate BETWEEN '1995-09-01' AND '1995-09-30'. Return the single number.",
    'q15': "Execute exactly: SELECT MAX(s) FROM (SELECT supplier_no, SUM(line_revenue) AS s FROM view_q15 WHERE l_shipdate BETWEEN '1996-01-01' AND '1996-03-31' GROUP BY supplier_no). Return the single number.",
    'q16': "Execute exactly: SELECT MAX(cnt) FROM (SELECT p_brand, p_type, p_size, COUNT(DISTINCT ps_suppkey) AS cnt FROM view_q16 GROUP BY p_brand, p_type, p_size). Return the single integer.",
    'q18': "Execute exactly: SELECT MAX(o_totalprice) FROM view_q18. Return the single number.",
    'q19': "Execute exactly: SELECT SUM(l_extendedprice*(1-l_discount)) FROM view_q19 WHERE (p_brand='Brand#12' AND p_size BETWEEN 1 AND 5 AND l_quantity BETWEEN 1 AND 11) OR (p_brand='Brand#23' AND p_size BETWEEN 1 AND 10 AND l_quantity BETWEEN 10 AND 20) OR (p_brand='Brand#34' AND p_size BETWEEN 1 AND 15 AND l_quantity BETWEEN 20 AND 30). Return the single number.",
    'q22': "Execute exactly: SELECT SUM(c_acctbal) FROM view_q22 WHERE c_acctbal > (SELECT AVG(c_acctbal) FROM view_q22 WHERE c_acctbal > 0). Return the single number.",
}

# qtype label for FSM (all are aggregation → AQP算子优先)
_QTYPES = {qid: 'aggregation' for qid in _QUESTIONS}


# ---------------------------------------------------------------------------
# Setup: import .tbl files and create views
# ---------------------------------------------------------------------------

def setup_tpch_db(tpch_root: str, db_path: str, chunk_size: int = 200_000) -> None:
    """
    Import all .tbl files into a single SQLite and create pre-joined views.
    Safe to call multiple times — skips tables/views that already exist.
    """
    table_dir = os.path.join(tpch_root, 'table')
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

    # Create pre-joined views
    for view_name, view_sql in _VIEW_SQLS.items():
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='view' AND name=?", (view_name,)
        )
        if cur.fetchone():
            continue
        conn.execute(f'CREATE VIEW {view_name} AS {view_sql}')
        conn.commit()
        print(f'  created view {view_name}')

    conn.close()
    print('setup_tpch_db complete.')


# ---------------------------------------------------------------------------
# Load tasks
# ---------------------------------------------------------------------------

def load_tpch_tasks(
    tpch_root: str,
    db_path: str,
    limit: Optional[int] = None,
    force_aqp: bool = False,
    sample_budget: int = 2000,
    aqp_max_rows: int = 500000,
) -> list:
    """
    Return OmniTable-compatible task dicts for TPC-H.
    Requires setup_tpch_db() to have been run first.

    Args:
        force_aqp: If True, tasks carry force_aqp=True so the runner forces AQP path.
        sample_budget: Number of rows to sample (larger than default due to TPCH scale).
        aqp_max_rows: Max rows fed to AQP operators.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f'tpch.db not found at {db_path}. Run setup_tpch_db() first.'
        )

    tasks = []
    for qid, question in _QUESTIONS.items():
        view_name = f'view_{qid}'

        # Resolve gold answer
        gold_entry = _GOLD_ANSWERS.get(qid)
        if gold_entry is None:
            continue

        answer_type, gold_value = gold_entry

        tasks.append({
            'task_id':       f'tpch-{qid}',
            'benchmark':     'tpch',
            'question':      question,
            'answer':        [str(gold_value)],
            'answer_type':   answer_type,
            'qtype':         _QTYPES[qid],
            'db_path':       db_path,
            'table_name':    view_name,
            'choices':       None,
            'skip_sampling': False,
            'force_aqp':     force_aqp,
            'sample_budget': sample_budget,
            'aqp_max_rows':  aqp_max_rows,
        })

        if limit and len(tasks) >= limit:
            break

    return tasks
