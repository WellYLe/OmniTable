"""
TPC-H loader for QAQP.

Workflow:
1. Import 8 .tbl files into a single SQLite (tpch.db)
2. Create pre-joined views for each query (view_qN)
3. Parse answers/*.txt -> gold answers
4. Return task dicts compatible with QAQP.process()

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
    # q3: revenue per order for BUILDING customers, unshipped as of 1995-03-15
    'view_q3': """
        SELECT l_orderkey, l_extendedprice, l_discount, o_orderdate, o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = 'BUILDING' AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < '1995-03-15' AND l_shipdate > '1995-03-15'
    """,
    # q4: orders in Q3 1993 with at least one late lineitem
    'view_q4': """
        SELECT DISTINCT o_orderkey, o_orderpriority
        FROM orders
        WHERE o_orderdate >= '1993-07-01' AND o_orderdate < '1993-10-01'
          AND EXISTS (
            SELECT 1 FROM lineitem
            WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate
          )
    """,
    # q5: revenue per nation in ASIA region, 1994
    'view_q5': """
        SELECT n_name, l_extendedprice, l_discount
        FROM customer, orders, lineitem, supplier, nation, region
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
          AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
          AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey
          AND r_name = 'ASIA'
          AND o_orderdate >= '1994-01-01' AND o_orderdate < '1995-01-01'
    """,
    # q6: revenue impact of discount elimination, 1994
    'view_q6': """
        SELECT l_extendedprice, l_discount
        FROM lineitem
        WHERE l_shipdate >= '1994-01-01' AND l_shipdate < '1995-01-01'
          AND l_discount BETWEEN 0.05 AND 0.07
          AND l_quantity < 24
    """,
    # q7: shipping volume between FRANCE and GERMANY, 1995-1996
    'view_q7': """
        SELECT n1.n_name AS supp_nation, n2.n_name AS cust_nation,
               CAST(strftime('%Y', l_shipdate) AS INTEGER) AS l_year,
               l_extendedprice * (1 - l_discount) AS volume
        FROM supplier, lineitem, orders, customer,
             nation n1, nation n2
        WHERE s_suppkey = l_suppkey AND o_orderkey = l_orderkey
          AND c_custkey = o_custkey
          AND s_nationkey = n1.n_nationkey AND c_nationkey = n2.n_nationkey
          AND ((n1.n_name='FRANCE' AND n2.n_name='GERMANY')
            OR (n1.n_name='GERMANY' AND n2.n_name='FRANCE'))
          AND l_shipdate BETWEEN '1995-01-01' AND '1996-12-31'
    """,
    # q8: market share of BRAZIL in AMERICA region, 1995-1996
    'view_q8': """
        SELECT CAST(strftime('%Y', o_orderdate) AS INTEGER) AS o_year,
               l_extendedprice * (1 - l_discount) AS volume,
               n2.n_name AS nation
        FROM part, supplier, lineitem, orders, customer,
             nation n1, nation n2, region
        WHERE p_partkey = l_partkey AND s_suppkey = l_suppkey
          AND l_orderkey = o_orderkey AND o_custkey = c_custkey
          AND c_nationkey = n1.n_nationkey AND n1.n_regionkey = r_regionkey
          AND r_name = 'AMERICA' AND s_nationkey = n2.n_nationkey
          AND o_orderdate BETWEEN '1995-01-01' AND '1996-12-31'
          AND p_type = 'ECONOMY ANODIZED STEEL'
    """,
    # q9: profit per nation per year for parts with 'green' in name
    'view_q9': """
        SELECT n_name AS nation,
               CAST(strftime('%Y', o_orderdate) AS INTEGER) AS o_year,
               l_extendedprice*(1-l_discount) - ps_supplycost*l_quantity AS amount
        FROM part, supplier, lineitem, partsupp, orders, nation
        WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey
          AND ps_partkey = l_partkey AND p_partkey = l_partkey
          AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey
          AND p_name LIKE '%green%'
    """,
    # q10: returned items revenue per customer, Q4 1993
    'view_q10': """
        SELECT c_custkey, c_name, l_extendedprice, l_discount,
               c_acctbal, n_name, c_address, c_phone
        FROM customer, orders, lineitem, nation
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey
          AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'
          AND l_returnflag = 'R' AND c_nationkey = n_nationkey
    """,
    # q11: valuable stock in GERMANY
    'view_q11': """
        SELECT ps_partkey, ps_supplycost * ps_availqty AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey
          AND n_name = 'GERMANY'
    """,
    # q12: shipmode vs order priority, 1994
    'view_q12': """
        SELECT l_shipmode, o_orderpriority
        FROM orders, lineitem
        WHERE o_orderkey = l_orderkey
          AND l_shipmode IN ('MAIL','SHIP')
          AND l_commitdate < l_receiptdate
          AND l_shipdate < l_commitdate
          AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01'
    """,
    # q13: customer order count distribution
    'view_q13': """
        SELECT c_custkey,
               COUNT(o_orderkey) AS c_count
        FROM customer LEFT JOIN orders
          ON c_custkey = o_custkey
         AND o_comment NOT LIKE '%special%requests%'
        GROUP BY c_custkey
    """,
    # q14: promo vs total revenue, Sep 1995
    'view_q14': """
        SELECT p_type, l_extendedprice, l_discount
        FROM lineitem, part
        WHERE l_partkey = p_partkey
          AND l_shipdate >= '1995-09-01' AND l_shipdate < '1995-10-01'
    """,
    # q15: top supplier by revenue, Q1 1996
    'view_q15': """
        SELECT l_suppkey AS supplier_no,
               l_extendedprice * (1 - l_discount) AS line_revenue
        FROM lineitem
        WHERE l_shipdate >= '1996-01-01' AND l_shipdate < '1996-04-01'
    """,
    # q16: distinct suppliers per (brand, type, size) combination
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
    # q18: large-volume orders (total qty > 300)
    'view_q18': """
        SELECT c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, l_quantity
        FROM customer, orders, lineitem
        WHERE o_orderkey IN (
          SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING SUM(l_quantity) > 300
        )
        AND c_custkey = o_custkey AND o_orderkey = l_orderkey
    """,
    # q19: discounted revenue for air-shipped items
    'view_q19': """
        SELECT l_extendedprice, l_discount
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND l_shipmode IN ('AIR','AIR REG')
          AND l_shipinstruct = 'DELIVER IN PERSON'
          AND (
            (p_brand='Brand#12' AND p_container IN ('SM CASE','SM BOX','SM PACK','SM PKG')
             AND l_quantity BETWEEN 1 AND 11 AND p_size BETWEEN 1 AND 5)
         OR (p_brand='Brand#23' AND p_container IN ('MED BAG','MED BOX','MED PKG','MED PACK')
             AND l_quantity BETWEEN 10 AND 20 AND p_size BETWEEN 1 AND 10)
         OR (p_brand='Brand#34' AND p_container IN ('LG CASE','LG BOX','LG PACK','LG PKG')
             AND l_quantity BETWEEN 20 AND 30 AND p_size BETWEEN 1 AND 15)
          )
    """,
    # q22: global sales opportunity by phone country code
    'view_q22': """
        SELECT SUBSTR(c_phone, 1, 2) AS cntrycode, c_acctbal
        FROM customer
        WHERE SUBSTR(c_phone, 1, 2) IN ('13','31','23','29','30','18','17')
          AND c_acctbal > (
            SELECT AVG(c_acctbal) FROM customer
            WHERE c_acctbal > 0.0
              AND SUBSTR(c_phone, 1, 2) IN ('13','31','23','29','30','18','17')
          )
          AND NOT EXISTS (SELECT 1 FROM orders WHERE o_custkey = c_custkey)
    """,
}

# ---------------------------------------------------------------------------
# Gold answers (parsed from answers/*.txt, extracted key aggregation value)
# gold_extractor: callable(db_conn) -> float  (runs on the full DB)
# For static values already known, we store them directly.
# ---------------------------------------------------------------------------
_GOLD_ANSWERS = {
    'q3':  ('number', 812362.0222),    # TOP-1 revenue
    'q4':  ('number', 52523),          # sum of all order_count
    'q5':  ('number', 111004082.3394), # TOP-1 revenue (INDONESIA)
    'q6':  ('number', 246282156.4566), # single value
    'q7':  ('number', 429249223.4666), # sum of all revenue rows
    'q8':  ('number', 0.03443589040665479743),  # 1995 mkt_share
    'q9':  None,                       # sum of all profits — computed at load time
    'q10': None,                       # TOP-1 revenue — computed at load time
    'q11': ('number', 17538456.86),    # TOP-1 value
    'q12': ('number', 12404),          # MAIL high_line_count
    'q13': ('number', 50005),          # max custdist (c_count=0)
    'q14': ('number', 16.3807786263955401),  # single value
    'q15': ('number', 3545254.4174),   # total_revenue of top supplier
    'q16': ('number', 28),             # TOP-1 supplier_cnt
    'q18': ('number', 555285.16),      # TOP-1 o_totalprice
    'q19': ('number', 6167686.1156),   # single value
    'q22': None,                       # sum(totacctbal) — computed at load time
}

# Queries that need gold computed from DB (too large to hardcode or need aggregation)
_DYNAMIC_GOLD_SQL = {
    'q9':  "SELECT SUM(amount) FROM view_q9",
    'q10': "SELECT MAX(l_extendedprice * (1 - l_discount)) FROM view_q10",  # approx TOP-1 revenue
    'q22': "SELECT SUM(c_acctbal) FROM view_q22",
}

# ---------------------------------------------------------------------------
# Question for each query (natural language, fixed)
# ---------------------------------------------------------------------------
_QUESTIONS = {
    'q3':  "What is the revenue of the highest-revenue unshipped order placed before March 15, 1995 by a customer in the BUILDING market segment?",
    'q4':  "How many orders were placed in Q3 1993 that had at least one lineitem where the receipt date was later than the commit date?",
    'q5':  "What is the highest revenue generated by a single nation's local suppliers for orders shipped within the ASIA region in 1994?",
    'q6':  "What is the total potential revenue increase if discounts between 5% and 7% were eliminated for items shipped in 1994 with quantity less than 24?",
    'q7':  "What is the total shipping revenue between France and Germany (in both directions) for items shipped between 1995 and 1996?",
    'q8':  "What is Brazil's market share of revenue from ECONOMY ANODIZED STEEL parts sold in the AMERICA region in 1995?",
    'q9':  "What is the total profit across all nations and years for orders containing parts with 'green' in their name?",
    'q10': "What is the highest revenue generated by a single customer from returned items in Q4 1993?",
    'q11': "What is the value (supply cost × available quantity) of the most valuable part stocked by suppliers in Germany?",
    'q12': "How many high-priority orders (URGENT or HIGH) were shipped by MAIL in 1994?",
    'q13': "How many customers have placed zero orders (excluding orders with 'special requests' in the comment)?",
    'q14': "What percentage of revenue in September 1995 came from promotional parts?",
    'q15': "What is the total revenue of the top supplier (by revenue) for items shipped in Q1 1996?",
    'q16': "What is the highest number of distinct suppliers for any single (brand, type, size) combination, excluding Brand#45, MEDIUM POLISHED types, and suppliers with customer complaints?",
    'q18': "What is the total price of the highest-value order placed by a customer who ordered more than 300 units in a single order?",
    'q19': "What is the total discounted revenue from air-shipped items delivered in person across all three brand tiers (Brand#12, Brand#23, Brand#34)?",
    'q22': "What is the total account balance of customers with specific country codes who have positive balances above average and have never placed an order?",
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
            low_memory=False,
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
) -> list:
    """
    Return QAQP-compatible task dicts for TPC-H.
    Requires setup_tpch_db() to have been run first.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f'tpch.db not found at {db_path}. Run setup_tpch_db() first.'
        )

    conn = sqlite3.connect(db_path)

    tasks = []
    for qid, question in _QUESTIONS.items():
        view_name = f'view_{qid}'

        # Resolve dynamic gold answers
        gold_entry = _GOLD_ANSWERS[qid]
        if gold_entry is None:
            sql = _DYNAMIC_GOLD_SQL[qid]
            try:
                val = conn.execute(sql).fetchone()[0]
                gold_entry = ('number', float(val))
            except Exception as e:
                print(f'  [warn] could not compute gold for {qid}: {e}')
                continue

        answer_type, gold_value = gold_entry

        tasks.append({
            'task_id':     f'tpch-{qid}',
            'benchmark':   'tpch',
            'question':    question,
            'answer':      [str(gold_value)],
            'answer_type': answer_type,
            'qtype':       _QTYPES[qid],
            'db_path':     db_path,
            'table_name':  view_name,
            'choices':     None,
        })

        if limit and len(tasks) >= limit:
            break

    conn.close()
    return tasks
