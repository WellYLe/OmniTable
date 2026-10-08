import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from OmniTable.benchmarks.tpch_loader import load_tpch_tasks, _TASK_DEFINITIONS


class TPCHTaskTests(unittest.TestCase):
    def fixture(self, db_path):
        tables = {
            'view_q13': (['c_custkey', 'c_count'], [(1, 0), (2, 3), (3, 12)]),
            'view_q6': (['l_extendedprice', 'l_discount', 'l_quantity', 'l_shipdate'], [
                (100, .06, 5, '1993-06-01'), (200, .06, 5, '1994-06-01'),
                (300, .03, 8, '1994-06-01'), (400, .06, 25, '1994-06-01'),
                (500, .06, 12, '1995-06-01'), (600, .08, 12, '1996-06-01')]),
            'view_q12': (['o_orderkey', 'o_orderpriority', 'l_shipmode', 'l_receiptdate'], [
                (1, '1-URGENT', 'MAIL', '1994-06-01'), (1, '1-URGENT', 'SHIP', '1994-06-01'),
                (2, '3-MEDIUM', 'MAIL', '1994-06-01'), (3, '2-HIGH', 'MAIL', '1993-06-01'),
                (4, '1-URGENT', 'MAIL', '1995-06-01')]),
            'view_q18': (['o_orderkey', 'o_totalprice', 'l_quantity'], [(1, 100, 160), (1, 100, 200), (2, 200, 350)]),
            'view_q3': (['revenue', 'c_mktsegment', 'o_orderdate', 'l_shipdate'], [
                (100, 'BUILDING', '1994-06-01', '1995-04-01'),
                (200, 'AUTOMOBILE', '1994-06-01', '1995-04-01'),
                (100, 'BUILDING', '1995-01-01', '1995-04-01')]),
            'view_q10': (['l_extendedprice', 'l_discount', 'o_orderdate'], [(100, .1, '1993-10-01'), (200, .1, '1993-11-01')]),
            'view_q11': (['value'], [(1000,), (2000000,)]),
            'view_q14': (['p_type', 'l_extendedprice', 'l_discount', 'l_shipdate'], [
                (kind, price, .1, date) for date in ('1995-01-01', '1994-06-01', '1996-03-01', '1995-09-01')
                for kind, price in [('PROMO PART', 100), ('REGULAR PART', 300)]]),
            'view_q19': (['p_brand', 'p_size', 'l_quantity', 'l_extendedprice', 'l_discount'], [
                ('Brand#12', 1, 5, 100, .1), ('Brand#23', 6, 15, 200, .1), ('Brand#34', 12, 25, 300, .1)]),
        }
        with sqlite3.connect(db_path) as conn:
            for name, (columns, rows) in tables.items():
                conn.execute('CREATE TABLE ' + name + '(' + ','.join(columns) + ')')
                conn.executemany('INSERT INTO ' + name + ' VALUES (' + ','.join('?' for _ in columns) + ')', rows)
        conn.close()

    def test_all_35_tasks_are_natural_language_and_references_are_evaluator_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / 'tpch.db')
            self.fixture(db)
            tasks = load_tpch_tasks(tmp, db)
            self.assertEqual(len(tasks), 35)
            self.assertEqual(tasks[0]['task_id'], 'tpch-q13')
            self.assertEqual(tasks[-1]['task_id'], 'tpch-q18_c')
            self.assertEqual(len({t['task_id'] for t in tasks}), 35)
            self.assertTrue(all('SELECT ' not in t['question'].upper() for t in tasks))
            self.assertTrue(all('reference_sql' not in t for t in tasks))
            values = {t['task_id']: float(t['answer'][0]) for t in tasks}
            self.assertEqual(values['tpch-q6'], 12)
            self.assertEqual(values['tpch-q6_d'], 36)
            self.assertEqual(values['tpch-q12'], 1)
            self.assertAlmostEqual(values['tpch-q12_c'], 2 / 3)
            self.assertAlmostEqual(values['tpch-q3_d'], .5)
            self.assertEqual(values['tpch-q14'], 25)
            self.assertEqual(values['tpch-q18_b'], 2)
            self.assertEqual(values['tpch-q18_c'], 710)

    def test_references_follow_the_supplied_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / 'tpch.db')
            self.fixture(db)
            before = load_tpch_tasks(tmp, db)[0]['answer']
            with sqlite3.connect(db) as conn:
                conn.execute('INSERT INTO view_q13 VALUES (4, 0)')
            conn.close()
            after = load_tpch_tasks(tmp, db)[0]['answer']
            self.assertEqual(before, ['1'])
            self.assertEqual(after, ['2'])

    def test_missing_views_fail_instead_of_dropping_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / 'tpch.db')
            conn = sqlite3.connect(db)
            conn.close()
            with self.assertRaisesRegex(ValueError, 'Missing TPC-H'):
                load_tpch_tasks(tmp, db)

    def test_prepare_updates_view_columns_without_replacing_base_tables(self):
        from OmniTable.benchmarks.tpch_loader import setup_tpch_db, _TABLE_SCHEMAS
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / 'tpch.db')
            with sqlite3.connect(db) as conn:
                for name, columns in _TABLE_SCHEMAS.items():
                    conn.execute('CREATE TABLE ' + name + '(' + ','.join(columns) + ')')
                conn.execute('CREATE VIEW view_q12 AS SELECT l_shipmode FROM lineitem')
            conn.close()
            setup_tpch_db(tmp, db)
            with sqlite3.connect(db) as conn:
                columns = {row[1] for row in conn.execute('PRAGMA table_info(view_q12)')}
                self.assertIn('o_orderkey', columns)
                columns = {row[1] for row in conn.execute('PRAGMA table_info(view_q18)')}
                self.assertIn('l_quantity', columns)
            conn.close()

    def test_limits_and_definition_count(self):
        self.assertEqual(len(_TASK_DEFINITIONS), 35)
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / 'tpch.db')
            self.fixture(db)
            self.assertEqual(len(load_tpch_tasks(tmp, db, limit=5)), 5)
            self.assertEqual(load_tpch_tasks(tmp, db, limit=0), [])


if __name__ == '__main__':
    unittest.main()
