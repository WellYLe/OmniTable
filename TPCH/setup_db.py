"""
Run this script once to build tpch.db from the .tbl files.
Usage: python setup_db.py
"""
import sys
import os

TPCH_ROOT = os.path.dirname(os.path.abspath(__file__))
DB_PATH   = os.path.join(TPCH_ROOT, 'tpch.db')

# Add QAQP to path
PROJECT_ROOT = os.path.join(TPCH_ROOT, '..', 'TableQAQP')
sys.path.insert(0, os.path.abspath(PROJECT_ROOT))

from QAQP.benchmarks.tpch_loader import setup_tpch_db

if __name__ == '__main__':
    print(f'Building {DB_PATH} ...')
    print(f'Source:  {TPCH_ROOT}/table/')
    print('This may take 2-5 minutes for 1.1 GB of data.\n')
    setup_tpch_db(TPCH_ROOT, DB_PATH)
    print(f'\nDone. DB saved to: {DB_PATH}')
