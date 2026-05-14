"""
TablePreCache: Question-agnostic pre-sampling and caching layer.
Builds uniform samples, column stats, and AQP cubes offline so that
online queries can skip the Sampler's LLM analysis and real-time sampling.
"""
import os
import sys
import hashlib
import pickle
import sqlite3
import pandas as pd
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
aqpp_path = os.path.join(current_dir, '../../../aqppp/aqppp')
if aqpp_path not in sys.path:
    sys.path.insert(0, aqpp_path)

from .aqp_ops import AQPOperators


class TablePreCache:
    def __init__(self, cache_dir=None):
        if cache_dir is None:
            cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.table_cache')
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _cache_key(self, db_path, table_name):
        raw = f'{os.path.abspath(db_path)}|{table_name or ""}'
        return hashlib.md5(raw.encode()).hexdigest()[:16]

    def _cache_path(self, db_path, table_name):
        key = self._cache_key(db_path, table_name)
        return os.path.join(self.cache_dir, f'{key}.pkl')

    @staticmethod
    def _dynamic_budget(row_count, benchmark=None):
        if benchmark == 'tqa':
            if row_count <= 5000:
                return row_count
            return 5000
        # DataBench / LTB: sample is only for prompt display, not computation
        # NL2Code runs on full table, so a small sample suffices
        if row_count <= 200:
            return row_count
        return 200

    def _get_table_info(self, conn, table_name):
        cur = conn.cursor()
        cur.execute(f'SELECT COUNT(*) FROM "{table_name}"')
        row_count = cur.fetchone()[0]
        cur.execute(f'PRAGMA table_info("{table_name}")')
        pragma_rows = cur.fetchall()
        if not pragma_rows:
            tmp_df = pd.read_sql(f'SELECT * FROM "{table_name}" LIMIT 1', conn)
            columns = [(c, 'TEXT') for c in tmp_df.columns]
        else:
            columns = [(r[1], r[2] if r[2] else 'TEXT') for r in pragma_rows]
        columns = [(str(c).replace('\n', ' ').replace('\xa0', ' '), t) for c, t in columns]
        return row_count, columns

    def _compute_column_stats(self, conn, table_name, columns, row_count):
        stats = {}
        cur = conn.cursor()
        SAMPLE_THRESHOLD = 100_000
        sample_df = None
        if row_count > SAMPLE_THRESHOLD:
            try:
                sample_df = pd.read_sql(f'SELECT * FROM "{table_name}" LIMIT 10000', conn)
            except Exception:
                pass

        for col_name, col_type in columns:
            try:
                col_stats = {'type': col_type}
                if sample_df is not None and col_name in sample_df.columns:
                    s = sample_df[col_name]
                    col_stats['total'] = row_count
                    col_stats['nunique'] = int(s.nunique())
                    col_stats['null_count'] = int(s.isna().sum())
                    numeric = pd.to_numeric(s, errors='coerce')
                    if numeric.notna().sum() > 0:
                        col_stats['min'] = float(numeric.min())
                        col_stats['max'] = float(numeric.max())
                        col_stats['mean'] = round(float(numeric.mean()), 4)
                    col_stats['sample_values'] = [str(v) for v in s.dropna().unique()[:5].tolist()]
                else:
                    cur.execute(f'SELECT COUNT(*), COUNT(DISTINCT "{col_name}"), '
                                f'SUM(CASE WHEN "{col_name}" IS NULL THEN 1 ELSE 0 END) '
                                f'FROM "{table_name}"')
                    total, nunique, null_count = cur.fetchone()
                    col_stats['total'] = total
                    col_stats['nunique'] = nunique
                    col_stats['null_count'] = null_count
                    if col_type in ('INTEGER', 'REAL', 'NUMERIC', 'FLOAT', 'DOUBLE', 'INT', 'BIGINT'):
                        cur.execute(f'SELECT MIN("{col_name}"), MAX("{col_name}"), '
                                    f'AVG("{col_name}") FROM "{table_name}" '
                                    f'WHERE "{col_name}" IS NOT NULL')
                        row = cur.fetchone()
                        if row and row[0] is not None:
                            col_stats['min'] = row[0]
                            col_stats['max'] = row[1]
                            col_stats['mean'] = round(row[2], 4) if row[2] else None
                    limit = min(nunique, 20) if nunique and nunique <= 20 else 5
                    cur.execute(f'SELECT DISTINCT "{col_name}" FROM "{table_name}" '
                                f'WHERE "{col_name}" IS NOT NULL LIMIT {limit}')
                    col_stats['sample_values'] = [str(r[0]) for r in cur.fetchall()]
                stats[col_name] = col_stats
            except Exception as e:
                stats[col_name] = {'type': col_type, 'error': str(e)}
        return stats

    def _build_schema_string(self, table_name, row_count, columns, column_stats):
        lines = [f'Table: {table_name} ({row_count} rows)', 'Columns:']
        for col_name, col_type in columns:
            stat = column_stats.get(col_name, {})
            parts = [f'  - {col_name} ({col_type})']
            if 'min' in stat and stat.get('mean') is not None:
                parts.append(f' [min={stat["min"]}, max={stat["max"]}, mean={stat["mean"]}]')
            nunique = stat.get('nunique', 0)
            if nunique and nunique <= 20 and 'sample_values' in stat:
                all_vals = stat['sample_values']
                parts.append(f' categories({nunique}): {", ".join(all_vals)}')
            elif 'sample_values' in stat:
                samples = stat['sample_values'][:3]
                parts.append(f': e.g., {", ".join(samples)}')
            lines.append(''.join(parts))
        return '\n'.join(lines)

    def _build_column_stats_summary(self, column_stats):
        parts = []
        for col, stats in column_stats.items():
            info = f'{col}({stats.get("type", "?")})'
            if 'min' in stats:
                info += f', min={stats["min"]}, max={stats["max"]}'
                if stats.get('mean') is not None:
                    info += f', mean={stats["mean"]}'
            if stats.get('nunique'):
                info += f', {stats["nunique"]} unique'
            parts.append(info)
        return '; '.join(parts)

    def _identify_numeric_columns(self, columns, column_stats):
        """Find columns suitable for AQP aggregation."""
        numeric_types = ('INTEGER', 'REAL', 'NUMERIC', 'FLOAT', 'DOUBLE', 'INT', 'BIGINT')
        result = []
        for col_name, col_type in columns:
            if col_type.upper() in numeric_types:
                stat = column_stats.get(col_name, {})
                if 'min' in stat and stat.get('nunique', 0) > 2:
                    result.append(col_name)
        return result

    def _identify_condition_columns(self, columns, column_stats, max_cardinality=50):
        """Find low-cardinality columns suitable as AQP condition columns."""
        result = []
        for col_name, col_type in columns:
            stat = column_stats.get(col_name, {})
            nunique = stat.get('nunique', 0)
            if nunique and 2 <= nunique <= max_cardinality:
                result.append(col_name)
        return result[:5]

    def build_cache(self, db_path, table_name=None, benchmark=None):
        """
        Build and persist a pre-cache for a single table.
        Returns the cache dict (also saved to disk).
        """
        cache_path = self._cache_path(db_path, table_name)
        if os.path.exists(cache_path):
            return self._load_cache(cache_path)

        conn = sqlite3.connect(db_path)
        try:
            if table_name is None:
                cur = conn.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tables = [r[0] for r in cur.fetchall()]
                if not tables:
                    return None
                # Pick largest table
                best, best_count = tables[0], 0
                for t in tables:
                    cur.execute(f'SELECT COUNT(*) FROM "{t}"')
                    c = cur.fetchone()[0]
                    if c > best_count:
                        best, best_count = t, c
                table_name = best

            row_count, columns = self._get_table_info(conn, table_name)

            # Column stats
            column_stats = self._compute_column_stats(conn, table_name, columns, row_count)

            # Sampling
            budget = self._dynamic_budget(row_count, benchmark)
            skip_sampling = (budget >= row_count)
            if row_count <= budget:
                sample_df = pd.read_sql(f'SELECT * FROM "{table_name}"', conn)
            else:
                sample_df = pd.read_sql(
                    f'SELECT * FROM "{table_name}" ORDER BY RANDOM() LIMIT {budget}', conn)
            sample_df.columns = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in sample_df.columns]

            # Schema string
            schema_str = self._build_schema_string(table_name, row_count, columns, column_stats)
            column_stats_summary = self._build_column_stats_summary(column_stats)

            # AQP cubes (TQA only, or tables large enough to benefit)
            aqp_cubes = {}
            if benchmark == 'tqa' and row_count > 1000 and AQPOperators.is_available():
                numeric_cols = self._identify_numeric_columns(columns, column_stats)
                cond_cols = self._identify_condition_columns(columns, column_stats)
                for agg_col in numeric_cols:
                    try:
                        artifacts = AQPOperators.build_artifacts(
                            conn, table_name, agg_col, cond_cols,
                            sample_rate=0.1, max_sample_rows=50000
                        )
                        if artifacts:
                            aqp_cubes[agg_col] = artifacts
                    except Exception:
                        continue

            # Tables info (for compatibility with sampling_package)
            tables_info = {table_name: {'row_count': row_count, 'columns': columns}}

            cache = {
                'db_path': db_path,
                'table_name': table_name,
                'tables_info': tables_info,
                'row_count': row_count,
                'columns': columns,
                'column_stats': column_stats,
                'column_stats_summary': column_stats_summary,
                'schema_str': schema_str,
                'sample_df': sample_df,
                'skip_sampling': skip_sampling,
                'aqp_cubes': aqp_cubes,
                'benchmark': benchmark,
            }

            with open(cache_path, 'wb') as f:
                pickle.dump(cache, f)
            return cache
        finally:
            conn.close()

    def _load_cache(self, cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    def get_cache(self, db_path, table_name=None):
        """Retrieve a pre-built cache, or None if not found."""
        cache_path = self._cache_path(db_path, table_name)
        if os.path.exists(cache_path):
            return self._load_cache(cache_path)
        return None

    def build_batch(self, tasks, benchmark=None):
        """
        Pre-build caches for all unique tables in a task list.
        Deduplicates by (db_path, table_name).
        """
        seen = set()
        built = 0
        for task in tasks:
            db_path = task.get('db_path')
            table_name = task.get('table_name')
            if not db_path:
                continue
            key = (os.path.abspath(db_path), table_name or '')
            if key in seen:
                continue
            seen.add(key)
            try:
                self.build_cache(db_path, table_name, benchmark=benchmark)
                built += 1
            except Exception:
                continue
        return built


if __name__ == '__main__':
    import argparse
    import time

    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.join(CURRENT_DIR, '..', '..')
    AUTOPREP_PATH = os.path.join(PROJECT_ROOT, 'AutoPrep')
    AQPP_PATH = os.path.join(PROJECT_ROOT, 'aqppp', 'aqppp')
    for _p in [AUTOPREP_PATH, PROJECT_ROOT, AQPP_PATH, os.path.join(CURRENT_DIR, '..')]:
        if _p not in sys.path:
            sys.path.insert(0, _p)

    from experiment_multi import (
        load_tqabench_tasks, load_ltb_tasks, load_db_tasks,
        load_wikitq_tasks_wrapper, load_wikitq4k_tasks_wrapper,
    )

    p = argparse.ArgumentParser(description='Pre-build table caches (run independently before experiments)')
    p.add_argument('--benchmark', choices=['tqa', 'ltb', 'databench', 'wikitq', 'wikitq4k'], required=True)
    p.add_argument('--scale', default='32k')
    p.add_argument('--qtype', default=None)
    p.add_argument('--ltb_root', default=r'C:/Users/11326/Desktop/Data agent/LongTableBench')
    p.add_argument('--split', default='single', choices=['single', 'multi'])
    p.add_argument('--databench_split', default='semeval_test',
                   choices=['train', 'semeval_train', 'semeval_dev', 'semeval_test'])
    p.add_argument('--databench_cache', default=None)
    p.add_argument('--wikitq_root', default=r'C:/Users/11326/Desktop/Data agent/ReAcTable/dataset/WikiTableQuestions')
    p.add_argument('--wikitq_split', default='unseen', choices=['unseen', 'seen'])
    p.add_argument('--wikitq4k_root', default=r'C:/Users/11326/Desktop/Data agent/AixelAsk/dataset/WikiTQ-4k')
    p.add_argument('--wikitq4k_split', default='all', choices=['train', 'valid', 'test', 'test&valid', 'all'])
    p.add_argument('--samples', type=int, default=999999, help='Max tasks to scan for tables')
    p.add_argument('--cache_dir', default=None, help='Cache output directory (default: QAQP/.table_cache)')
    args = p.parse_args()

    # Load tasks to discover all tables
    if args.benchmark == 'tqa':
        tasks = load_tqabench_tasks(scale=args.scale, limit=args.samples, qtype_filter=args.qtype)
    elif args.benchmark == 'ltb':
        tasks = load_ltb_tasks(ltb_root=args.ltb_root, split=args.split, scale=args.scale, limit=args.samples)
    elif args.benchmark == 'databench':
        tasks = load_db_tasks(split=args.databench_split, limit=args.samples, cache_dir=args.databench_cache)
    elif args.benchmark == 'wikitq':
        tasks = load_wikitq_tasks_wrapper(wikitq_root=args.wikitq_root, split=args.wikitq_split, limit=args.samples)
    elif args.benchmark == 'wikitq4k':
        tasks = load_wikitq4k_tasks_wrapper(wikitq4k_root=args.wikitq4k_root, split=args.wikitq4k_split, limit=args.samples)

    print(f'Loaded {len(tasks)} tasks, scanning for unique tables...')

    cache = TablePreCache(cache_dir=args.cache_dir)
    t0 = time.time()
    n_built = cache.build_batch(tasks, benchmark=args.benchmark)
    elapsed = time.time() - t0

    print(f'Done. Built/loaded caches for {n_built} unique tables in {elapsed:.1f}s')
    print(f'Cache dir: {cache.cache_dir}')
