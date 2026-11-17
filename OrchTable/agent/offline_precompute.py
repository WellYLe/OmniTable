"""
Offline pre-computation for the OrchTable Sampler.
Generates .presam.pkl files containing column_stats, schema, and pre-sampled rows.
These are question-agnostic and can be computed once per database.

Usage:
    python offline_precompute.py <db_path> [--output-dir <dir>]
    python offline_precompute.py --batch <dir_containing_dbs> [--output-dir <dir>]
"""
import os
import sqlite3
import pickle
import argparse
import hashlib
import pandas as pd
import numpy as np

UNIFORM_BUDGET = 500
FULL_TABLE_THRESHOLD = 2000
STRATIFIED_MAX_ROWS = 150
EXTREMES_PER_COL = 20
LOW_CARDINALITY_THRESHOLD = 30


def get_tables_info(conn):
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cur.fetchall()]
    info = {}
    for t in tables:
        try:
            cur.execute(f'SELECT COUNT(*) FROM "{t}"')
            row_count = cur.fetchone()[0]
            cur.execute(f'PRAGMA table_info("{t}")')
            columns = [(str(r[1]).replace('\n', ' ').replace('\xa0', ' '), r[2] if r[2] else 'TEXT')
                       for r in cur.fetchall()]
            info[t] = {'row_count': row_count, 'columns': columns}
        except Exception:
            continue
    return info


def compute_column_stats(conn, table_name, columns, row_count):
    """Compute full statistics for all columns."""
    stats = {}
    cur = conn.cursor()
    NUMERIC_TYPES = ('INTEGER', 'REAL', 'NUMERIC', 'FLOAT', 'DOUBLE', 'INT', 'BIGINT')

    BATCH_SIZE = 20
    for batch_start in range(0, len(columns), BATCH_SIZE):
        batch = columns[batch_start:batch_start + BATCH_SIZE]

        # Batch: nunique + null_count
        agg_parts = []
        for col_name, _ in batch:
            agg_parts.append(f'COUNT(DISTINCT "{col_name}")')
            agg_parts.append(f'SUM(CASE WHEN "{col_name}" IS NULL THEN 1 ELSE 0 END)')
        try:
            sql = f'SELECT COUNT(*), {", ".join(agg_parts)} FROM "{table_name}"'
            cur.execute(sql)
            row = cur.fetchone()
            total = row[0]
            for i, (col_name, col_type) in enumerate(batch):
                nunique = row[1 + i * 2]
                null_count = row[2 + i * 2]
                stats[col_name] = {'type': col_type, 'total': total,
                                   'nunique': nunique, 'null_count': null_count}
        except Exception:
            for col_name, col_type in batch:
                try:
                    cur.execute(f'SELECT COUNT(*), COUNT(DISTINCT "{col_name}"), '
                                f'SUM(CASE WHEN "{col_name}" IS NULL THEN 1 ELSE 0 END) '
                                f'FROM "{table_name}"')
                    total, nunique, null_count = cur.fetchone()
                    stats[col_name] = {'type': col_type, 'total': total,
                                       'nunique': nunique, 'null_count': null_count}
                except Exception as e:
                    stats[col_name] = {'type': col_type, 'error': str(e)}

        # Numeric stats
        numeric_batch = [(c, t) for c, t in batch if t.upper() in NUMERIC_TYPES]
        if numeric_batch:
            num_parts = []
            for col_name, _ in numeric_batch:
                num_parts.append(f'MIN("{col_name}"), MAX("{col_name}"), AVG("{col_name}")')
            try:
                sql = f'SELECT {", ".join(num_parts)} FROM "{table_name}"'
                cur.execute(sql)
                row = cur.fetchone()
                for i, (col_name, _) in enumerate(numeric_batch):
                    mn, mx, avg_val = row[i * 3], row[i * 3 + 1], row[i * 3 + 2]
                    if mn is not None:
                        stats[col_name]['min'] = mn
                        stats[col_name]['max'] = mx
                        stats[col_name]['mean'] = round(avg_val, 4) if avg_val else None
            except Exception:
                pass

    # Sample values + top values
    for col_name, col_type in columns:
        col_stats = stats.get(col_name, {'type': col_type})
        try:
            cur.execute(f'SELECT DISTINCT "{col_name}" FROM "{table_name}" '
                        f'WHERE "{col_name}" IS NOT NULL LIMIT 5')
            raw = [str(r[0]) for r in cur.fetchall()]
            col_stats['sample_values'] = [v for v in raw
                                          if not v.startswith("b'") and not v.startswith('b"')]
        except Exception:
            col_stats['sample_values'] = []

        nunique = col_stats.get('nunique', 0)
        if nunique and nunique < 100 and col_type.upper() not in NUMERIC_TYPES:
            try:
                cur.execute(f'SELECT "{col_name}", COUNT(*) as cnt FROM "{table_name}" '
                            f'WHERE "{col_name}" IS NOT NULL '
                            f'GROUP BY "{col_name}" ORDER BY cnt DESC LIMIT 5')
                top_values = [(str(r[0]), r[1]) for r in cur.fetchall()]
                if top_values:
                    col_stats['top_values'] = top_values
            except Exception:
                pass

        stats[col_name] = col_stats

    return stats


def build_schema_string(table_name, row_count, columns, column_stats):
    lines = [f'Table: {table_name} ({row_count} rows)', 'Columns:']
    for col_name, col_type in columns:
        stat = column_stats.get(col_name, {})
        parts = [f'  - {col_name} ({col_type})']
        if 'sample_values' in stat:
            samples = stat['sample_values'][:3]
            parts.append(f': e.g., {", ".join(samples)}')
        lines.append(''.join(parts))
    return '\n'.join(lines)


def build_column_stats_summary(column_stats):
    parts = []
    for col, stats in column_stats.items():
        info = f'{col}({stats.get("type", "?")})'
        if 'min' in stats:
            info += f', min={stats["min"]}, max={stats["max"]}'
            if stats.get('mean') is not None:
                info += f', mean={stats["mean"]}'
        if stats.get('nunique'):
            info += f', {stats["nunique"]} unique'
        if stats.get('top_values'):
            top_str = ', '.join(f'{v}({c})' for v, c in stats['top_values'][:3])
            info += f', top=[{top_str}]'
        parts.append(info)
    return '; '.join(parts)


def sample_uniform(conn, table_name, columns, row_count, budget=UNIFORM_BUDGET):
    """Random sample of `budget` rows with all columns."""
    if row_count <= budget:
        return pd.read_sql(f'SELECT * FROM "{table_name}"', conn)
    return pd.read_sql(f'SELECT * FROM "{table_name}" ORDER BY RANDOM() LIMIT {budget}', conn)


def sample_stratified(conn, table_name, columns, column_stats):
    """Stratified samples for low-cardinality columns."""
    NUMERIC_TYPES = ('INTEGER', 'REAL', 'NUMERIC', 'FLOAT', 'DOUBLE', 'INT', 'BIGINT')
    results = {}

    for col_name, col_type in columns:
        if col_type.upper() in NUMERIC_TYPES:
            continue
        stats = column_stats.get(col_name, {})
        nunique = stats.get('nunique', 0)
        if not nunique or nunique > LOW_CARDINALITY_THRESHOLD:
            continue

        try:
            cur = conn.cursor()
            cur.execute(f'SELECT "{col_name}", COUNT(*) as cnt FROM "{table_name}" '
                        f'WHERE "{col_name}" IS NOT NULL '
                        f'GROUP BY "{col_name}" ORDER BY cnt DESC LIMIT {LOW_CARDINALITY_THRESHOLD}')
            groups = cur.fetchall()

            per_group = max(3, STRATIFIED_MAX_ROWS // max(len(groups), 1))
            parts = []
            for grp_val, _ in groups:
                sql = f'SELECT * FROM "{table_name}" WHERE "{col_name}" = ? LIMIT {per_group}'
                part = pd.read_sql(sql, conn, params=[grp_val])
                parts.append(part)

            if parts:
                df = pd.concat(parts, ignore_index=True).head(STRATIFIED_MAX_ROWS)
                results[col_name] = df
        except Exception:
            continue

    return results


def sample_extremes(conn, table_name, columns, column_stats):
    """Extreme value samples for numeric columns."""
    NUMERIC_TYPES = ('INTEGER', 'REAL', 'NUMERIC', 'FLOAT', 'DOUBLE', 'INT', 'BIGINT')
    results = {}
    half = EXTREMES_PER_COL // 2

    for col_name, col_type in columns:
        if col_type.upper() not in NUMERIC_TYPES:
            continue
        stats = column_stats.get(col_name, {})
        if 'min' not in stats:
            continue

        try:
            top_df = pd.read_sql(
                f'SELECT * FROM "{table_name}" WHERE "{col_name}" IS NOT NULL '
                f'ORDER BY "{col_name}" DESC LIMIT {half}', conn)
            bot_df = pd.read_sql(
                f'SELECT * FROM "{table_name}" WHERE "{col_name}" IS NOT NULL '
                f'ORDER BY "{col_name}" ASC LIMIT {half}', conn)
            combined = pd.concat([top_df, bot_df], ignore_index=True).drop_duplicates()
            if len(combined) > 0:
                results[col_name] = combined
        except Exception:
            continue

    return results


def precompute_table(conn, table_name, row_count, columns):
    """Pre-compute all offline artifacts for a single table."""
    print(f'  Computing column_stats for {table_name} ({row_count} rows, {len(columns)} cols)...')
    col_stats = compute_column_stats(conn, table_name, columns, row_count)

    schema_str = build_schema_string(table_name, row_count, columns, col_stats)
    stats_summary = build_column_stats_summary(col_stats)

    print(f'  Sampling uniform ({min(UNIFORM_BUDGET, row_count)} rows)...')
    uniform_df = sample_uniform(conn, table_name, columns, row_count)

    full_table = None
    if row_count <= FULL_TABLE_THRESHOLD:
        print(f'  Small table: caching full {row_count} rows...')
        full_table = pd.read_sql(f'SELECT * FROM "{table_name}"', conn)

    print(f'  Sampling stratified...')
    stratified = sample_stratified(conn, table_name, columns, col_stats)

    print(f'  Sampling extremes...')
    extremes = sample_extremes(conn, table_name, columns, col_stats)

    # Normalize column names
    for df in [uniform_df, full_table] + list(stratified.values()) + list(extremes.values()):
        if df is not None:
            df.columns = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in df.columns]

    return {
        'table_name': table_name,
        'row_count': row_count,
        'columns': columns,
        'column_stats': col_stats,
        'schema_string': schema_str,
        'column_stats_summary': stats_summary,
        'uniform_sample': uniform_df,
        'full_table': full_table,
        'stratified_samples': stratified,
        'extremes': extremes,
    }


def precompute_db(db_path, output_dir=None, table_name=None):
    """Pre-compute for all tables (or a specific table) in a database."""
    if output_dir is None:
        output_dir = os.path.dirname(db_path)

    conn = sqlite3.connect(db_path)
    tables_info = get_tables_info(conn)

    if table_name:
        if table_name not in tables_info:
            print(f'Table {table_name} not found in {db_path}')
            conn.close()
            return
        tables_to_process = {table_name: tables_info[table_name]}
    else:
        tables_to_process = tables_info

    for tname, tinfo in tables_to_process.items():
        print(f'Processing: {db_path} -> {tname}')
        presam = precompute_table(conn, tname, tinfo['row_count'], tinfo['columns'])
        presam['db_path'] = db_path
        presam['tables_info'] = tables_info

        # Output path: same dir as db, named <db_hash>_<table>.presam.pkl
        db_hash = hashlib.md5(os.path.basename(db_path).encode()).hexdigest()[:8]
        out_name = f'{db_hash}_{tname}.presam.pkl'
        out_path = os.path.join(output_dir, out_name)

        with open(out_path, 'wb') as f:
            pickle.dump(presam, f)
        print(f'  Saved: {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB)')

    conn.close()


def precompute_batch(db_dir, output_dir=None):
    """Pre-compute for all .db files in a directory (recursive)."""
    if output_dir is None:
        output_dir = os.path.join(db_dir, '.presam_cache')
    os.makedirs(output_dir, exist_ok=True)

    db_files = []
    for root, dirs, files in os.walk(db_dir):
        for f in files:
            if f.endswith('.db') or f.endswith('.sqlite'):
                db_files.append(os.path.join(root, f))

    print(f'Found {len(db_files)} database files')
    for db_path in sorted(db_files):
        try:
            precompute_db(db_path, output_dir)
        except Exception as e:
            print(f'  ERROR: {e}')

    print(f'\nDone. Output dir: {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Offline pre-computation for the OrchTable Sampler')
    parser.add_argument('path', help='Path to .db file or directory (with --batch)')
    parser.add_argument('--batch', action='store_true', help='Process all .db files in directory')
    parser.add_argument('--output-dir', help='Output directory for .presam.pkl files')
    parser.add_argument('--table', help='Specific table name to process')
    args = parser.parse_args()

    if args.batch:
        precompute_batch(args.path, args.output_dir)
    else:
        precompute_db(args.path, args.output_dir, args.table)


def precompute_tasks(tasks, output_dir=None):
    """
    Pre-compute .presam.pkl for all unique db_path in a task list.
    Designed to be called after load_*_tasks() and before run_experiment().

    Args:
        tasks: list of task dicts (each must have 'db_path' and optionally 'table_name')
        output_dir: where to write .presam.pkl files (default: same dir as each db)
    """
    seen = set()
    db_list = []
    for t in tasks:
        db_path = t.get('db_path')
        table_name = t.get('table_name')
        key = (db_path, table_name)
        if db_path and key not in seen:
            seen.add(key)
            db_list.append((db_path, table_name))

    print(f'[presam] Pre-computing for {len(db_list)} unique databases...')
    for db_path, table_name in db_list:
        try:
            out = output_dir or os.path.dirname(db_path)
            precompute_db(db_path, out, table_name)
        except Exception as e:
            print(f'[presam] ERROR on {db_path}: {e}')

    print(f'[presam] Done. {len(db_list)} databases processed.')
