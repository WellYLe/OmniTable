"""
OmniTableSampler: First agent in the pipeline.
Analyzes the question, computes column statistics, samples rows, and builds AQP artifacts.
Works directly on SQLite databases for large tables.
"""
import os
import time
import json
import re
import sqlite3
import math
import random
import pickle
import hashlib
import pandas as pd
import numpy as np

from .base_agent import Agent
from ..global_values import LLM_NAME, DEFAULT_ROW_CUT, cut_log

from .aqp_ops import AQPOperators
from ..prompt.sampler_prompt import DEMO_SAMPLER, QUERY_SAMPLER


class OmniTableSampler(Agent):
    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/omnitable_log', logger_file='omnitable.log'):
        super().__init__(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file, agent_name='sampler')
        self._presam_cache = {}

    def _strip_json(self, response: str) -> str:
        if not isinstance(response, str):
            return ''
        raw = response.strip()
        if "```json" in raw:
            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in raw:
            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
        return raw

    def _get_tables_info(self, conn):
        """List all tables and their row counts in the database."""
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [r[0] for r in cur.fetchall()]
        info = {}
        for t in tables:
            try:
                cur.execute(f'SELECT COUNT(*) FROM "{t}"')
                row_count = cur.fetchone()[0]
                cur.execute(f'PRAGMA table_info("{t}")')
                columns = [(r[1], r[2]) for r in cur.fetchall()]
                info[t] = {'row_count': row_count, 'columns': columns}
            except Exception:
                continue
        return info

    def _compute_column_stats(self, conn, table_name, columns, row_count=None):
        """Compute statistics for each column via SQL."""
        stats = {}
        cur = conn.cursor()

        # For large tables/views, use an in-memory sample to avoid repeated full-table scans
        SAMPLE_THRESHOLD = 100_000
        sample_df = None
        if row_count and row_count > SAMPLE_THRESHOLD:
            try:
                sample_df = pd.read_sql(
                    f'SELECT * FROM "{table_name}" LIMIT 10000', conn)
            except Exception:
                sample_df = None

        for col_name, col_type in columns:
            try:
                col_stats = {'type': col_type}

                if sample_df is not None and col_name in sample_df.columns:
                    # Compute stats from in-memory sample
                    s = sample_df[col_name]
                    col_stats['total'] = row_count
                    col_stats['nunique'] = int(s.nunique())
                    col_stats['null_count'] = int(s.isna().sum())
                    numeric = pd.to_numeric(s, errors='coerce')
                    if numeric.notna().sum() > 0:
                        col_stats['min'] = float(numeric.min())
                        col_stats['max'] = float(numeric.max())
                        col_stats['mean'] = round(float(numeric.mean()), 4)
                    raw_samples = [str(v) for v in s.dropna().unique()[:5].tolist()]
                    col_stats['sample_values'] = [v for v in raw_samples if not v.startswith("b'") and not v.startswith('b"')]
                else:
                    # Small table: use SQL directly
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

                    cur.execute(f'SELECT DISTINCT "{col_name}" FROM "{table_name}" '
                                f'WHERE "{col_name}" IS NOT NULL LIMIT 5')
                    raw_samples = [str(r[0]) for r in cur.fetchall()]
                    col_stats['sample_values'] = [v for v in raw_samples if not v.startswith("b'") and not v.startswith('b"')]

                stats[col_name] = col_stats
            except Exception as e:
                stats[col_name] = {'type': col_type, 'error': str(e)}
        return stats

    def _analyze_question_cache_path(self, question, schema_str):
        key = hashlib.md5(f'{question}|{schema_str}'.encode()).hexdigest()[:12]
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.analysis_cache')
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f'{key}.json')

    def _analyze_question(self, question, schema_str):
        """Use LLM to analyze the question type and relevant columns."""
        cache_path = self._analyze_question_cache_path(question, schema_str)
        if os.path.exists(cache_path):
            with open(cache_path, 'r', encoding='utf-8') as f:
                self.logger.log_message(msg=f'Analysis loaded from cache: {cache_path}')
                return json.load(f)

        prompt = DEMO_SAMPLER + '\n\n' + QUERY_SAMPLER.format(
            schema=schema_str,
            question=question,
            error='None'
        )
        self.logger.log_message(line_limit=cut_log, level='debug',
            msg=f'[LLM Request] Caller: Sampler._analyze_question\nQuery Prompt: {prompt[-500:]}')
        raw = self.gpt.query(prompt)
        self.logger.log_message(line_limit=False, level='debug',
            msg=f'[LLM Response]\nSampler Analysis: {raw}')
        try:
            result = json.loads(self._strip_json(raw))
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(result, f)
            return result
        except Exception:
            return {
                'question_type': 'unknown',
                'relevant_columns': [],
                'aggregation_column': None,
                'filter_columns': [],
                'filter_hint': None,
                'needs_aqp': False,
                'sampling_strategy': 'uniform_sample',
                'explanation': 'Failed to parse LLM analysis'
            }

    def _sample_rows(self, conn, table_name, question_analysis, columns, budget=200):
        """Sample rows based on question analysis with proper stratified sampling."""
        try:
            relevant_cols = question_analysis.get('relevant_columns', [])
            col_names = [c[0] for c in columns]
            select_cols = [c for c in relevant_cols if c in col_names]
            if not select_cols:
                select_cols = col_names[:10]

            cols_sql = ', '.join([f'"{c}"' for c in select_cols])
            strategy = question_analysis.get('sampling_strategy', 'uniform_sample')
            filter_hint = question_analysis.get('filter_hint')

            if strategy == 'filter_first' and filter_hint:
                try:
                    # Strip inline comments like "(assuming ...)" that LLM sometimes appends
                    clean_hint = re.sub(r'\s*\([^)]*\)', '', filter_hint).strip()
                    sql = f'SELECT {cols_sql} FROM "{table_name}" WHERE {clean_hint} LIMIT {budget}'
                    df = pd.read_sql(sql, conn)
                    if len(df) > 0:
                        self.logger.log_message(msg=f'filter_first: got {len(df)} rows')
                        return df
                except Exception as e:
                    self.logger.log_message(level='debug', msg=f'filter_first failed: {e}')

            if strategy == 'stratified_on_filter' and question_analysis.get('filter_columns'):
                filter_col = question_analysis['filter_columns'][0]
                if filter_col in col_names:
                    try:
                        cur = conn.cursor()
                        # Get group counts for proportional allocation
                        cur.execute(f'SELECT "{filter_col}", COUNT(*) as cnt FROM "{table_name}" '
                                    f'GROUP BY "{filter_col}" ORDER BY cnt DESC LIMIT 50')
                        groups = cur.fetchall()
                        total_in_groups = sum(g[1] for g in groups)

                        parts = []
                        for grp_val, grp_count in groups:
                            # Weighted budget allocation: proportional to group size
                            # with a minimum of 3 rows per group to ensure representation
                            weight = grp_count / max(total_in_groups, 1)
                            n_alloc = max(3, int(budget * weight))
                            n = min(n_alloc, grp_count)
                            sql = (f'SELECT {cols_sql} FROM "{table_name}" '
                                   f'WHERE "{filter_col}" = ? LIMIT {n}')
                            part = pd.read_sql(sql, conn, params=[grp_val])
                            parts.append(part)

                        if parts:
                            df = pd.concat(parts, ignore_index=True)
                            self.logger.log_message(msg=f'stratified: {len(groups)} groups, {len(df)} rows')
                            return df.head(budget)
                    except Exception as e:
                        self.logger.log_message(level='debug', msg=f'stratified sampling failed: {e}')

            # Default: uniform sample (no ORDER BY RANDOM — too slow on large views)
            sql = f'SELECT {cols_sql} FROM "{table_name}" LIMIT {budget}'
            df = pd.read_sql(sql, conn)
            return df
        except Exception as e:
            self.logger.log_message(level='error', msg=f'Sampling error: {e}')
            sql = f'SELECT * FROM "{table_name}" LIMIT {budget}'
            return pd.read_sql(sql, conn)

    def _build_schema_string(self, table_name, row_count, columns, column_stats):
        """Build a schema string for the LLM prompt."""
        lines = [f'Table: {table_name} ({row_count} rows)', 'Columns:']
        for col_name, col_type in columns:
            stat = column_stats.get(col_name, {})
            parts = [f'  - {col_name} ({col_type})']
            if 'sample_values' in stat:
                samples = stat['sample_values'][:3]
                parts.append(f': e.g., {", ".join(samples)}')
            lines.append(''.join(parts))
        return '\n'.join(lines)

    def _build_column_stats_summary(self, column_stats):
        """Build a compact column stats string for Reasoner."""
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

    def _build_sample_rows_string(self, sample_df, max_rows=10, relevant_columns=None):
        """Build a sample rows string for Reasoner prompt."""
        lines = []
        display = sample_df.head(max_rows)
        if relevant_columns:
            show_cols = [c for c in relevant_columns if c in display.columns]
            if show_cols:
                display = display[show_cols]
        for idx, row in display.iterrows():
            parts = [f'{col}={row[col]}' for col in display.columns]
            lines.append(f'  row {idx + 1}: {" | ".join(parts)}')
        if len(sample_df) > max_rows:
            lines.append(f'  ... ({len(sample_df)} rows total)')
        return '\n'.join(lines)

    # ── Entity-context matching (helps Executor see exact values) ──────────

    @staticmethod
    def _lcs_ratio(entity, candidate):
        """Compute LCS length / len(entity). Space-optimized DP."""
        entity = entity.lower().replace(' ', '')
        candidate = candidate.lower().replace(' ', '')
        m, n = len(entity), len(candidate)
        if m == 0:
            return 0.0
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                if entity[i - 1] == candidate[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(prev[j], curr[j - 1])
            prev = curr
        return prev[n] / m

    def _extract_entities(self, question, question_analysis):
        """Extract entity values from question for row matching.

        Returns list of (entity_text, target_column_or_None).
        """
        entities = []
        seen = set()

        filter_hint = question_analysis.get('filter_hint') or ''
        # col = 'value'
        for m in re.finditer(r"(\w[\w\s]*?)\s*=\s*'([^']+)'", filter_hint):
            col, val = m.group(1).strip(), m.group(2).strip()
            if val.lower() not in seen and len(val) >= 2:
                entities.append((val, col))
                seen.add(val.lower())
        # col IN ('v1', 'v2', ...)
        for m in re.finditer(r"(\w[\w\s]*?)\s+IN\s*\(([^)]+)\)", filter_hint, re.IGNORECASE):
            col = m.group(1).strip()
            for v in re.findall(r"'([^']+)'", m.group(2)):
                if v.lower() not in seen and len(v) >= 2:
                    entities.append((v, col))
                    seen.add(v.lower())
        # col LIKE '%value%'
        for m in re.finditer(r"(\w[\w\s]*?)\s+LIKE\s+'%([^']+)%'", filter_hint, re.IGNORECASE):
            col, val = m.group(1).strip(), m.group(2).strip()
            if val.lower() not in seen and len(val) >= 2:
                entities.append((val, col))
                seen.add(val.lower())

        # Regex fallback on question text
        # Quoted strings
        for m in re.finditer(r"""['"“”]([^'"“”]{2,})['"“”]""", question):
            val = m.group(1).strip()
            if val.lower() not in seen and len(val) >= 2:
                entities.append((val, None))
                seen.add(val.lower())
        # Capitalized multi-word phrases (e.g. "San Francisco", "Delta Air Lines")
        for m in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', question):
            val = m.group(1).strip()
            if val.lower() not in seen and len(val) >= 2:
                entities.append((val, None))
                seen.add(val.lower())

        # Filter out pure numbers and very common words
        _STOP = {'the', 'what', 'which', 'where', 'when', 'how', 'many', 'much',
                 'does', 'true', 'false', 'none', 'null'}
        entities = [(e, c) for e, c in entities
                    if not re.fullmatch(r'-?\d+\.?\d*', e) and e.lower() not in _STOP]
        return entities

    def _find_zoom_rows(self, conn, table_name, columns, entities, relevant_columns, max_rows=20):
        """Find rows containing entities via SQL LIKE, rank by LCS if needed."""
        if not entities:
            return None

        col_names = [c[0] for c in columns]
        text_cols = [c[0] for c in columns if c[1].upper() in
                     ('TEXT', 'VARCHAR', 'CHAR', 'NVARCHAR', 'CLOB', '')]

        # Determine select columns
        select_cols = [c for c in relevant_columns if c in col_names]
        if not select_cols:
            select_cols = col_names[:10]
        cols_sql = ', '.join([f'"{c}"' for c in select_cols])

        per_entity_limit = max(5, max_rows // max(len(entities), 1))
        parts = []

        for entity_text, target_col in entities:
            # Determine which columns to search
            if target_col and target_col in col_names:
                search_cols = [target_col]
            else:
                search_cols = text_cols[:5]

            for scol in search_cols:
                try:
                    sql = (f'SELECT {cols_sql} FROM "{table_name}" '
                           f'WHERE "{scol}" LIKE ? LIMIT ?')
                    param = f'%{entity_text}%'
                    df_part = pd.read_sql(sql, conn, params=[param, per_entity_limit])
                    if len(df_part) > 0:
                        parts.append(df_part)
                        break  # found matches in this column, move to next entity
                except Exception:
                    continue

        if not parts:
            return None

        result = pd.concat(parts, ignore_index=True).drop_duplicates()

        # If too many rows, rank by max LCS ratio and take top
        if len(result) > max_rows:
            scores = []
            for _, row in result.iterrows():
                row_score = 0.0
                for entity_text, _ in entities:
                    for col in select_cols:
                        cell = str(row.get(col, ''))
                        if cell and cell.lower() != 'nan':
                            ratio = self._lcs_ratio(entity_text, cell)
                            row_score = max(row_score, ratio)
                scores.append(row_score)
            result = result.assign(_zoom_score=scores)
            result = result.nlargest(max_rows, '_zoom_score').drop(columns=['_zoom_score'])

        return result

    def _build_entity_context(self, conn, table_name, columns, question, question_analysis, relevant_columns):
        """Build entity-context string: rows matching question entities."""
        entities = self._extract_entities(question, question_analysis)
        if not entities:
            return None

        zoom_df = self._find_zoom_rows(conn, table_name, columns, entities, relevant_columns)
        if zoom_df is None or len(zoom_df) == 0:
            return None

        from .base_agent import df_to_cotable_old
        cotable_str = df_to_cotable_old(zoom_df, cut_line=20)

        return (
            "Entity-matched rows from the database (use exact values for SQL WHERE clauses):\n"
            "/*\n"
            f"{cotable_str}\n"
            "*/"
        )

    @staticmethod
    def _aqp_cache_path(db_path, table_name, agg_col, cond_cols, filter_hint=None, max_sample_rows=50000):
        info = os.stat(db_path)
        key = f'uniform-v3|{db_path}|{info.st_size}|{info.st_mtime_ns}|{table_name}|{agg_col}|{sorted(cond_cols)}|{max_sample_rows}'
        h = hashlib.md5(key.encode()).hexdigest()[:12]
        cache_dir = os.path.join(os.path.dirname(db_path), '.aqp_cache')
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f'{h}.pkl')

    def _dynamic_budget(self, row_count):
        """Determine sample size based on table row count."""
        if row_count <= 1_000:
            return row_count
        elif row_count <= 10_000:
            return min(row_count, 1_000)
        elif row_count <= 100_000:
            return 2_000
        elif row_count <= 1_000_000:
            return 5_000
        else:
            return 10_000

    def process(self, db_path, question, table_name=None, budget=None, aqp_max_rows=50000,
                answer_type='free_form', deterministic_analysis=False):
        """
        Main entry point. Analyze question, compute stats, sample rows, build AQP artifacts.

        Args:
            db_path: Path to SQLite database file
            question: The question string
            table_name: Specific table to use (if None, uses LLM to select or falls back to largest)
            budget: Number of rows to sample

        Returns:
            sampling_package dict
        """
        self.logger.log_message(msg=f'Sampling for question: {question}')

        conn = sqlite3.connect(db_path)
        try:
            # Get table info
            tables_info = self._get_tables_info(conn)
            if not tables_info:
                raise ValueError(f'No tables found in {db_path}')

            # Select main table
            if table_name:
                main_table = table_name
                # Get columns and row count directly for the specified table/view
                cur = conn.cursor()
                cur.execute(f'SELECT COUNT(*) FROM "{main_table}"')
                row_count = cur.fetchone()[0]
                cur.execute(f'PRAGMA table_info("{main_table}")')
                pragma_rows = cur.fetchall()
                if not pragma_rows:
                    # view: use table_xinfo or fallback via SELECT
                    tmp_df = pd.read_sql(f'SELECT * FROM "{main_table}" LIMIT 1', conn)
                    columns = [(c, 'TEXT') for c in tmp_df.columns]
                else:
                    columns = [(r[1], r[2] if r[2] else 'TEXT') for r in pragma_rows]
                # Normalize column names: replace \n and \xa0 with space
                columns = [(str(c).replace('\n', ' ').replace('\xa0', ' '), t) for c, t in columns]
                tinfo = {'row_count': row_count, 'columns': columns}
                tables_info[main_table] = tinfo
            elif len(tables_info) == 1:
                main_table = list(tables_info.keys())[0]
            else:
                # Multi-table: use LLM to identify the relevant table
                main_table = self._select_table_via_llm(tables_info, question)
                if main_table is None:
                    # Fallback to largest table
                    main_table = max(tables_info, key=lambda t: tables_info[t]['row_count'])

            tinfo = tables_info[main_table]
            columns = tinfo['columns']
            row_count = tinfo['row_count']
            self.logger.log_message(msg=f'Main table: {main_table}, rows: {row_count}, cols: {len(columns)}')

            # Compute column statistics
            column_stats = self._compute_column_stats(conn, main_table, columns, row_count=row_count)

            # Build schema string and analyze question
            schema_str = self._build_schema_string(main_table, row_count, columns, column_stats)
            if deterministic_analysis:
                from .rule_analyzer import RuleAnalyzer
                question_analysis = RuleAnalyzer().analyze(question, columns, column_stats, row_count)
            else:
                question_analysis = self._analyze_question(question, schema_str)
            self.logger.log_message(msg=f'Question analysis: {json.dumps(question_analysis, ensure_ascii=False)}')

            # Dynamic budget based on table size
            if budget is None:
                budget = self._dynamic_budget(row_count)

            # Small tables: always full scan regardless of external budget
            if row_count <= 2000 and budget < row_count:
                budget = row_count
                question_analysis['sampling_strategy'] = 'full_scan'

            # For multi-value enumeration questions, full scan is required to avoid missing rows
            _FULL_SCAN_QTYPES = {'fcm', 'ekf', 'bcf'}
            _qtype_hint = question_analysis.get('question_type', '').lower()
            if _qtype_hint in _FULL_SCAN_QTYPES or question_analysis.get('sampling_strategy') == 'full_scan':
                budget = row_count
                question_analysis['sampling_strategy'] = 'full_scan'

            # For list-type questions that don't need AQP, use full scan for small-medium tables
            if answer_type == 'list' and not question_analysis.get('needs_aqp', False):
                if row_count <= 50000 and budget < row_count:
                    budget = row_count
                    question_analysis['sampling_strategy'] = 'full_scan'

            # Sample rows
            sample_df = self._sample_rows(conn, main_table, question_analysis, columns, budget)
            self.logger.log_message(msg=f'Sampled {len(sample_df)} rows (budget={budget})')

            # Build AQP artifacts if needed (with disk cache)
            aqp_artifacts = None
            if question_analysis.get('needs_aqp') and AQPOperators.is_available():
                agg_col = question_analysis.get('aggregation_column')
                cond_cols = question_analysis.get('filter_columns', [])
                col_names = [c[0] for c in columns]
                import re as _re
                agg_cols_in_expr = _re.findall(r'\b([a-zA-Z_]\w*)\b', agg_col) if agg_col else []
                col_check = agg_col in col_names or any(c in col_names for c in agg_cols_in_expr)
                if agg_col and col_check:
                    filter_hint = question_analysis.get('filter_hint')
                    cache_path = self._aqp_cache_path(db_path, main_table, agg_col, cond_cols, filter_hint, aqp_max_rows)
                    if os.path.exists(cache_path):
                        with open(cache_path, 'rb') as f:
                            aqp_artifacts = pickle.load(f)
                        self.logger.log_message(msg=f'AQP artifacts loaded from cache: {cache_path}')
                    else:
                        aqp_artifacts = AQPOperators.build_artifacts(
                            conn, main_table, agg_col, cond_cols, sample_rate=0.1,
                            max_sample_rows=aqp_max_rows, filter_hint=filter_hint
                        )
                        if aqp_artifacts:
                            with open(cache_path, 'wb') as f:
                                pickle.dump(aqp_artifacts, f)
                            self.logger.log_message(msg=f'AQP artifacts built and cached: target={agg_col}, conditions={cond_cols}')
                        else:
                            self.logger.log_message(msg='AQP artifact building failed')

            # Normalize column names: replace \n and \xa0 with space
            sample_df.columns = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in sample_df.columns]

            # Build summary strings
            column_stats_summary = self._build_column_stats_summary(column_stats)
            rel_cols_for_display = question_analysis.get('relevant_columns', None)
            sample_rows_string = self._build_sample_rows_string(sample_df, relevant_columns=rel_cols_for_display)

            # Entity-context: find rows matching question entities
            entity_context = None
            try:
                rel_cols = [c for c in question_analysis.get('relevant_columns', [])
                            if c in [col[0] for col in columns]]
                entity_context = self._build_entity_context(
                    conn, main_table, columns, question, question_analysis, rel_cols
                )
                if entity_context:
                    self.logger.log_message(msg='Entity context: found matching rows')
            except Exception as e:
                self.logger.log_message(level='debug', msg=f'Entity context failed (non-fatal): {e}')

            package = {
                'db_path': db_path,
                'table_name': main_table,
                'tables_info': tables_info,
                'row_count': row_count,
                'columns': columns,
                'column_stats': column_stats,
                'column_stats_summary': column_stats_summary,
                'sample_rows': sample_df,
                'sample_rows_string': sample_rows_string,
                'question_analysis': question_analysis,
                'aqp_artifacts': aqp_artifacts,
                'entity_context': entity_context,
                'conn': conn,  # Keep connection open for executor
            }

            return package

        except Exception as e:
            conn.close()
            self.logger.log_message(level='error', msg=f'Sampler error: {e}')
            raise

    def _select_table_via_llm(self, tables_info, question):
        """Use LLM to identify the most relevant table for the question."""
        tables_desc = []
        for t, info in tables_info.items():
            cols = ', '.join([f'{c[0]}({c[1]})' for c in info['columns'][:15]])
            tables_desc.append(f'- {t}: {info["row_count"]} rows, columns=[{cols}]')
        tables_str = '\n'.join(tables_desc)

        prompt = (
            f'Given the following tables in a database, which ONE table is most relevant '
            f'to answer the question? Output ONLY the table name, nothing else.\n\n'
            f'Tables:\n{tables_str}\n\n'
            f'Question: {question}\n\n'
            f'Table name:'
        )
        self.logger.log_message(line_limit=cut_log, level='debug',
            msg=f'[LLM Request] Caller: Sampler._select_table_via_llm\nQuery Prompt: {prompt}')
        raw = self.gpt.query(prompt)
        self.logger.log_message(line_limit=False, level='debug',
            msg=f'[LLM Response]\nSelected table: {raw}')

        selected = raw.strip().strip('"').strip("'").strip('`')
        if selected in tables_info:
            return selected
        # Try case-insensitive match
        for t in tables_info:
            if t.lower() == selected.lower():
                return t
        return None

    def resample(self, sampling_package, suggestion, budget=None):
        """
        Re-sample based on Judge's suggestion. Rebuilds AQP artifacts if needed.
        Returns updated sampling_package.
        """
        artifacts = sampling_package.get('aqp_artifacts')
        if isinstance(suggestion, dict) and suggestion.get('relative_half_width') is not None and artifacts:
            started = time.perf_counter()
            expanded = AQPOperators.expand_artifacts(artifacts, suggestion['relative_half_width'], suggestion.get('epsilon', 0.05))
            sampling_package['last_expansion'] = {
                'expanded': expanded, 'sample_count': artifacts['sample_row_num'],
                'latency_ms': (time.perf_counter() - started) * 1000,
            }
            return sampling_package

        conn = sampling_package['conn']
        table_name = sampling_package['table_name']
        columns = sampling_package['columns']
        question_analysis = sampling_package['question_analysis']

        # Start from the original sample count so resample never shrinks
        prev_count = len(sampling_package.get('sample_rows', [])) if sampling_package.get('sample_rows') is not None else 400
        if budget is None:
            budget = max(prev_count, 400)

        if isinstance(suggestion, dict):
            if suggestion.get('switch_strategy'):
                question_analysis['sampling_strategy'] = suggestion['switch_strategy']
            if suggestion.get('resample_columns'):
                question_analysis['filter_columns'] = suggestion['resample_columns']
            if suggestion.get('increase_budget'):
                budget = min(max(budget, prev_count) * 2, 2000)

        sample_df = self._sample_rows(conn, table_name, question_analysis, columns, budget)
        self.logger.log_message(msg=f'Re-sampled {len(sample_df)} rows')

        sampling_package['sample_rows'] = sample_df
        sampling_package['sample_rows_string'] = self._build_sample_rows_string(
            sample_df, relevant_columns=question_analysis.get('relevant_columns', None)
        )

        # Rebuild AQP artifacts with new sample if needed
        if question_analysis.get('needs_aqp') and AQPOperators.is_available():
            agg_col = question_analysis.get('aggregation_column')
            cond_cols = question_analysis.get('filter_columns', [])
            col_names = [c[0] for c in columns]
            if agg_col and agg_col in col_names:
                filter_hint = question_analysis.get('filter_hint')
                new_rate = min(0.2, budget / max(sampling_package.get('row_count', 1), 1))
                aqp_artifacts = AQPOperators.build_artifacts(
                    conn, table_name, agg_col, cond_cols, sample_rate=new_rate,
                    filter_hint=filter_hint
                )
                if aqp_artifacts:
                    sampling_package['aqp_artifacts'] = aqp_artifacts
                    self.logger.log_message(msg=f'AQP artifacts rebuilt with sample_rate={new_rate:.3f}')

        return sampling_package

    def _load_presam(self, db_path, table_name=None, question=None):
        """Read a question-independent table synopsis, when one is available."""
        import glob

        db_dir = os.path.dirname(db_path)
        db_hash = hashlib.md5(os.path.basename(db_path).encode()).hexdigest()[:8]
        candidates = []
        if table_name:
            candidates.append(os.path.join(db_dir, f'{db_hash}_{table_name}.presam.pkl'))
        else:
            candidates.extend(glob.glob(os.path.join(db_dir, f'{db_hash}_*.presam.pkl')))
        available = []
        for path in sorted(candidates):
            try:
                presam = self._presam_cache.get(path)
                if presam is None:
                    with open(path, 'rb') as stream:
                        presam = pickle.load(stream)
                    self._presam_cache[path] = presam
                if table_name and presam.get('table_name') != table_name:
                    continue
                available.append(presam)
            except (OSError, ValueError, pickle.UnpicklingError):
                continue
        if not available:
            return None
        if table_name is None and question and len(available) > 1:
            words = set(re.findall(r'[a-z0-9]+', question.lower()))
            def relevance(presam):
                names = [presam['table_name']] + [name for name, _ in presam['columns']]
                return sum(len(words & set(re.findall(r'[a-z0-9]+', name.lower()))) for name in names)
            available.sort(key=relevance, reverse=True)
        return available[0]

    def _select_from_pool(self, presam, analysis, conn):
        """Assemble the reasoning view from stored rows and optional query lookups."""
        table_name = presam['table_name']
        row_count = presam['row_count']
        if row_count <= 2000 and presam.get('full_table') is not None:
            return presam['full_table'].copy()

        strategy = analysis.get('sampling_strategy', 'uniform_sample')
        if strategy == 'filter_first' and analysis.get('filter_hint'):
            try:
                hint = re.sub(r'\s*\([^)]*\)', '', analysis['filter_hint']).strip()
                escaped = table_name.replace('"', '""')
                rows = pd.read_sql(f'SELECT * FROM "{escaped}" WHERE {hint} LIMIT 500', conn)
                if len(rows):
                    return rows
            except Exception as error:
                self.logger.log_message(level='debug', msg=f'Prepared filter lookup failed: {error}')

        sample = presam.get('uniform_sample')
        if sample is None:
            escaped = table_name.replace('"', '""')
            return pd.read_sql(f'SELECT * FROM "{escaped}" LIMIT 200', conn)
        sample = sample.copy()
        if analysis.get('question_type') in ('max', 'min', 'top_k'):
            column = analysis.get('aggregation_column')
            if column in presam.get('extremes', {}):
                sample = pd.concat([sample, presam['extremes'][column]], ignore_index=True).drop_duplicates()
        if strategy == 'stratified_on_filter':
            for column in analysis.get('filter_columns', []):
                if column in presam.get('stratified_samples', {}):
                    sample = pd.concat([sample, presam['stratified_samples'][column]], ignore_index=True).drop_duplicates()
                    break
        return sample

    def process_fast(self, db_path, question, table_name=None, answer_type='free_form',
                     budget=None, aqp_max_rows=50000):
        """Use an offline synopsis and deterministic question analysis when available."""
        from .rule_analyzer import RuleAnalyzer

        presam = self._load_presam(db_path, table_name, question)
        if presam is None:
            return self.process(db_path, question, table_name=table_name, budget=budget,
                                aqp_max_rows=aqp_max_rows, answer_type=answer_type,
                                deterministic_analysis=True)

        main_table = presam['table_name']
        columns = presam['columns']
        row_count = presam['row_count']
        column_stats = presam['column_stats']
        analysis = RuleAnalyzer().analyze(question, columns, column_stats, row_count)
        if (analysis.get('question_type') in ('count_distinct', 'mode')
                or answer_type in ('list', 'number')) and row_count <= 50000:
            analysis['sampling_strategy'] = 'full_scan'

        conn = sqlite3.connect(db_path)
        try:
            if analysis.get('sampling_strategy') == 'full_scan' and row_count <= 50000:
                escaped = main_table.replace('"', '""')
                sample_df = pd.read_sql(f'SELECT * FROM "{escaped}"', conn)
            else:
                sample_df = self._select_from_pool(presam, analysis, conn)
            sample_df.columns = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in sample_df.columns]
            relevant = analysis.get('relevant_columns')
            try:
                entity_context = self._build_entity_context(
                    conn, main_table, columns, question, analysis,
                    [c for c in relevant or [] if c in {col[0] for col in columns}])
            except Exception:
                entity_context = None
            package = {
                'db_path': db_path, 'table_name': main_table, 'conn': conn,
                'tables_info': presam.get('tables_info', {main_table: {'row_count': row_count, 'columns': columns}}),
                'row_count': row_count, 'total_rows': row_count, 'columns': columns,
                'column_stats': column_stats,
                'column_stats_summary': self._build_column_stats_summary(column_stats),
                'sample_rows': sample_df,
                'sample_rows_string': self._build_sample_rows_string(sample_df, relevant_columns=relevant),
                'question_analysis': analysis, 'aqp_artifacts': None,
                'entity_context': entity_context,
            }
            return package
        except Exception:
            conn.close()
            raise
