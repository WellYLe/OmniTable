"""
RuleAnalyzer: Rule-based question analysis to replace LLM _analyze_question().
Trades slight accuracy loss for ~1600ms latency elimination.
"""
import re
from difflib import SequenceMatcher


class RuleAnalyzer:

    # question_type -> (default_strategy, needs_aqp_large_table)
    _STRATEGY_TABLE = {
        'row_match':      ('filter_first', False),
        'boolean':        ('filter_first', False),
        'count':          ('uniform_sample', True),
        'count_distinct': ('uniform_sample', True),
        'average':        ('uniform_sample', True),
        'sum':            ('uniform_sample', True),
        'max':            ('uniform_sample', False),
        'min':            ('uniform_sample', False),
        'top_k':          ('uniform_sample', False),
        'mode':           ('uniform_sample', False),
        'correlation':    ('uniform_sample', False),
        'unknown':        ('uniform_sample', False),
    }

    _AQP_SMALL_TABLE_THRESHOLD = 5000

    def analyze(self, question, columns, column_stats, row_count=0):
        """
        Rule-based question analysis. Returns dict compatible with LLM _analyze_question() output.

        Args:
            question: question string
            columns: list of (col_name, col_type)
            column_stats: dict {col_name: {type, nunique, min, max, ...}}
            row_count: total rows in table
        """
        col_names = [c[0] for c in columns]

        # For TPCH-style "Execute exactly: SELECT ..." questions, parse SQL directly
        sql_parse = self._parse_sql_question(question, col_names)
        if sql_parse:
            return sql_parse

        question_type = self._classify_question_type(question)
        relevant_columns = self._match_relevant_columns(question, columns, column_stats)
        aggregation_column = self._detect_aggregation_column(question, columns, column_stats, question_type)
        filter_columns, filter_hint = self._build_filter(question, columns, column_stats, relevant_columns)

        strategy, needs_aqp = self._STRATEGY_TABLE.get(question_type, ('uniform_sample', False))

        if needs_aqp and row_count <= self._AQP_SMALL_TABLE_THRESHOLD:
            needs_aqp = False

        if strategy == 'filter_first' and not filter_hint:
            strategy = 'uniform_sample'

        if filter_columns and question_type in ('average', 'sum', 'count') and row_count > 5000:
            strategy = 'stratified_on_filter'

        return {
            'question_type': question_type,
            'relevant_columns': relevant_columns,
            'aggregation_column': aggregation_column,
            'filter_columns': filter_columns,
            'filter_hint': filter_hint,
            'needs_aqp': needs_aqp,
            'sampling_strategy': strategy,
            'explanation': f'rule-based: {question_type}',
        }

    # ── SQL-based question parsing (TPCH style) ────────────────────────────

    def _parse_sql_question(self, question, col_names):
        """Parse 'Execute exactly: SELECT ...' questions to extract AQP parameters directly from SQL."""
        if not re.search(r'(?:Execute exactly|execute exactly|SELECT)\s*:', question, re.IGNORECASE):
            if 'SELECT ' not in question.upper():
                return None

        # Extract aggregation expression (SUM/AVG with balanced parens)
        target_expr = None
        agg_type = None
        for m in re.finditer(r'(SUM|AVG|COUNT|MAX|MIN)\s*\(', question, re.IGNORECASE):
            agg_type = m.group(1).upper()
            start = m.end()
            depth = 1
            i = start
            while i < len(question) and depth > 0:
                if question[i] == '(':
                    depth += 1
                elif question[i] == ')':
                    depth -= 1
                i += 1
            if depth == 0:
                target_expr = question[start:i-1].strip()
                break

        if not target_expr:
            return None

        # Skip CASE WHEN — too complex for data cube
        if 'CASE' in target_expr.upper():
            target_expr = '1'

        # COUNT(*) or COUNT(DISTINCT ...) → target='1' for row counting
        if agg_type == 'COUNT':
            target_expr = '1'

        # Map agg_type to question_type
        type_map = {'SUM': 'sum', 'AVG': 'average', 'COUNT': 'count',
                    'MAX': 'max', 'MIN': 'min'}
        question_type = type_map.get(agg_type, 'sum')

        # Extract ALL condition columns from WHERE clause
        where_match = re.search(
            r'\bWHERE\b(.+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|\)\s*\.|$)',
            question, re.IGNORECASE | re.DOTALL
        )
        cond_cols = []
        if where_match:
            where_clause = where_match.group(1)
            col_names_lower = {c.lower(): c for c in col_names}
            for col_lower, col_orig in col_names_lower.items():
                if re.search(r'\b' + re.escape(col_lower) + r'\b', where_clause.lower()):
                    if col_orig not in cond_cols:
                        cond_cols.append(col_orig)

        # Determine relevant columns (target expr cols + condition cols)
        relevant = list(cond_cols)
        if target_expr != '1':
            for tok in re.findall(r'\b([a-zA-Z_]\w*)\b', target_expr):
                tok_lower = tok.lower()
                for cn in col_names:
                    if cn.lower() == tok_lower and cn not in relevant:
                        relevant.append(cn)

        return {
            'question_type': question_type,
            'relevant_columns': relevant,
            'aggregation_column': target_expr,
            'filter_columns': cond_cols,
            'filter_hint': None,
            'needs_aqp': True,
            'sampling_strategy': 'uniform_sample',
            'explanation': f'sql-parsed: {question_type}({target_expr}), filters={cond_cols}',
        }

    # ── Question type classification ──────────────────────────────────────

    def _classify_question_type(self, question):
        q = question.lower().strip()

        # SQL syntax detection (for "Execute exactly: SELECT ..." style questions)
        if re.search(r'select\s+sum\s*\(', q):
            return 'sum'
        if re.search(r'select\s+(avg|average)\s*\(', q):
            return 'average'
        if re.search(r'select\s+count\s*\(\s*distinct', q):
            return 'count_distinct'
        if re.search(r'select\s+count\s*\(', q):
            return 'count'
        if re.search(r'select\s+max\s*\(', q):
            return 'max'
        if re.search(r'select\s+min\s*\(', q):
            return 'min'

        # Correlation
        if re.search(r'\b(correlation|correlate|pearson)\b', q):
            return 'correlation'

        # Count distinct / unique
        if re.search(r'\b(how many (different|distinct|unique)|number of (different|distinct|unique)|count\s*(of\s*)?(distinct|unique))\b', q):
            return 'count_distinct'

        # Count
        if re.search(r'\b(how many|number of|count\s+(of|the|all)|total\s+number)\b', q):
            return 'count'

        # Top-K
        if re.search(r'\b(top\s*\d+|highest\s*\d+|lowest\s*\d+|largest\s*\d+|smallest\s*\d+|best\s*\d+|worst\s*\d+)\b', q):
            return 'top_k'
        if re.search(r'\b(top|highest|lowest|largest|smallest|most|least|best|worst)\s+\d+\b', q):
            return 'top_k'

        # Mode / most frequent
        if re.search(r'\b(most (common|frequent|popular)|majority|mode)\b', q):
            return 'mode'

        # Average
        if re.search(r'\b(average|mean|avg)\b', q):
            return 'average'

        # Sum / total
        if re.search(r'\b(sum|total)\s+(of|for|amount)\b', q):
            return 'sum'

        # Boolean (check before max/min to avoid "Is the highest..." being classified as max)
        if re.search(r'^(is|are|does|do|did|was|were|has|have|can|could|will|would)\s', q):
            return 'boolean'
        if re.search(r'\b(true or false|yes or no)\b', q):
            return 'boolean'

        # Max
        if re.search(r'\b(max(imum)?|highest|largest|greatest|most|longest|tallest|oldest|latest)\b', q):
            if re.search(r'\b(what|which|who|find|name)\b', q):
                return 'row_match'
            return 'max'

        # Min
        if re.search(r'\b(min(imum)?|lowest|smallest|least|shortest|youngest|earliest|fewest)\b', q):
            if re.search(r'\b(what|which|who|find|name)\b', q):
                return 'row_match'
            return 'min'

        # Row match (filter/lookup)
        if re.search(r'\b(what|which|who|where|when|find|list|show|name)\b', q):
            return 'row_match'

        return 'unknown'

    # ── Relevant columns matching ─────────────────────────────────────────

    def _match_relevant_columns(self, question, columns, column_stats):
        """Match question tokens against column names. Relaxed: returns more rather than fewer."""
        col_names = [c[0] for c in columns]
        q_lower = question.lower()
        q_tokens = set(re.findall(r'[a-z][a-z0-9_]+', q_lower))

        matched = set()
        for col in col_names:
            col_lower = col.lower()
            col_normalized = col_lower.replace('_', ' ').replace('-', ' ')
            col_parts = set(col_normalized.split())

            # Exact substring match
            if col_lower in q_lower or col_normalized in q_lower:
                matched.add(col)
                continue

            # Token overlap: if any col part appears in question tokens
            if col_parts & q_tokens:
                matched.add(col)
                continue

            # Partial match: column name words appear in question (>= 4 chars)
            for part in col_parts:
                if len(part) >= 4 and part in q_lower:
                    matched.add(col)
                    break

            # Stemming-like: check if question contains col name stem (strip trailing s/es/ed/ing)
            if not matched or col not in matched:
                for part in col_parts:
                    if len(part) >= 4:
                        stems = [part]
                        if part.endswith('s'):
                            stems.append(part[:-1])
                        if part.endswith('es'):
                            stems.append(part[:-2])
                        for stem in stems:
                            if len(stem) >= 4 and stem in q_lower:
                                matched.add(col)
                                break
                        # Also check if question token is a plural of col name
                        for token in q_tokens:
                            if len(token) >= 4 and (token.rstrip('s') == part or
                                                     token.rstrip('es') == part or
                                                     part.rstrip('s') == token or
                                                     part.rstrip('es') == token):
                                matched.add(col)
                                break

        # If nothing matched, return all columns (relaxed strategy)
        if not matched:
            return col_names[:15]

        # Always include at most 10 columns, but at least what we found
        return list(matched)[:10] if len(matched) > 10 else list(matched)

    # ── Aggregation column detection ──────────────────────────────────────

    def _detect_aggregation_column(self, question, columns, column_stats, question_type):
        """Detect which numeric column is the aggregation target."""
        if question_type not in ('average', 'sum', 'max', 'min', 'count', 'count_distinct', 'correlation'):
            return None

        NUMERIC_TYPES = ('INTEGER', 'REAL', 'NUMERIC', 'FLOAT', 'DOUBLE', 'INT', 'BIGINT')
        numeric_cols = [c[0] for c in columns if c[1].upper() in NUMERIC_TYPES]
        if not numeric_cols:
            return None

        q_lower = question.lower()
        # Try to match numeric column names in question
        for col in numeric_cols:
            col_lower = col.lower().replace('_', ' ')
            if col_lower in q_lower or col.lower() in q_lower:
                return col

        # Fallback: first numeric column mentioned in relevant context
        return numeric_cols[0] if len(numeric_cols) == 1 else None

    # ── Filter construction ───────────────────────────────────────────────

    def _build_filter(self, question, columns, column_stats, relevant_columns):
        """Extract filter entities from question and construct filter_hint."""
        entities = self._extract_filter_entities(question)
        if not entities:
            return [], None

        col_names = [c[0] for c in columns]
        # Find best matching column for filter (prefer low-cardinality text columns)
        text_cols = []
        for col in col_names:
            stats = column_stats.get(col, {})
            col_type = stats.get('type', '').upper()
            if col_type in ('TEXT', 'VARCHAR', 'CHAR', 'NVARCHAR', ''):
                nunique = stats.get('nunique', 999999)
                text_cols.append((col, nunique))

        text_cols.sort(key=lambda x: x[1])  # prefer lower cardinality

        filter_col = None
        filter_val = entities[0]

        # Try to match entity against column's known values
        for col, _ in text_cols:
            stats = column_stats.get(col, {})
            sample_vals = [str(v).lower() for v in stats.get('sample_values', [])]
            top_vals = [str(v[0]).lower() for v in stats.get('top_values', [])]
            known_vals = sample_vals + top_vals

            if any(filter_val.lower() in v or v in filter_val.lower() for v in known_vals if v):
                filter_col = col
                break

        # If no match against known values, try column name matching
        if not filter_col:
            for col in relevant_columns:
                if col in col_names:
                    stats = column_stats.get(col, {})
                    col_type = stats.get('type', '').upper()
                    if col_type in ('TEXT', 'VARCHAR', 'CHAR', 'NVARCHAR', ''):
                        filter_col = col
                        break

        if not filter_col:
            return [], None

        # Use LIKE for relaxed matching
        filter_hint = f'"{filter_col}" LIKE \'%{filter_val}%\''
        return [filter_col], filter_hint

    def _extract_filter_entities(self, question):
        """Extract entity values from question text."""
        entities = []
        seen = set()

        # Quoted strings
        for m in re.finditer(r"""['"“”]([^'"“”]{2,})['"“”]""", question):
            val = m.group(1).strip()
            if val.lower() not in seen and len(val) >= 2:
                entities.append(val)
                seen.add(val.lower())

        # Capitalized multi-word phrases
        for m in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', question):
            val = m.group(1).strip()
            if val.lower() not in seen and len(val) >= 2:
                entities.append(val)
                seen.add(val.lower())

        # Single capitalized words that are likely proper nouns (>= 4 chars, not at sentence start)
        for m in re.finditer(r'(?<!^)(?<!\. )\b([A-Z][a-z]{3,})\b', question):
            val = m.group(1).strip()
            if val.lower() not in seen:
                entities.append(val)
                seen.add(val.lower())

        # Filter out common words
        _STOP = {'the', 'what', 'which', 'where', 'when', 'how', 'many', 'much',
                 'does', 'true', 'false', 'none', 'null', 'that', 'this', 'with',
                 'from', 'have', 'been', 'were', 'they', 'their', 'there'}
        entities = [e for e in entities if e.lower() not in _STOP
                    and not re.fullmatch(r'-?\d+\.?\d*', e)]

        return entities
