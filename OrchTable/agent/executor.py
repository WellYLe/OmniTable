"""
OmniTableExecutor: ReAct loop with expanded operator set.
Executes reasoning plan step-by-step using NL2SQL, NL2Code, AQP, and other operators.
Matches AutoTQA's Engineer + Executor pattern with AQP extensions.
"""
import os
import json
import re
import copy
import time
import sqlite3
import ast
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from .base_agent import Agent, cal_tokens, df_to_cotable_old, parse_any_string
from ..global_values import LLM_NAME, DEFAULT_ROW_CUT, MAX_INPUT_LIMIT, MAX_OUTPUT_LIMIT, MAX_ERR_RAISE_CNT, cut_log

from .aqp_ops import AQPOperators
from .fsm_router import FSMRouter, FSMState
from .fsm_stats import FSMStats
from .query_runtime import QueryBudgetExceeded, canonical_value, fingerprint, values_agree
from ..prompt.executor_prompt import (
    QUERY_EXECUTOR, QUERY_REACT_EXECUTOR,
    QUERY_SQL, QUERY_CODE
)
from ..prompt.prompt_dispatch import get_prompts

_REACT_OK = "Continue executing the next step in the Reasoning Plan based on the result above."
_REACT_ERR = ("IMPORTANT: The previous step failed. You MUST fix the error above before proceeding.\n"
              "If the error mentions a wrong column/table name, use ONLY names listed in the provided schema.\n"
              "CRITICAL: If the column referenced in the question does NOT exist in the schema, do NOT substitute a similarly-named column. "
              "Instead, output None as the final answer (the data does not contain that information).\n"
              "If the same error repeats, you MUST change approach (different SQL or switch operator) "
              "and DO NOT repeat the same SQL.\n"
              "REFLECT on empty result: if SQL returned 0 rows, try: (1) LOWER(col) LIKE '%value%' instead of exact match; "
              "(2) switch to NL2Code with df[col].str.contains(); (3) check if the filter value has special characters or Unicode.")


def _is_wikitq_benchmark(benchmark):
    key = (benchmark or '').lower().strip()
    return key in ('wikitq', 'wiki_tq', 'wikitablequestions', 'wikitq4k', 'wiki_tq_4k', 'wikitablequestions4k')


def _parse_wikitq_date(value):
    """Parse common WikiTQ date strings, especially MM/DD/YY."""
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    import datetime as _datetime

    text = text.splitlines()[0].strip()
    text = re.sub(r'(?<=\d)/{2,}(?=\d)', '/', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\s*\([^)]*\)\s*$', '', text).strip()
    text = re.sub(r'\b(\d{1,2})(st|nd|rd|th)\b', r'\1', text, flags=re.IGNORECASE)

    formats = (
        '%m/%d/%y', '%m/%d/%Y',
        '%Y-%m-%d', '%Y/%m/%d',
        '%B %d, %Y', '%b %d, %Y',
        '%B %d %Y', '%b %d %Y',
        '%d %B %Y', '%d %b %Y',
        '%Y',
    )
    for fmt in formats:
        try:
            return _datetime.datetime.strptime(text, fmt)
        except ValueError:
            pass

    try:
        parsed = pd.to_datetime(text, errors='coerce')
        if pd.notna(parsed):
            return parsed.to_pydatetime()
    except Exception:
        pass
    return None


def _parse_numeric_cell(value):
    """Parse the first numeric value from a WikiTQ cell."""
    if value is None:
        return np.nan
    text = str(value).strip()
    if not text or text.lower() in ('n/a', 'na', 'none', '-', '--'):
        return np.nan
    text = text.replace('\xa0', ' ')
    text = re.sub(r'\[[^\]]*\]', '', text)
    match = re.search(r'-?\d[\d,]*(?:\.\d+)?', text)
    if not match:
        return np.nan
    try:
        number = float(match.group(0).replace(',', ''))
    except Exception:
        return np.nan
    return int(number) if number.is_integer() else number


def _register_wikitq_sql_helpers(conn):
    """Make SQLite strftime usable on WikiTQ's non-ISO date strings."""
    if conn is None:
        return

    def _strftime(*args):
        if len(args) < 2:
            return None
        fmt, value = args[0], args[1]
        dt = _parse_wikitq_date(value)
        if dt is None:
            return None
        try:
            return dt.strftime(str(fmt))
        except Exception:
            return None

    def _date_key(value):
        key = _strftime('%Y%m%d', value)
        try:
            return int(key) if key is not None else None
        except Exception:
            return None

    conn.create_function('qa_date_key', 1, _date_key)
    conn.create_function('date_key', 1, _date_key)
    try:
        conn.create_function('strftime', -1, _strftime)
    except Exception:
        conn.create_function('strftime', 2, lambda fmt, value: _strftime(fmt, value))


def _parse_list_cell(value):
    """Parse common list-like cell strings such as [Spain] or ['Spain']."""
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    if isinstance(value, (list, tuple, set)):
        return [x for x in value if not (isinstance(x, float) and pd.isna(x))]

    text = str(value).strip()
    if not text or text.lower() in ('nan', 'none', 'null') or text == '[]':
        return []

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [x for x in parsed if not (isinstance(x, float) and pd.isna(x))]
    except Exception:
        pass

    if text.startswith('[') and text.endswith(']'):
        text = text[1:-1].strip()
        if not text:
            return []
        return [part.strip().strip('"').strip("'") for part in text.split(',') if part.strip()]

    return [text]


def _explode_list_column(df, column):
    """Return a Series with one parsed item per row value in a list-like column."""
    if df is None or column not in df.columns:
        return pd.Series(dtype=object)
    values = []
    for cell in df[column]:
        values.extend(_parse_list_cell(cell))
    return pd.Series(values, dtype=object)


def execute_code_from_string(code_string, df, glo=None, loc=None, full_df=None, sample_df=None):
    """
    Execute Python code string with df in scope (matching AutoTQA's version).
    The code should produce a result in the local variable 'df'.
    If df is unchanged but stdout has content, return stdout as the result.
    """
    import io, sys
    if glo is None:
        glo = {}
    if loc is None:
        loc = {}
    try:
        import datetime as _datetime
        loc['df'] = df
        loc['full_df'] = full_df if full_df is not None else df
        loc['sample_df'] = sample_df
        loc['parse_list_cell'] = _parse_list_cell
        loc['explode_list_column'] = _explode_list_column
        loc['parse_wikitq_date'] = _parse_wikitq_date
        loc['parse_numeric_cell'] = _parse_numeric_cell
        loc['pd'] = pd
        loc['np'] = np
        glo['pd'] = pd
        glo['np'] = np
        glo['re'] = re
        glo['parse_list_cell'] = _parse_list_cell
        glo['explode_list_column'] = _explode_list_column
        glo['parse_wikitq_date'] = _parse_wikitq_date
        glo['parse_numeric_cell'] = _parse_numeric_cell
        loc['datetime'] = _datetime
        loc['datetime_cls'] = _datetime.datetime  # allow `datetime_cls.strptime(...)`
        glo['datetime'] = _datetime
        glo['datetime_cls'] = _datetime.datetime
        # Support both `datetime.strptime(...)` and `datetime.datetime.strptime(...)`
        _datetime.strptime = _datetime.datetime.strptime  # type: ignore[attr-defined]
        captured = io.StringIO()
        sys.stdout = captured
        try:
            exec(code_string, glo, loc)
        finally:
            sys.stdout = sys.__stdout__
        stdout_text = captured.getvalue().strip()

        result = loc.get('df', df)

        # If df is unchanged and stdout has content, use stdout as scalar result
        if result is df and stdout_text:
            # Clean bytes literal leakage from stdout
            if stdout_text.startswith("b'") or stdout_text.startswith('b"'):
                import ast
                try:
                    stdout_text = ast.literal_eval(stdout_text).decode('utf-8', errors='replace')
                except (ValueError, SyntaxError, AttributeError):
                    pass
            return stdout_text

        # Handle duplicate column names (matching AutoTQA)
        if isinstance(result, pd.DataFrame):
            for i in range(len(result.columns)):
                cur_col = result.columns[i]
                idx = 1
                for j in range(i + 1, len(result.columns)):
                    comp_col = result.columns[j]
                    if str(cur_col).lower() == str(comp_col).lower():
                        new_col = f'{cur_col}_{idx}'
                        result.rename(columns={comp_col: new_col}, inplace=True)
                        idx += 1
        return result
    except Exception as e:
        sys.stdout = sys.__stdout__
        raise ValueError(f"Error executing code: {e}")


def post_process_sql(sql, df, table_name=None):
    """
    Post-process SQL to fix table and column name references.
    Simplified version of AutoTQA's post_process_sql:
    - Replaces table references to use actual table name (quoted)
    - Fixes column names with backtick quoting
    """
    if not sql:
        return sql, []

    # Fix: Remove double quotes wrapping aggregate function calls
    # LLM sometimes generates SELECT "COUNT(DISTINCT `col`)" which SQLite
    # interprets as a string literal instead of executing the function.
    sql = re.sub(
        r'"((?:COUNT|SUM|AVG|MIN|MAX|GROUP_CONCAT|TOTAL)\s*\([^"]+\))"',
        r'\1',
        sql, flags=re.IGNORECASE
    )

    # Fix double-backtick artifacts like `w`` → `w`
    sql = re.sub(r'`(`+)', '`', sql)
    sql = re.sub(r'(`+)`', '`', sql)

    # Fix A: unclosed backtick before SQL keywords — `col ASC → `col` ASC
    # lookbehind (?<=[\s,(]) ensures we only match opening backticks, not closing ones
    sql = re.sub(
        r'(?<=[\s,(])`([^`\n)]+?)\s+(ASC|DESC|LIMIT|WHERE|AND|OR|ORDER\s+BY|GROUP\s+BY|HAVING)\b',
        lambda m: f'`{m.group(1).strip()}` {m.group(2)}',
        sql, flags=re.IGNORECASE
    )
    # Fix A: unclosed backtick before operators
    sql = re.sub(
        r'(?<=[\s,(])`([^`\n)]+?)\s+(=|!=|<>|<=|>=|LIKE\b)',
        lambda m: f'`{m.group(1).strip()}` {m.group(2)}',
        sql, flags=re.IGNORECASE
    )

    # Fix C: chained LOWER() conditions on same line — split at AND/OR between LOWER() calls
    # Use 'value' match '[^']*' to avoid crossing backtick boundaries
    _fix_c = re.compile(
        r"(LOWER\([^)]+\)\s*(?:LIKE|=)\s*'[^']*')\s+(AND|OR)\s+(LOWER\()",
        re.IGNORECASE
    )
    while True:
        new_sql = _fix_c.sub(r'\1\n\2 \3', sql)
        if new_sql == sql:
            break
        sql = new_sql

    # Re-run double-backtick fix after all transformations
    sql = re.sub(r'`(`+)', '`', sql)
    sql = re.sub(r'(`+)`', '`', sql)

    # Determine target table reference for SQL
    target_table = f'`{table_name}`' if table_name else '`w`'

    # Only replace placeholder table name "w" with the actual table name.
    # Do NOT replace real table names (e.g. "Airports", "Airlines") — those are valid cross-table refs.
    placeholder_pattern = r'\bFROM\s+(?:`w`|"w"|\'w\'|\bw\b)'
    if re.search(placeholder_pattern, sql, flags=re.IGNORECASE):
        sql = re.sub(placeholder_pattern, f'FROM {target_table}', sql, flags=re.IGNORECASE, count=1)
    sql = re.sub(r'\bINTO\s+(?:`w`|"w"|\'w\'|\bw\b)', f'INTO {target_table}', sql, flags=re.IGNORECASE)

    # Fix column name matching: try to match LLM-generated column names to actual columns
    matched_headers = []
    if df is not None:
        all_headers = list(df.columns)
        all_headers.sort(key=lambda x: len(str(x)), reverse=True)

        def _safe_quote(header_str):
            """Return SQL-safe quoted column name."""
            needs_double_quote = any(c in header_str for c in ('`', '\n', '(', ')', '/', '\\'))
            if needs_double_quote:
                safe = header_str.replace('\n', ' ').replace('"', '""')
                return f'"{safe}"'
            return '`' + header_str + '`'

        # Detect columns with () wrapped in backticks — SQLite cannot parse `col(x)` syntax
        if re.search(r'`[^`]*[()][^`]*`', sql):
            paren_cols = [str(h) for h in all_headers if '(' in str(h) or ')' in str(h)]
            for pc in paren_cols:
                safe_name = pc.replace('\n', ' ')
                if f'`{pc}`' in sql or f'`{safe_name}`' in sql:
                    return (
                        f'SQL schema validation failed: column "{safe_name}" contains parentheses which '
                        f'cause SQLite syntax errors. Switch operator to NL2Code and use '
                        f'df["{safe_name}"] instead.',
                        []
                    )

        # Fix B: SQLite reserved/special words that LLMs may write as bare column names
        _SQLITE_RESERVED = {
            'date', 'time', 'year', 'month', 'day', 'name', 'type', 'value',
            'team', 'open', 'air', 'for', 'gross', 'television', 'inducted',
            'rank', 'order', 'group', 'index', 'key', 'cast', 'end', 'original',
        }

        def _col_variants(header_str):
            """Generate simplified variants LLM might write for a column name."""
            variants = [header_str]
            # \n → space or nothing
            if '\n' in header_str:
                variants.append(header_str.replace('\n', ' '))
                variants.append(header_str.replace('\n', ''))
                variants.append(header_str.split('\n')[0].strip())
            # Fix B: multi-word column containing a reserved word — LLM may write just the reserved word
            # e.g. "launch date" → also try "date"; "air date" → also try "air"
            words = header_str.lower().split()
            for w in words:
                if w in _SQLITE_RESERVED and w != header_str.lower():
                    variants.append(w)
            return variants

        # Build a mask of string-literal ranges so we never replace inside quoted values
        def _string_literal_ranges(s):
            ranges = []
            i = 0
            while i < len(s):
                if s[i] == "'":
                    j = i + 1
                    while j < len(s):
                        if s[j] == "'" and (j + 1 >= len(s) or s[j + 1] != "'"):
                            break
                        if s[j] == "'" and j + 1 < len(s) and s[j + 1] == "'":
                            j += 2
                            continue
                        j += 1
                    ranges.append((i, j))
                    i = j + 1
                else:
                    i += 1
            return ranges

        literal_ranges = _string_literal_ranges(sql)

        def _in_literal(pos, end):
            return any(start <= pos and end <= rend + 1 for start, rend in literal_ranges)

        for header in all_headers:
            header_str = str(header)
            quoted = _safe_quote(header_str)
            # Already properly quoted in SQL — skip
            if quoted in sql:
                matched_headers.append(header_str)
                continue
            # Check exact match or variant match
            found_variant = None
            if header_str in sql:
                found_variant = header_str
            else:
                for v in _col_variants(header_str):
                    if v != header_str and v and v in sql:
                        found_variant = v
                        break
            if found_variant is not None:
                matched_headers.append(header_str)
                # Replace only unquoted occurrences outside string literals
                pattern = r'(?<![`"\w])' + re.escape(found_variant) + r'(?![`"\w])'
                new_sql_parts = []
                last = 0
                for m in re.finditer(pattern, sql):
                    if _in_literal(m.start(), m.end()):
                        continue
                    new_sql_parts.append(sql[last:m.start()])
                    new_sql_parts.append(quoted)
                    last = m.end()
                if new_sql_parts:
                    new_sql_parts.append(sql[last:])
                    sql = ''.join(new_sql_parts)
                    literal_ranges = _string_literal_ranges(sql)

    return sql, matched_headers


class OmniTableExecutor(Agent):
    MAX_REACT_ROUND = 6

    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/omnitable_log', logger_file='omnitable.log', benchmark=None):
        super().__init__(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file, agent_name='executor')
        self.benchmark = benchmark

    def _get_table_str(self, df, cut_line=None):
        """Convert DataFrame to the cotable format for prompts."""
        if cut_line is None:
            cut_line = DEFAULT_ROW_CUT
        try:
            return df_to_cotable_old(df, cut_line)
        except Exception:
            return df.head(cut_line).to_string()

    def _count_plan_tool_steps(self, reasoning_plan):
        """Count non-FINISH operator steps in a reasoner plan."""
        if not reasoning_plan:
            return 0
        ops = re.findall(
            r'operator\s*:\s*(\[[^\]]+\]|[A-Za-z0-9_-]+)',
            str(reasoning_plan),
            flags=re.IGNORECASE,
        )
        return sum(1 for op in ops if 'FINISH' not in op.upper())

    def _postprocess_wikitq_final_answer(self, question, answer):
        """Small WikiTQ-specific formatting cleanups."""
        if answer is None:
            return answer
        result = str(answer).strip()
        q_lower = str(question or '').lower().strip()

        is_aux_question = re.match(
            r'^(is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b',
            q_lower,
        )
        asks_for_alternative = (
            ' or ' in q_lower
            or 'which ' in q_lower
            or 'who ' in q_lower
            or 'what ' in q_lower
            or 'more or less' in q_lower
            or 'higher or lower' in q_lower
        )
        if is_aux_question and not asks_for_alternative:
            low = result.lower()
            if low in ('1', '1.0', 'true', 'yes', 'supported'):
                return 'yes'
            if low in ('0', '0.0', 'false', 'no', 'unsupported'):
                return 'no'

        # Clean Python list format → comma-separated
        if result.startswith('[') and result.endswith(']'):
            try:
                parsed = ast.literal_eval(result)
                if isinstance(parsed, list):
                    result = ', '.join(str(x) for x in parsed)
            except (ValueError, SyntaxError):
                pass

        # Clean escaped newline separators → comma-separated
        if '\\n' in result:
            parts = [p.strip() for p in result.replace('\\n', '\n').split('\n') if p.strip()]
            if len(parts) > 1:
                result = ', '.join(parts)

        return result

    def _wikitq_question_wants_list(self, question):
        """Detect free-form WikiTQ questions whose gold answer is a list."""
        q_lower = str(question or '').lower()
        list_patterns = [
            r'\blist\s+(each|all)\b',
            r'\bname\s+(all|three|two)\b',
            r'\bwhat\s+are\s+the\b',
            r'\bwhich\s+(countries|players|teams|people|cities|towns|models|songs|episodes)\b',
            r'\bwhat\s+ghost\s+towns\b',
            r'\bwho\s+did\s+.+\s+and\s+.+\s+(pick|choose|select)\b',
            r'\bwho\s+were\b',
            r'\bwas/were\b',
        ]
        return any(re.search(pattern, q_lower) for pattern in list_patterns)

    def _parse_engineer_plan(self, out):
        """Parse the engineering plan output to get operator and description."""
        engineer_plan = parse_any_string(out, hard_replace='Engineering Plan:')
        engineer_plan = engineer_plan.replace('```', '')
        if len(engineer_plan) > 0 and engineer_plan[-1] == '.':
            engineer_plan = engineer_plan[:-1]
        engineer_plan = engineer_plan.strip()

        # Detect operator from plan text (expanded set beyond AutoTQA)
        text_upper = engineer_plan.upper()
        if '[FINISH]' in text_upper:
            return '[FINISH]', engineer_plan
        elif 'AQP-SUM' in text_upper:
            return 'AQP-SUM', engineer_plan
        elif 'AQP-AVG' in text_upper:
            return 'AQP-AVG', engineer_plan
        elif 'AQP-COUNT' in text_upper:
            return 'AQP-COUNT', engineer_plan
        elif 'AQP-BOOTSTRAP' in text_upper:
            return 'AQP-BOOTSTRAP', engineer_plan
        elif 'CORRELATION' in text_upper:
            return 'CORRELATION', engineer_plan
        elif 'CHOICE-MATCH' in text_upper:
            return 'CHOICE-MATCH', engineer_plan
        elif 'VERIFY' in text_upper:
            return 'VERIFY', engineer_plan
        elif 'NL2CODE' in text_upper or 'PYTHON' in text_upper:
            return 'NL2Code', engineer_plan
        elif 'NL2SQL' in text_upper or 'SQL' in text_upper:
            return 'NL2SQL', engineer_plan
        else:
            # Default to NL2SQL for unknown
            return 'NL2SQL', engineer_plan

    def _exe_sql(self, sql, conn):
        """Execute SQL on the given connection and return result DataFrame."""
        start_time = time.time()
        try:
            result = pd.read_sql(sql, conn)
            result.columns = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in result.columns]
            exec_time_ms = (time.time() - start_time) * 1000
            self.logger.log_message(level='debug',
                msg=f'SQL executed in {exec_time_ms:.1f}ms, result rows={len(result)}')
            return result
        except Exception as e:
            raise ValueError(f'SQL execution error: {e}\nSQL: {sql}')

    def _exe_code(self, code, df, conn=None, full_df=None, sample_df=None, all_tables=None):
        """Execute Python code on DataFrame (matching AutoTQA's pattern)."""
        code = "import pandas as pd\nimport numpy as np\nimport re\n" + code
        loc = {'conn': conn, 'engine': conn}
        if all_tables:
            loc['tables'] = all_tables
        result = execute_code_from_string(
            code, df,
            loc=loc,
            full_df=full_df,
            sample_df=sample_df,
        )
        return result

    def _load_full_table_df(self, conn, table_name):
        """Load the full main table for NL2Code execution."""
        if conn is None or not table_name:
            return None
        escaped = self._escape_ident(table_name)
        df = pd.read_sql(f'SELECT * FROM "{escaped}"', conn)
        df.columns = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in df.columns]
        return df

    def _load_all_tables_df(self, conn, tables_info):
        """Load all tables as a dict for NL2Code cross-table access."""
        if conn is None or not tables_info:
            return {}
        result = {}
        for tname in tables_info:
            try:
                escaped = self._escape_ident(tname)
                df = pd.read_sql(f'SELECT * FROM "{escaped}"', conn)
                df.columns = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in df.columns]
                result[tname] = df
            except Exception:
                continue
        return result

    def _escape_ident(self, ident):
        return str(ident).replace('"', '""')

    def _fetch_real_schema(self, conn, allowed_tables=None):
        """Fetch real table->columns mapping from current sqlite connection."""
        schema = {}
        if conn is None:
            return schema

        candidates = []
        if allowed_tables:
            candidates = [str(t) for t in allowed_tables if t]
        else:
            try:
                cur = conn.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view');")
                candidates = [r[0] for r in cur.fetchall()]
            except Exception:
                return schema

        seen = set()
        for tname in candidates:
            key = tname.lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                escaped = self._escape_ident(tname)
                pragma_df = pd.read_sql(f'PRAGMA table_info("{escaped}")', conn)
                cols = pragma_df['name'].tolist() if 'name' in pragma_df.columns else []
                if not cols:
                    tmp_df = pd.read_sql(f'SELECT * FROM "{escaped}" LIMIT 1', conn)
                    cols = [str(c) for c in tmp_df.columns]
                cols = [str(c).replace('\n', ' ').replace('\xa0', ' ') for c in cols]
                schema[tname] = cols
            except Exception:
                continue
        return schema

    def _format_schema_hint(self, schema_map):
        if not schema_map:
            return ''
        lines = ['Available tables and columns (real DB schema):']
        for tname in sorted(schema_map.keys()):
            lines.append(f'  {tname}: {schema_map[tname]}')
        return '\n'.join(lines)

    def _extract_sql_table_refs(self, sql):
        """Extract table references after FROM/JOIN/INTO/UPDATE keywords."""
        refs = []
        if not sql:
            return refs
        # Strip string literals so values like 'A Long Way from Chicago' don't match
        sql_stripped = re.sub(r"'(?:[^'\\]|\\.)*'", "''", sql)
        pattern = re.compile(
            r'\b(?:FROM|JOIN|INTO|UPDATE)\s+(?:"(?P<dq>[^"]+)"|`(?P<bq>[^`]+)`|\[(?P<br>[^\]]+)\]|(?P<plain>[A-Za-z_][\w$]*))',
            flags=re.IGNORECASE
        )
        for match in pattern.finditer(sql_stripped):
            tname = match.group('dq') or match.group('bq') or match.group('br') or match.group('plain')
            if tname:
                refs.append(tname)
        return refs

    def _validate_sql_functions(self, sql):
        """Reject SQL functions that SQLite does not support natively."""
        unsupported = {
            'median': 'SQLite does not support MEDIAN(). Use a LIMIT/OFFSET median emulation subquery or NL2Code.',
            'percentile_cont': 'SQLite does not support PERCENTILE_CONT().',
            'percentile_disc': 'SQLite does not support PERCENTILE_DISC().',
            'approx_percentile': 'SQLite does not support APPROX_PERCENTILE().',
            'stddev': 'SQLite does not support STDDEV() by default.',
            'stddev_pop': 'SQLite does not support STDDEV_POP() by default.',
            'stddev_samp': 'SQLite does not support STDDEV_SAMP() by default.',
            'variance': 'SQLite does not support VARIANCE() by default.',
        }
        fn_calls = re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*\(', sql)
        for fn in fn_calls:
            fn_lower = fn.lower()
            if fn_lower in unsupported:
                raise ValueError(f'Unsupported SQL function "{fn}": {unsupported[fn_lower]}')

    def _looks_like_python_payload(self, sql_text):
        if not isinstance(sql_text, str):
            return False
        stripped = sql_text.strip()
        low = stripped.lower()
        if not low:
            return False
        if low.startswith('python'):
            return True
        # "SQL: SELECT ..." or "SQL\nSELECT ..." — model prefixed with "SQL"
        if re.match(r'^sql[\s:]+', low):
            return True

        sql_starts = ('select', 'with', 'insert', 'update', 'delete', 'create', 'drop', 'alter', 'pragma', 'explain')
        if low.startswith(sql_starts):
            return False

        py_starts = ('import ', 'from ', 'def ', 'for ', 'while ', 'if ', 'df[', 'df.', 'pd.', 'np.', 'lambda ')
        if any(low.startswith(sig) for sig in py_starts):
            return True

        return ('\n' in low) and ('df[' in low or 'df.' in low or 'import ' in low)

    def _validate_sql_before_execution(self, sql, conn, table_name, allowed_tables=None):
        """Validate SQL dialect/schema before execution to avoid blind retries."""
        sql_text = (sql or '').strip()
        if not sql_text:
            raise ValueError('Empty SQL generated.')
        if self._looks_like_python_payload(sql_text):
            raise ValueError('NL2SQL received Python code. Switch operator to NL2Code and regenerate.')

        sql_text = re.sub(r';+\s*$', '', sql_text)
        self._validate_sql_functions(sql_text)

        allowed = [str(t) for t in (allowed_tables or []) if t]
        if allowed:
            allowed_l = {t.lower() for t in allowed}
            used_tables = self._extract_sql_table_refs(sql_text)
            sqlite_table_valued_funcs = {'json_each', 'json_tree'}
            bad_tables = [
                t for t in used_tables
                if t.lower() not in allowed_l and t.lower() not in sqlite_table_valued_funcs
            ]
            if bad_tables:
                raise ValueError(
                    f'SQL references table(s) outside sampled context: {bad_tables}. '
                    f'Allowed tables: {sorted(allowed)}'
                )

        if conn is None:
            return sql_text

        try:
            conn.execute(f'EXPLAIN QUERY PLAN {sql_text}')
        except sqlite3.Error as e:
            err_text = str(e)
            schema_hint = self._format_schema_hint(self._fetch_real_schema(conn, allowed_tables=allowed_tables or [table_name]))
            err_low = err_text.lower()
            if 'no such column' in err_low or 'no such table' in err_low:
                raise ValueError(f'{err_text}\n{schema_hint}')
            if 'no such function' in err_low:
                raise ValueError(f'{err_text}\nUse SQLite-compatible functions only.')
            raise ValueError(f'SQL schema validation failed: {err_text}\n{schema_hint}')

        return sql_text

    def _estimate_ratio_aqp(self, question, sampling_package):
        """Estimate ratio queries (SUM(CASE...)/SUM(...)) using bootstrap on sample data."""
        import numpy as np

        sample_df = sampling_package.get('sample_rows')
        if sample_df is None or len(sample_df) < 10:
            return None

        q = question or ''
        # Parse CASE WHEN condition and THEN expression
        case_pat = re.search(
            r'(?:(\d+\.?\d*)\s*\*\s*)?'
            r'SUM\s*\(\s*CASE\s+WHEN\s+(.+?)\s+THEN\s+(.+?)\s+ELSE\s+0\s+END\s*\)'
            r'\s*(?:\*\s*(\d+\.?\d*)\s*)?'
            r'\s*/\s*SUM\s*\(',
            q, re.IGNORECASE
        )
        if not case_pat:
            return None

        multiplier_pre = float(case_pat.group(1)) if case_pat.group(1) else 1.0
        multiplier_post = float(case_pat.group(4)) if case_pat.group(4) else 1.0
        multiplier = multiplier_pre * multiplier_post
        numer_cond_str = case_pat.group(2).strip()

        # Extract denominator SUM(...) with balanced parentheses
        denom_start = case_pat.end() - 1  # position of '(' after /SUM(
        depth = 1
        i = case_pat.end()
        while i < len(q) and depth > 0:
            if q[i] == '(':
                depth += 1
            elif q[i] == ')':
                depth -= 1
            i += 1
        if depth != 0:
            return None
        target_expr = q[case_pat.end():i-1].strip()

        # Parse WHERE clause range filters
        where_match = re.search(r'WHERE\s+(.+?)(?:\.\s*Return|\s*$)', q, re.IGNORECASE)
        if not where_match:
            return None
        where_clause = where_match.group(1)

        # Apply range filters to sample_df
        filtered_df = sample_df.copy()
        # Extract BETWEEN filters from WHERE clause
        for bm in re.finditer(r"(\w+)\s+BETWEEN\s+'?([^'\s)]+)'?\s+AND\s+'?([^'\s)]+)'?", where_clause, re.IGNORECASE):
            col, lb_s, ub_s = bm.group(1), bm.group(2), bm.group(3)
            if col in filtered_df.columns:
                filtered_df = filtered_df[(filtered_df[col] >= lb_s) & (filtered_df[col] <= ub_s)]

        if len(filtered_df) < 5:
            return None

        # Evaluate target expression
        try:
            target_vals = pd.to_numeric(filtered_df.eval(target_expr), errors='coerce').values
        except Exception:
            if target_expr in filtered_df.columns:
                target_vals = pd.to_numeric(filtered_df[target_expr], errors='coerce').values
            else:
                return None
        valid_mask = ~np.isnan(target_vals)
        target_vals = target_vals[valid_mask]
        if len(target_vals) < 5:
            return None

        # Build numerator mask from CASE WHEN condition
        numer_mask = np.ones(len(filtered_df), dtype=bool)[valid_mask]
        # Parse condition: "col='val'" or "col LIKE 'pattern'"
        eq_m = re.match(r"(\w+)\s*=\s*'([^']+)'", numer_cond_str, re.IGNORECASE)
        like_m = re.match(r"(\w+)\s+LIKE\s+'([^']+)'", numer_cond_str, re.IGNORECASE)
        if eq_m:
            col, val = eq_m.group(1), eq_m.group(2)
            if col in filtered_df.columns:
                col_vals = filtered_df[col].values[valid_mask]
                numer_mask = np.array([str(v) == val for v in col_vals])
        elif like_m:
            col, pattern = like_m.group(1), like_m.group(2)
            if col in filtered_df.columns:
                col_vals = filtered_df[col].astype(str).values[valid_mask]
                if pattern.startswith('%') and pattern.endswith('%'):
                    substr = pattern[1:-1]
                    numer_mask = np.array([substr in v for v in col_vals])
                elif pattern.endswith('%'):
                    prefix = pattern[:-1]
                    numer_mask = np.array([v.startswith(prefix) for v in col_vals])
                elif pattern.startswith('%'):
                    suffix = pattern[1:]
                    numer_mask = np.array([v.endswith(suffix) for v in col_vals])

        # Bootstrap ratio estimation
        denom_sum = target_vals.sum()
        numer_sum = target_vals[numer_mask].sum()
        if abs(denom_sum) < 1e-12:
            return None
        ratio_est = multiplier * numer_sum / denom_sum

        n = len(target_vals)
        rng = np.random.default_rng(42)
        ratios = []
        for _ in range(500):
            idx = rng.integers(0, n, size=n)
            boot_target = target_vals[idx]
            boot_mask = numer_mask[idx]
            boot_denom = boot_target.sum()
            if abs(boot_denom) > 1e-12:
                ratios.append(multiplier * boot_target[boot_mask].sum() / boot_denom)

        if len(ratios) < 50:
            return None
        ci_lo = float(np.percentile(ratios, 2.5))
        ci_hi = float(np.percentile(ratios, 97.5))
        return (float(ratio_est), ci_lo, ci_hi)

    def _estimate_or_aqp(self, question, sampling_package):
        """Estimate SUM with OR conditions by decomposing into sub-queries on sample data."""
        import numpy as np

        sample_df = sampling_package.get('sample_rows')
        row_count = sampling_package.get('row_count', 0)
        if sample_df is None or len(sample_df) < 10 or row_count == 0:
            return None

        q = question or ''
        # Extract target expression: SUM(<expr>) FROM ...
        sum_match = re.search(r'SUM\s*\((.+?)\)\s+FROM', q, re.IGNORECASE)
        if not sum_match:
            return None
        target_expr = sum_match.group(1).strip()

        # Extract WHERE clause
        where_match = re.search(r'WHERE\s+(.+?)(?:\.\s*Return|\s*$)', q, re.IGNORECASE)
        if not where_match:
            return None
        where_clause = where_match.group(1)

        # Split on top-level OR (respecting parentheses)
        clauses = self._split_or_clauses(where_clause)
        if not clauses or len(clauses) < 2:
            return None

        # Evaluate target expression on sample
        working_df = sample_df.copy()
        try:
            working_df['__target__'] = pd.to_numeric(working_df.eval(target_expr), errors='coerce')
        except Exception:
            if target_expr in working_df.columns:
                working_df['__target__'] = pd.to_numeric(working_df[target_expr], errors='coerce')
            else:
                return None
        working_df = working_df.dropna(subset=['__target__'])
        if len(working_df) < 10:
            return None

        scale_factor = row_count / len(working_df)

        def apply_clause(df, clause_text):
            """Apply AND-separated conditions from a single OR clause."""
            mask = np.ones(len(df), dtype=bool)
            clause_text = clause_text.strip().strip('()')
            # Extract BETWEEN first (contains AND that would confuse splitting)
            between_pattern = re.compile(
                r"(\w+)\s+BETWEEN\s+(\S+)\s+AND\s+(\S+)", re.IGNORECASE
            )
            betweens = between_pattern.findall(clause_text)
            for col, lb_s, ub_s in betweens:
                if col in df.columns:
                    col_num = pd.to_numeric(df[col], errors='coerce')
                    mask &= ((col_num >= float(lb_s)) & (col_num <= float(ub_s))).fillna(False).values
            # Remove BETWEEN clauses from text before splitting on AND
            remaining = between_pattern.sub('__DONE__', clause_text)
            parts = re.split(r'\s+AND\s+', remaining, flags=re.IGNORECASE)
            for part in parts:
                part = part.strip()
                if not part or part == '__DONE__':
                    continue
                # Equality: col='val'
                eq_m = re.match(r"(\w+)\s*=\s*'([^']+)'", part)
                if eq_m:
                    col, val = eq_m.group(1), eq_m.group(2)
                    if col in df.columns:
                        mask &= (df[col].astype(str) == val).values
                    continue
                # Less-than: col < val
                lt_m = re.match(r"(\w+)\s*<\s*(\S+)", part)
                if lt_m:
                    col, val_s = lt_m.group(1), lt_m.group(2)
                    if col in df.columns:
                        col_num = pd.to_numeric(df[col], errors='coerce')
                        mask &= (col_num < float(val_s)).fillna(False).values
                    continue
                # Greater-than: col > val
                gt_m = re.match(r"(\w+)\s*>\s*(\S+)", part)
                if gt_m:
                    col, val_s = gt_m.group(1), gt_m.group(2)
                    if col in df.columns:
                        col_num = pd.to_numeric(df[col], errors='coerce')
                        mask &= (col_num > float(val_s)).fillna(False).values
                    continue
            return mask

        # Bootstrap estimation
        target_vals = working_df['__target__'].values
        n = len(target_vals)
        rng = np.random.default_rng(42)

        def compute_or_sum(df, target):
            total = 0.0
            for clause in clauses:
                mask = apply_clause(df, clause)
                total += target[mask].sum()
            return total * scale_factor

        point_est = compute_or_sum(working_df, target_vals)

        # Bootstrap CI
        estimates = []
        for _ in range(500):
            idx = rng.integers(0, n, size=n)
            boot_df = working_df.iloc[idx].reset_index(drop=True)
            boot_target = target_vals[idx]
            estimates.append(compute_or_sum(boot_df, boot_target))

        if len(estimates) < 50:
            return None
        ci_lo = float(np.percentile(estimates, 2.5))
        ci_hi = float(np.percentile(estimates, 97.5))
        return (float(point_est), ci_lo, ci_hi)

    @staticmethod
    def _split_or_clauses(where_clause):
        """Split WHERE clause on top-level OR, respecting parentheses."""
        clauses = []
        depth = 0
        current = []
        tokens = re.split(r'(\(|\)|\s+OR\s+)', where_clause, flags=re.IGNORECASE)
        for token in tokens:
            if token == '(':
                depth += 1
                current.append(token)
            elif token == ')':
                depth -= 1
                current.append(token)
            elif re.match(r'\s+OR\s+', token, re.IGNORECASE) and depth == 0:
                clauses.append(''.join(current).strip())
                current = []
            else:
                current.append(token)
        if current:
            clauses.append(''.join(current).strip())
        return [c for c in clauses if c]

    def _extract_filter_from_plan(self, plan_text, aqp_artifacts):
        """Resolve conjunctions of numeric/date bounds for a known artifact."""
        text = str(plan_text or '')
        if re.search(r'\b(OR|NOT|LIKE|IN)\b', text, re.I):
            return None
        columns = aqp_artifacts.get('condition_columns', [])
        dates = set(aqp_artifacts.get('date_columns', []))
        token = r"(?:'[^']*'|\"[^\"]*\"|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
        filters = []
        def value(raw, column):
            raw = raw.strip("'\"")
            if column in dates:
                return float(pd.to_datetime(raw).strftime('%Y%m%d'))
            return float(raw)
        for column in columns:
            name = re.escape(column)
            between = rf"(?<!\w){name}\s+(?:is\s+)?BETWEEN\s+({token})\s+AND\s+({token})"
            for match in re.finditer(between, text, re.I):
                filters.append({'column': column, 'lb': value(match[1], column), 'ub': value(match[2], column)})
            comparison = rf"(?<!\w){name}\s*(<=|>=|=|<|>)\s*({token})"
            for match in re.finditer(comparison, text, re.I):
                op, number = match[1], value(match[2], column)
                lower, upper = -float('inf'), float('inf')
                if op == '=':
                    lower = upper = number
                elif op == '<=':
                    upper = number
                elif op == '>=':
                    lower = number
                elif op == '<':
                    upper = float(np.nextafter(number, -np.inf))
                elif op == '>':
                    lower = float(np.nextafter(number, np.inf))
                filters.append({'column': column, 'lb': lower, 'ub': upper})
        return filters or None

    def _extract_answer_from_plan(self, plan_text, choices=None, answer_type='free_form'):
        """Try to extract answer from [FINISH] plan text."""
        if choices:
            # MCQ: extract choice letter
            match = re.search(r'[Aa]nswer[:\s]+([A-D])', plan_text)
            if match:
                return match.group(1).upper()
            match = re.search(r'answer\s+is\s+([A-D])', plan_text, re.IGNORECASE)
            if match:
                return match.group(1).upper()
            return None
        else:
            # Free-form: first try to extract from "Answer: XXX" pattern anywhere in text
            text = re.sub(r'\[FINISH\]', '', plan_text, flags=re.IGNORECASE).strip()

            # Try to grab the value after the LAST "Answer:" / "Answer :" in the text
            answer_match = re.search(
                r'[Aa]nswer\s*[:：]\s*(.+?)(?:\s*```|\s*$)', text, re.DOTALL
            )
            if answer_match:
                text = answer_match.group(1).strip()
                # If multi-line, take only the first non-empty line
                first_line = next((l.strip() for l in text.splitlines() if l.strip()), text)
                if len(first_line) < len(text):
                    text = first_line
            else:
                # Fallback: strip common prefixes from the start
                for prefix in ('The answer is ', 'Final answer: ', 'Final Answer:'):
                    if text.lower().startswith(prefix.lower()):
                        text = text[len(prefix):].strip()
                        break

            if not text:
                return None

            # Normalize by answer_type
            if answer_type == 'bool':
                # Search anywhere in text for True/False keywords
                low = text.lower().strip().rstrip('.')
                if low in ('true', 'yes', '1', 'supported'):
                    return 'True'
                if low in ('false', 'no', '0', 'unsupported'):
                    return 'False'
                # If the extracted text still has noise, scan for keywords
                if 'true' in low:
                    return 'True'
                if 'false' in low:
                    return 'False'
                if 'supported' in low and 'unsupported' not in low:
                    return 'Supported'
                if 'unsupported' in low:
                    return 'Unsupported'
                # LLM returned non-bool noise (e.g. a name or number) — can't determine
                return None
            elif answer_type == 'number':
                num_match = re.search(r'[-+]?\d[\d,]*\.?\d*', text.replace(' ', ''))
                if num_match:
                    return num_match.group(0).replace(',', '')
            elif answer_type == 'list':
                list_match = re.search(r'\[.*\]', text, re.DOTALL)
                if list_match:
                    return list_match.group(0)
            return text

    def _build_initial_prompt(self, table_name, working_df, question, choices_str, aqp_str, reasoning_plan, answer_type='free_form', benchmark=None, tables_info=None, entity_context=None):
        """Build initial ReAct prompt."""
        bm = benchmark or self.benchmark
        prompts = get_prompts(bm)
        DEMO_EXECUTOR = prompts['demo_executor']

        table_str = self._get_table_str(working_df)

        # Add multi-table schema hint if multiple tables exist
        multi_table_hint = ''
        if tables_info and len(tables_info) > 1:
            multi_table_hint = '\nAvailable tables and columns:\n' + '\n'.join(
                f'  {t}: {list(info["columns"].keys()) if isinstance(info["columns"], dict) else info["columns"]}' for t, info in tables_info.items()
            ) + '\n'

        prompt = DEMO_EXECUTOR + '\n\n' + QUERY_EXECUTOR.format(
            title=table_name,
            table=table_str,
            question=question,
            choices=choices_str,
            answer_type=answer_type,
            aqp_available=aqp_str,
            reasoning_plan=reasoning_plan,
            error='None'
        ) + multi_table_hint
        if entity_context:
            prompt += '\n' + entity_context
        return prompt

    def _independent_sql_verification(self, conn, table_name, allowed_tables,
                                      question, previous, choices=None):
        if conn is None:
            raise ValueError('Independent SQL verification requires a database connection')
        schema = self._format_schema_hint(self._fetch_real_schema(conn, allowed_tables=allowed_tables))
        verification_prompt = (
            'Independently recompute the answer from the original read-only SQLite database. '
            'Use SQLite-compatible SQL only. Return a single answer column. '
            'Do not use nonexistent CORR or STDDEV functions; use sums for Pearson correlation. '
            'SQRT is available. Return only SQL.\n'
            f'Schema:\n{schema}\nQuestion: {question}'
        )
        raw_sql = self.gpt.query(verification_prompt)
        sql = parse_any_string(raw_sql, code_type='SQL')
        sql = self._validate_sql_before_execution(sql, conn, table_name, allowed_tables)
        prior_query_only = conn.execute('PRAGMA query_only').fetchone()[0]
        started = time.perf_counter()
        try:
            conn.execute('PRAGMA query_only=ON')
            verified_df = self._exe_sql(sql, conn)
        finally:
            conn.execute(f'PRAGMA query_only={int(prior_query_only)}')
        elapsed_ms = (time.perf_counter() - started) * 1000
        verified_value = canonical_value(verified_df)
        candidate = previous['candidate_value']
        candidate_choice = None
        if choices and isinstance(candidate, str) and len(candidate.strip()) == 1:
            index = ord(candidate.strip().upper()) - ord('A')
            if 0 <= index < len(choices):
                candidate_choice = choices[index]
        passed = False
        if not verified_df.empty and len(verified_df.columns) == 1:
            if previous.get('statistical_bound'):
                try:
                    interval = json.loads(previous.get('result') or '{}')
                    value = float(verified_value)
                    passed = float(interval['ci_lower']) <= value <= float(interval['ci_upper'])
                except (TypeError, ValueError, KeyError):
                    passed = False
            else:
                passed = values_agree(candidate, verified_value) or (
                    candidate_choice is not None and values_agree(candidate_choice, verified_value))
        return {
            'sql': sql,
            'value': verified_value,
            'passed': passed,
            'elapsed_ms': elapsed_ms,
        }

    def process(self, sampling_package, question, reasoning_plan, choices=None, judge=None, answer_type='free_form', benchmark=None, token_budget=10000, use_fsm=True, fsm_stats=None, query_runtime=None,
                confidence_threshold=0.80, exploration_coefficient=0.10,
                verification_mode='semantic'):
        """
        Main ReAct execution loop.

        Args:
            sampling_package: Output from Sampler
            question: The question string
            reasoning_plan: Text plan from Reasoner
            choices: List of choice strings [A, B, C, D]
            judge: Optional OmniTableJudge for mid-execution checks

        Returns:
            execution_result dict
        """
        if verification_mode not in ('semantic', 'independent_sql'):
            raise ValueError('Unsupported verification mode')
        self.logger.log_message(msg=f'Executor starting for: {question}')

        db_path = sampling_package.get('db_path')
        table_name = sampling_package.get('table_name', 'w')
        aqp_artifacts = sampling_package.get('aqp_artifacts')
        sample_df = sampling_package.get('sample_rows')
        conn = sampling_package.get('conn')  # Use the existing connection from Sampler

        # Working DataFrame (starts from sample, updated by NL2SQL/NL2Code)
        working_df = sample_df.copy() if sample_df is not None else pd.DataFrame()
        full_table_df = None
        all_tables_cache = None

        def get_full_table_df():
            nonlocal full_table_df
            if full_table_df is None:
                try:
                    full_table_df = self._load_full_table_df(conn, table_name)
                except Exception as e:
                    self.logger.log_message(level='error', msg=f'Full-table load failed for NL2Code: {e}')
                    full_table_df = None
                if full_table_df is None:
                    full_table_df = sample_df.copy() if sample_df is not None else pd.DataFrame()
                self.logger.log_message(
                    msg=f'Loaded full table for NL2Code: rows={len(full_table_df)}, cols={len(full_table_df.columns)}'
                )
            return full_table_df

        def get_all_tables():
            nonlocal all_tables_cache
            if all_tables_cache is None:
                tables_info_local = sampling_package.get('tables_info', {})
                if tables_info_local and len(tables_info_local) > 1:
                    all_tables_cache = self._load_all_tables_df(conn, tables_info_local)
                else:
                    all_tables_cache = {}
            return all_tables_cache

        # Format choices string
        choices_str = ''
        if choices:
            choices_str = '  '.join([f'{chr(65 + i)}) {c}' for i, c in enumerate(choices)])

        aqp_str = 'Yes' if aqp_artifacts else 'No'

        bm = benchmark or self.benchmark
        if conn is not None and _is_wikitq_benchmark(bm):
            _register_wikitq_sql_helpers(conn)

        # Build initial prompt
        tables_info = sampling_package.get('tables_info', {})
        entity_context = sampling_package.get('entity_context')
        prompt = self._build_initial_prompt(
            table_name, working_df, question, choices_str, aqp_str, reasoning_plan,
            answer_type, benchmark=bm, tables_info=tables_info, entity_context=entity_context
        )

        # Always include all tables/views from DB so SQL can reference underlying tables
        if conn is not None:
            allowed_tables = set(self._fetch_real_schema(conn).keys())
        else:
            allowed_tables = set(tables_info.keys()) if isinstance(tables_info, dict) else set()
        if table_name:
            allowed_tables.add(table_name)

        react_records = []
        last_result = None
        final_answer = None
        final_ci = None
        cur_operator = None
        sql_traces = []
        operator_timings = {
            'sql_ms': 0.0, 'code_ms': 0.0, 'aqp_ms': 0.0,
            'bootstrap_ms': 0.0, 'correlation_ms': 0.0,
            'choice_match_ms': 0.0, 'verify_ms': 0.0,
        }

        # ── Force AQP execution (tpch only, run before main loop) ────
        forced_aqp_result = None
        _bm = (benchmark or self.benchmark or '').lower()
        if aqp_artifacts and _bm == 'tpch' and not use_fsm:
            qa = sampling_package.get('question_analysis', {})
            agg_type = qa.get('question_type', 'sum').lower()
            if agg_type not in ('sum', 'avg', 'count'):
                agg_type = 'sum'

            # Check if query is suitable for AQP estimation
            q_lower = (question or '').lower()
            aqp_suitable = True
            skip_reason = None

            # Skip: GROUP BY queries (AQP estimates global aggregates only)
            if 'group by' in q_lower:
                aqp_suitable = False
                skip_reason = 'GROUP BY'
            # Ratio queries: try bootstrap estimation on sample
            elif re.search(r'/\s*sum\s*\(', q_lower):
                aqp_suitable = False
                skip_reason = 'ratio query'
                forced_aqp_result = self._estimate_ratio_aqp(question, sampling_package)
                if forced_aqp_result:
                    est, ci_lo, ci_hi = forced_aqp_result
                    self.logger.log_message(msg=f'[Forced AQP-RATIO] estimate={est:.6f}, CI=[{ci_lo:.6f}, {ci_hi:.6f}]')
            # OR conditions: try decomposition estimation on sample
            elif ' or ' in q_lower.split('where')[-1] if 'where' in q_lower else False:
                aqp_suitable = False
                skip_reason = 'OR conditions'
                forced_aqp_result = self._estimate_or_aqp(question, sampling_package)
                if forced_aqp_result:
                    est, ci_lo, ci_hi = forced_aqp_result
                    self.logger.log_message(msg=f'[Forced AQP-OR] estimate={est:.4f}, CI=[{ci_lo:.4f}, {ci_hi:.4f}]')
            # Skip: string equality filters not supported by numeric AQP
            elif re.search(r"(?:where|and)\s+\w+\s*=\s*'[a-zA-Z]", q_lower):
                cond_cols = aqp_artifacts.get('condition_columns', [])
                date_cols = set(aqp_artifacts.get('date_columns') or [])
                # Only skip if all condition columns are non-date and filter extraction would fail
                has_numeric_filter = False
                for col in cond_cols:
                    if col in date_cols:
                        has_numeric_filter = True
                        break
                    pat = rf"{re.escape(col)}\s+(?:is\s+)?between\s+\d"
                    if re.search(pat, q_lower):
                        has_numeric_filter = True
                        break
                if not has_numeric_filter:
                    aqp_suitable = False
                    skip_reason = 'string-only filters'

            if aqp_suitable:
                filters = self._extract_filter_from_plan(reasoning_plan or '', aqp_artifacts)
                if not filters:
                    filters = self._extract_filter_from_plan(question or '', aqp_artifacts)
                _t0 = time.time()
                try:
                    if agg_type == 'sum':
                        forced_aqp_result = AQPOperators.estimate_sum(aqp_artifacts, filters)
                    elif agg_type == 'avg':
                        forced_aqp_result = AQPOperators.estimate_avg(aqp_artifacts, filters)
                    elif agg_type == 'count':
                        forced_aqp_result = AQPOperators.estimate_count(aqp_artifacts, filters)
                except Exception as _e:
                    self.logger.log_message(msg=f'Forced AQP failed: {_e}')
                operator_timings['aqp_ms'] += (time.time() - _t0) * 1000
                if forced_aqp_result:
                    est, ci_lo, ci_hi = forced_aqp_result
                    self.logger.log_message(msg=f'[Forced AQP-{agg_type.upper()}] estimate={est:.4f}, CI=[{ci_lo:.4f}, {ci_hi:.4f}]')
                else:
                    self.logger.log_message(msg='[Forced AQP] No result (artifacts may lack required columns)')
            else:
                self.logger.log_message(msg=f'[Forced AQP] Skipped: {skip_reason}')

        # ── FSM Router: replaces LLM-driven operator selection ─────
        router = None
        if use_fsm:
            router = FSMRouter(
                token_budget=token_budget,
                target_epsilon=0.05,
                has_aqp=bool(aqp_artifacts),
                has_choices=bool(choices),
                llm_client=self.gpt,
                fsm_stats=fsm_stats,
                requires_exact=query_runtime.requires_exact if query_runtime else True,
                confidence_threshold=confidence_threshold,
                exploration_coefficient=exploration_coefficient,
            )

        self.err_raise_cnt = 0
        last_error_fingerprint = None
        same_error_streak = 0
        force_nl2code = False
        candidate_answer = None

        def direct_answer(*args, **kwargs):
            try:
                return self._direct_answer(*args, **kwargs)
            except QueryBudgetExceeded:
                if router:
                    router.state = FSMState.BUDGET_EXIT
                    router.termination_reason = 'BudgetExit'
                return None

        def observe_step(record, operator, started, tokens_before, failed=False):
            if not use_fsm:
                return
            tokens_after = self.gpt.get_usage().get('total_tokens', 0)
            cost = max(0, tokens_after - tokens_before)
            feedback = dict(record.get('verification_feedback') or {})
            candidate = record.get('candidate_value')
            if candidate is not None:
                feedback['candidate_id'] = fingerprint(candidate)
                feedback.setdefault('delta_u', 0.25)
            if query_runtime is not None:
                progress_key = fingerprint([operator, record.get('action'), candidate])
                if progress_key in query_runtime.progress_sources:
                    feedback['delta_u'] = 0.0
                else:
                    query_runtime.progress_sources.add(progress_key)
            feedback.setdefault('confidence', 0.5)
            feedback['failed'] = failed or str(record.get('action_type', '')).endswith('-FAILED')
            feedback.setdefault('approximate', bool(record.get('statistical_bound')))
            if record.get('statistical_bound'):
                feedback['statistical_bound'] = True
            record['fsm_state'] = router.state.value
            record['token_cost'] = cost
            record['latency_ms'] = (time.perf_counter() - started) * 1000
            router.transition({'is_error': feedback['failed']},
                              record.get('error_bound', 1.0), cost, operator,
                              feedback, record['latency_ms'])
            record.update(router.step_records[-1])
            if query_runtime is not None:
                query_runtime.records.append(dict(record))
                router.remaining_budget = query_runtime.remaining_tokens

        for step in range(self.MAX_REACT_ROUND):
            if use_fsm and router.state == FSMState.REFINEMENT:
                break
            if use_fsm and (router.state in (FSMState.TERMINAL, FSMState.BUDGET_EXIT) or router.remaining_budget <= 0):
                break

            self.last_log = None
            comein_prompt = copy.deepcopy(prompt)
            record = {}
            error_bound = 1.0 if use_fsm else None
            actual_cost = 0 if use_fsm else None
            attempted_sql = None
            operator = None
            step_started = time.perf_counter()
            tokens_before = self.gpt.get_usage().get('total_tokens', 0)

            try:
                if query_runtime is not None:
                    query_runtime.begin_step()
                    if use_fsm:
                        router.remaining_budget = query_runtime.remaining_tokens
                # Check token limit
                if cal_tokens(prompt) > MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT:
                    self.logger.log_message(msg='Prompt too long, truncating...')
                    break

                # ── Operator selection: FSM or LLM-driven ──
                if force_nl2code:
                    operator = 'NL2Code'
                    engineer_plan = 'Use NL2Code to solve this step (forced after NL2SQL received Python code).'
                    # keep force_nl2code=True until a successful NL2Code step resets it
                elif use_fsm:
                    operator = router.select_operator(question, {
                        'aqp_artifacts': aqp_artifacts,
                        'working_df': working_df,
                        'last_result': last_result,
                        'benchmark': bm,
                        'answer_type': answer_type,
                        'aggregate_type': sampling_package.get('question_analysis', {}).get('question_type'),
                        'row_count': sampling_package.get('row_count', 0),
                        'table_count': len(tables_info) if isinstance(tables_info, dict) else 1,
                    }, reasoning_plan=reasoning_plan)
                    self.logger.log_message(level='debug',
                        msg=f'[FSM] State={router.state.value}, Selected operator={operator}, '
                            f'Budget remaining={router.remaining_budget}')

                    if operator is None or operator == 'Fallback_to_Direct_Answer':
                        break

                    # For LLM-based operators, still ask LLM to generate plan text
                    if operator in ('NL2SQL', 'NL2Code'):
                        plan_query = prompt.replace(
                            'Engineering Plan:',
                            f'Use {operator} to solve this step. Only Output One Sub-plan. Do NOT output [FINISH] — the FSM controls termination.\nEngineering Plan:'
                        )
                        plan_out = self.gpt.query(plan_query)
                        _, engineer_plan = self._parse_engineer_plan(plan_out)
                        # FSM controls termination — ignore [FINISH] from LLM plan generation
                        if engineer_plan == '[FINISH]' or '[FINISH]' in engineer_plan.upper():
                            engineer_plan = f'Use {operator} to continue solving the question.'
                        actual_cost += cal_tokens(plan_out)
                    else:
                        engineer_plan = f'Use {operator} operator'
                else:
                    # Original LLM-driven operator selection
                    self.logger.log_message(line_limit=cut_log, level='debug',
                        msg=f'[LLM Request] Caller: Executor.process(plan) Step {step + 1}\n'
                            f'Query Prompt: {prompt.split(chr(10) + chr(10))[-1][:500]}')

                    plan_out = self.gpt.query(
                        prompt.replace('Engineering Plan:',
                                       'Only Output One Sub-plan of the Engineering Plan. DO NOT OUTPUT SQL or PYTHON or ANYTHING ELSE!\nEngineering Plan:')
                    )
                    self.logger.log_message(line_limit=False, level='debug',
                        msg=f'[LLM Response]\nOutputed Engineer Plan: {plan_out}')

                    operator, engineer_plan = self._parse_engineer_plan(plan_out)
                    self.logger.log_message(line_limit=cut_log, level='debug',
                        msg=f'Operator: {operator}, Engineer Plan: {engineer_plan}')

                input_tbl_str = self._get_table_str(working_df)

                record['step'] = step + 1
                record['input_table'] = input_tbl_str
                record['engineer_plan'] = engineer_plan
                record['operator'] = operator

                if operator == '[FINISH]':
                    record['action_type'] = 'END'
                    record['action'] = 'END'
                    record['output_table'] = 'As_Before'
                    extracted = self._extract_answer_from_plan(engineer_plan, choices=choices, answer_type=answer_type)
                    if extracted:
                        final_answer = extracted
                    react_records.append(record)
                    break

                elif operator == 'NL2SQL':
                    prompt = prompt + f' ```{engineer_plan}```'
                    prompt = prompt + '\n' + 'SQL:'
                    self.logger.log_message(line_limit=cut_log, level='debug',
                        msg=f'[LLM Request] Caller: Executor.process(NL2SQL)\n'
                            f'Query Prompt: {prompt.split(chr(10) + chr(10))[-1][:500]}\nSQL:')

                    sql_out = self.gpt.query(
                        prompt.replace('SQL:', 'Only Output the SQL, DO NOT OUTPUT ENGINEER PLAN or ANYTHING ELSE!\nSQL:')
                    )
                    self.logger.log_message(line_limit=False, level='debug',
                        msg=f'[LLM Response]\nSQL: {sql_out}')
                    sql = parse_any_string(sql_out, code_type='SQL')

                    # Post-process SQL: fix table/column names for original DB
                    sql, matched_headers = post_process_sql(sql, working_df, table_name)
                    attempted_sql = sql

                    # Validate SQL before execution (schema/dialect/table scope)
                    sql = self._validate_sql_before_execution(
                        sql=sql,
                        conn=conn,
                        table_name=table_name,
                        allowed_tables=allowed_tables,
                    )
                    attempted_sql = sql

                    # Execute on the ORIGINAL database connection (not in-memory copy)
                    start_time_sql = time.time()
                    working_df = self._exe_sql(sql, conn)
                    exec_time_ms = (time.time() - start_time_sql) * 1000
                    operator_timings['sql_ms'] += exec_time_ms

                    sql_traces.append({
                        'sql': sql,
                        'exec_time_ms': exec_time_ms,
                        'is_approximate': False,
                        'relative_error': 0.0,
                        'ans': working_df.to_dict() if not working_df.empty else None
                    })

                    output_tbl_str = self._get_table_str(working_df)
                    self.logger.log_message(line_limit=cut_log, level='debug',
                        msg=f'tbl: {output_tbl_str}')

                    record['action_type'] = 'SQL'
                    record['action'] = sql
                    record['output_table'] = output_tbl_str

                    prompt = prompt + f' ```{sql}```'
                    prev_result = f'Get new table after invoke the Executor(NL2SQL) tool:\n/*\n{output_tbl_str}\n*/'
                    prompt = prompt + '\n\n' + QUERY_REACT_EXECUTOR.format(
                        prev_result=prev_result,
                        error_instruction=_REACT_OK,
                        question=question,
                        choices=choices_str,
                        answer_type=answer_type,
                        reasoning_plan=reasoning_plan,
                        error=str(self.last_log)
                    )
                    if use_fsm:
                        error_bound = None
                        actual_cost += cal_tokens(sql_out)

                elif operator == 'LOOKUP':
                    schema = self._fetch_real_schema(conn, allowed_tables=allowed_tables)
                    record['action_type'] = 'LOOKUP'
                    record['action'] = 'Inspect available table schema'
                    record['result'] = self._format_schema_hint(schema)
                    record['verification_feedback'] = {'delta_u': 0.25, 'confidence': 1.0}
                    if not schema:
                        raise ValueError('No usable schema found')
                    prev_result = 'Schema resolved: ' + record['result']
                    prompt += '\n' + prev_result

                elif operator == 'NL2Code':
                    prompt = prompt + f' ```{engineer_plan}```'
                    prompt = prompt + '\n' + 'Python:'
                    self.logger.log_message(line_limit=cut_log, level='debug',
                        msg=f'[LLM Request] Caller: Executor.process(NL2Code)\n'
                            f'Query Prompt: {prompt.split(chr(10) + chr(10))[-1][:500]}\nPython:')

                    _nl2code_prompt = prompt.replace('Python:', 'Only Output the Python, DO NOT OUTPUT ENGINEER PLAN or ANYTHING ELSE!\nPython:')
                    code_out = self.gpt.query(_nl2code_prompt)
                    self.logger.log_message(line_limit=False, level='debug',
                        msg=f'[LLM Response]\nPython: {code_out}')
                    code = parse_any_string(code_out, code_type='Python')

                    # Reject code that creates its own in-memory DB (uses sample data instead of full df)
                    if 'sqlite3.connect' in code and ':memory:' in code:
                        raise ValueError(
                            "Do not create your own database. Use the provided `df` variable "
                            "which contains the full table. For cross-table queries, use "
                            "`tables['table_name']` or `pd.read_sql(sql, conn)`. "
                            "Example: result = df.groupby('col').size().sort_values(ascending=False).head(3)"
                        )

                    _t0_code = time.time()
                    _nl2code_retry = 0
                    full_context_df = get_full_table_df()
                    _all_tables = get_all_tables()
                    code_input_df = working_df
                    # The prompt may show only sampled rows, but standalone NL2Code should run on the full table.
                    # If SQL already produced an intermediate table, keep operating on that intermediate result.
                    if not sql_traces:
                        code_input_df = full_context_df
                    while True:
                        try:
                            working_df = self._exe_code(
                                code,
                                code_input_df,
                                conn=conn,
                                full_df=full_context_df,
                                sample_df=sample_df,
                                all_tables=_all_tables,
                            )
                            break
                        except Exception as _code_err:
                            _nl2code_retry += 1
                            if _nl2code_retry > 2:
                                raise
                            _retry_prompt = (
                                _nl2code_prompt
                                + f'\n\n# Previous code failed:\n```python\n{code}\n```'
                                f'\n# Error: {_code_err}'
                                f'\n# Fix the code and output corrected Python only.'
                                f'\n# Remember: print() the final answer value, do NOT just assign to df.\nPython:'
                            )
                            self.logger.log_message(level='debug',
                                msg=f'NL2Code retry {_nl2code_retry}: {_code_err}')
                            code_out = self.gpt.query(_retry_prompt)
                            code = parse_any_string(code_out, code_type='Python')
                    operator_timings['code_ms'] += (time.time() - _t0_code) * 1000
                    force_nl2code = False  # NL2Code succeeded, release the lock

                    if not isinstance(working_df, pd.DataFrame):
                        non_df_result = working_df
                        candidate_answer = str(non_df_result)
                        working_df = pd.DataFrame({'answer': [non_df_result]})

                    output_tbl_str = self._get_table_str(working_df)
                    self.logger.log_message(line_limit=cut_log, level='debug',
                        msg=f'tbl: {output_tbl_str}')

                    record['action_type'] = 'Python'
                    record['action'] = code
                    record['output_table'] = output_tbl_str

                    prompt = prompt + f' ```{code}```'
                    prev_result = f'Get new table after invoke the Executor(NL2Code) tool:\n/*\n{output_tbl_str}\n*/'
                    prompt = prompt + '\n\n' + QUERY_REACT_EXECUTOR.format(
                        prev_result=prev_result,
                        error_instruction=_REACT_OK,
                        question=question,
                        choices=choices_str,
                        answer_type=answer_type,
                        reasoning_plan=reasoning_plan,
                        error=str(self.last_log)
                    )
                    if use_fsm:
                        error_bound = None
                        actual_cost += cal_tokens(code_out)

                elif operator.startswith('AQP-') and operator != 'AQP-BOOTSTRAP':
                    agg_type = operator.split('-')[1].lower()  # sum, avg, count
                    analysis = sampling_package.get('question_analysis') or {}
                    filter_text = analysis.get('filter_hint') or reasoning_plan or question
                    filters = self._extract_filter_from_plan(filter_text, aqp_artifacts or {})
                    if analysis.get('filter_hint') and not filters:
                        raise ValueError('Approximate predicate could not be resolved')

                    aqp_result = None
                    _t0_aqp = time.time()
                    if aqp_artifacts:
                        if agg_type == 'sum':
                            aqp_result = AQPOperators.estimate_sum(aqp_artifacts, filters)
                        elif agg_type == 'avg':
                            aqp_result = AQPOperators.estimate_avg(aqp_artifacts, filters)
                        elif agg_type == 'count':
                            aqp_result = AQPOperators.estimate_count(aqp_artifacts, filters)

                    if aqp_result:
                        operator_timings['aqp_ms'] += (time.time() - _t0_aqp) * 1000
                        est, ci_lo, ci_hi = aqp_result
                        result_str = json.dumps({
                            'estimate': round(est, 4),
                            'ci_lower': round(ci_lo, 4),
                            'ci_upper': round(ci_hi, 4)
                        })
                        last_result = {'estimate': est, 'ci_lower': ci_lo, 'ci_upper': ci_hi}
                        final_ci = (ci_lo, ci_hi)
                        self.logger.log_message(level='debug',
                            msg=f'AQP-{agg_type.upper()} result: {result_str}')

                        record['action_type'] = f'AQP-{agg_type.upper()}'
                        record['action'] = f'AQP-{agg_type.upper()}(filters={filters})'
                        record['result'] = result_str

                        prev_result = f'AQP-{agg_type.upper()} Result: {result_str}'
                        prompt = prompt + f' ```{engineer_plan}```\n\n' + QUERY_REACT_EXECUTOR.format(
                            prev_result=prev_result,
                            error_instruction=_REACT_OK,
                            question=question,
                            choices=choices_str,
                            answer_type=answer_type,
                            reasoning_plan=reasoning_plan,
                            error='None'
                        )
                        # Compute error_bound from CI width
                        if use_fsm:
                            error_bound = abs(ci_hi - ci_lo) / max(abs(est), 1e-9)
                            actual_cost += 50
                    else:
                        self.logger.log_message(msg=f'AQP failed, falling back to NL2SQL')
                        record['action_type'] = f'AQP-{agg_type.upper()}-FAILED'
                        record['result'] = 'AQP not available, suggesting NL2SQL fallback'
                        if use_fsm:
                            error_bound = 1.0  # failed → high uncertainty

                        prev_result = f'AQP-{agg_type.upper()} failed. Please use NL2SQL instead.'
                        prompt = prompt + f' ```{engineer_plan}```\n\n' + QUERY_REACT_EXECUTOR.format(
                            prev_result=prev_result,
                            error_instruction=_REACT_ERR,
                            question=question,
                            choices=choices_str,
                            answer_type=answer_type,
                            reasoning_plan=reasoning_plan,
                            error='AQP not available'
                        )

                elif operator == 'AQP-BOOTSTRAP':
                    _t0_boot = time.time()
                    if aqp_artifacts:
                        matrix = aqp_artifacts.get('matrix', [])
                        sr = aqp_artifacts.get('sample_rate', 0.1)
                        filters = self._extract_filter_from_plan(engineer_plan, aqp_artifacts)
                        result = AQPOperators.estimate_bootstrap(
                            matrix, sr, est_fun='avg', filter_conditions=filters
                        )
                        if result:
                            est, ci_lo, ci_hi = result
                            result_str = json.dumps({
                                'estimate': round(est, 4),
                                'ci_lower': round(ci_lo, 4),
                                'ci_upper': round(ci_hi, 4)
                            })
                            last_result = {'estimate': est, 'ci_lower': ci_lo, 'ci_upper': ci_hi}
                            final_ci = (ci_lo, ci_hi)
                            record['action_type'] = 'BOOTSTRAP'
                            record['action'] = f'BOOTSTRAP(filters={filters})'
                            record['result'] = result_str
                            if use_fsm:
                                error_bound = abs(ci_hi - ci_lo) / max(abs(est), 1e-9)
                        else:
                            record['action_type'] = 'BOOTSTRAP-FAILED'
                            record['result'] = 'Bootstrap estimation failed'
                            if use_fsm:
                                error_bound = 1.0
                    else:
                        record['action_type'] = 'BOOTSTRAP-FAILED'
                        record['result'] = 'No AQP artifacts'
                        if use_fsm:
                            error_bound = 1.0
                    if use_fsm:
                        actual_cost += 80
                    operator_timings['bootstrap_ms'] += (time.time() - _t0_boot) * 1000

                    prev_result = f'Bootstrap Result: {record.get("result", "N/A")}'
                    prompt = prompt + f' ```{engineer_plan}```\n\n' + QUERY_REACT_EXECUTOR.format(
                        prev_result=prev_result,
                        error_instruction=_REACT_OK,
                        question=question,
                        choices=choices_str,
                        answer_type=answer_type,
                        reasoning_plan=reasoning_plan,
                        error='None'
                    )

                elif operator == 'CORRELATION':
                    _t0_corr = time.time()
                    numeric_cols = list(working_df.select_dtypes(include=['number']).columns)
                    if len(numeric_cols) >= 2:
                        col_x, col_y = numeric_cols[0], numeric_cols[1]
                        data_x = working_df[col_x].dropna().tolist()
                        data_y = working_df[col_y].dropna().tolist()
                        min_len = min(len(data_x), len(data_y))
                        corr = AQPOperators.compute_correlation(data_x[:min_len], data_y[:min_len])
                        result_str = json.dumps({
                            'correlation': round(corr, 4) if corr is not None else None,
                            'columns': [col_x, col_y]
                        })
                        last_result = {'correlation': corr}
                        record['action_type'] = 'CORRELATION'
                        record['action'] = f'CORRELATION({col_x}, {col_y})'
                        record['result'] = result_str
                    else:
                        record['action_type'] = 'CORRELATION-FAILED'
                        record['result'] = 'Need at least 2 numeric columns'

                    prev_result = f'CORRELATION Result: {record.get("result", "N/A")}'
                    operator_timings['correlation_ms'] += (time.time() - _t0_corr) * 1000
                    prompt = prompt + f' ```{engineer_plan}```\n\n' + QUERY_REACT_EXECUTOR.format(
                        prev_result=prev_result,
                        error_instruction=_REACT_OK,
                        question=question,
                        choices=choices_str,
                        answer_type=answer_type,
                        reasoning_plan=reasoning_plan,
                        error='None'
                    )
                    if use_fsm:
                        error_bound = 0.1 if corr is not None else 1.0
                        actual_cost += 50

                elif operator == 'CHOICE-MATCH':
                    if last_result and choices:
                        value = None
                        ci_lo, ci_hi = None, None
                        if 'estimate' in last_result:
                            value = last_result['estimate']
                            ci_lo = last_result.get('ci_lower')
                            ci_hi = last_result.get('ci_upper')
                        elif 'correlation' in last_result:
                            value = last_result['correlation']
                        elif working_df is not None and len(working_df) == 1:
                            value = str(working_df.iloc[0, 0])

                        if value is not None:
                            match_result = AQPOperators.match_to_choices(
                                value, choices, ci_lo, ci_hi
                            )
                            if match_result:
                                final_answer = match_result['choice_letter']
                                result_str = json.dumps(match_result, default=str)
                                record['action_type'] = 'CHOICE-MATCH'
                                record['action'] = f'CHOICE-MATCH(value={value})'
                                record['result'] = result_str
                            else:
                                record['action_type'] = 'CHOICE-MATCH-FAILED'
                                record['result'] = 'No match found'
                        else:
                            record['action_type'] = 'CHOICE-MATCH-FAILED'
                            record['result'] = 'No value to match'
                    else:
                        record['action_type'] = 'CHOICE-MATCH-FAILED'
                        record['result'] = 'No previous result or choices'

                    prev_result = f'CHOICE-MATCH Result: {record.get("result", "N/A")}'
                    prompt = prompt + f' ```{engineer_plan}```\n\n' + QUERY_REACT_EXECUTOR.format(
                        prev_result=prev_result,
                        error_instruction=_REACT_OK,
                        question=question,
                        choices=choices_str,
                        answer_type=answer_type,
                        reasoning_plan=reasoning_plan,
                        error='None'
                    )
                    if use_fsm:
                        error_bound = 0.0 if final_answer else 0.5
                        actual_cost += 30
                elif operator == 'VERIFY':
                    previous = next((r for r in reversed(react_records) if 'candidate_value' in r), None)
                    if previous is None:
                        raise ValueError('Verification requires a candidate')
                    if verification_mode == 'independent_sql':
                        check = self._independent_sql_verification(
                            conn, table_name, allowed_tables, question, previous, choices)
                        passed = check['passed']
                        operator_timings['verify_ms'] += check['elapsed_ms']
                        sql_traces.append({
                            'sql': check['sql'], 'verification': True,
                            'is_approximate': False, 'exec_time_ms': check['elapsed_ms'],
                        })
                        record['action_type'] = 'VERIFY'
                        record['action'] = check['sql']
                        record['result'] = json.dumps({
                            'passed': passed, 'candidate': previous['candidate_value'],
                            'recomputed': check['value'],
                        }, ensure_ascii=False, default=str)
                        source = 'sql:' + fingerprint(check['sql'])
                    else:
                        check_prompt = (
                            'Independently check whether the computation answers the full question. '
                            'Check requested population, filters, grouping, units, ordering, and whether all '
                            'required subgoals are complete. A successful execution alone is insufficient. '
                            'Return JSON only with boolean passed, boolean subgoals_complete, '
                            'a list of checks, and a reason. Mark passed false if evidence is insufficient.\n'
                            + 'Question: ' + question + '\nPlan: ' + str(reasoning_plan)
                            + '\nSchema: ' + self._format_schema_hint(self._fetch_real_schema(conn, allowed_tables=allowed_tables))
                            + '\nComputation: ' + str(previous.get('action', ''))
                            + '\nCandidate: ' + str(previous['candidate_value'])
                            + '\nEvidence: ' + str(previous.get('result') or previous.get('output_table', ''))
                        )
                        raw_check = self.gpt.query(check_prompt)
                        match = re.search(r'\{.*\}', raw_check, re.DOTALL)
                        verdict = json.loads(match.group(0) if match else raw_check)
                        passed = verdict.get('passed') is True and verdict.get('subgoals_complete') is True
                        checks = verdict.get('checks')
                        passed = passed and isinstance(checks, list) and bool(checks)
                        record['action_type'] = 'VERIFY'
                        record['action'] = 'Semantic verification'
                        record['result'] = json.dumps(verdict, ensure_ascii=False)
                        source = 'semantic:' + fingerprint([previous.get('action'), previous['candidate_value']])
                    record['candidate_value'] = previous['candidate_value']
                    record['verification_feedback'] = {
                        'agreement': 1.0 if passed else -1.0,
                        'delta_u': 0.80 if passed else 0.0,
                        'confidence': 0.80 if passed else 0.5,
                        'evidence_source': source,
                        'subgoals_complete': passed,
                        'approximate': previous.get('statistical_bound', False),
                        'statistical_bound': previous.get('statistical_bound', False),
                    }
                    error_bound = previous.get('error_bound', 1.0)
                    prev_result = 'Verification: ' + record['result']
                    prompt += '\n' + prev_result

                else:
                    raise ValueError(f'Unknown operator: {operator}')

                # Successful step: reset consecutive error counters.
                self.err_raise_cnt = 0
                last_error_fingerprint = None
                same_error_streak = 0

                if use_fsm:
                    statistical = operator.startswith('AQP-') and last_result is not None and final_ci is not None
                    if statistical:
                        record['statistical_bound'] = True
                        record['candidate_value'] = last_result.get('estimate')
                        record['error_bound'] = abs(final_ci[1] - final_ci[0]) / (2 * max(abs(last_result['estimate']), 1e-9))
                    elif operator in ('NL2SQL', 'NL2Code'):
                        last_result = None
                        final_ci = None
                        if working_df is not None and (working_df.shape == (1, 1) or answer_type == 'list'
                                or (_is_wikitq_benchmark(bm) and self._wikitq_question_wants_list(question))):
                            record['candidate_value'] = canonical_value(working_df)
                    elif operator == 'VERIFY':
                        record['error_bound'] = error_bound
                    observe_step(record, operator, step_started, tokens_before)
                    if statistical and record['error_bound'] > router.target_epsilon:
                        router.state = FSMState.REFINEMENT
                        record['recovery_requested'] = 'ExpandOrFallbackExact'

            except QueryBudgetExceeded:
                if use_fsm:
                    router.state = FSMState.BUDGET_EXIT
                    router.termination_reason = 'BudgetExit'
                if operator is not None:
                    record['action_type'] = 'BUDGET-EXIT'
                    observe_step(record, operator, step_started, tokens_before, failed=True)
                    react_records.append(record)
                if use_fsm:
                    router.state = FSMState.BUDGET_EXIT
                    router.termination_reason = 'BudgetExit'
                break
            except Exception as e:
                prompt = comein_prompt
                self.logger.log_message(level='error', msg=f'Step {step + 1} error: {e}')
                record['action_type'] = 'ERROR'
                record['error'] = str(e)
                observe_step(record, operator, step_started, tokens_before, failed=True)
                if attempted_sql:
                    record['failed_sql'] = attempted_sql

                err_norm = re.sub(r'\s+', ' ', str(e)).strip().lower()
                if 'nl2sql received python code' in err_norm:
                    force_nl2code = True
                sql_norm = re.sub(r'\s+', ' ', attempted_sql).strip().lower() if attempted_sql else ''
                cur_op = str(record.get('operator', 'UNKNOWN'))
                err_fp = f'{cur_op}|{err_norm}|{sql_norm}'
                if err_fp == last_error_fingerprint:
                    same_error_streak += 1
                else:
                    same_error_streak = 1
                last_error_fingerprint = err_fp
                record['repeat_error_streak'] = same_error_streak

                # SQL failed twice consecutively → switch to NL2Code
                if same_error_streak >= 2 and cur_op == 'NL2SQL':
                    force_nl2code = True

                self._record_error_raise(e)
                if self.err_raise_cnt == 0:
                    # Was reset by _record_error_raise exceeding max
                    react_records.append(record)
                    break

                # Add error to prompt for self-correction, using real DB schema.
                schema_map = self._fetch_real_schema(conn, allowed_tables=allowed_tables)
                schema_hint = self._format_schema_hint(schema_map)
                if not schema_hint and working_df is not None and len(working_df.columns) > 0:
                    schema_hint = f'Available columns in {table_name}: {list(working_df.columns)}'

                failed_sql_hint = f'\nPrevious failed SQL:\n{attempted_sql}' if attempted_sql else ''
                force_replan_hint = ''
                if same_error_streak >= 2:
                    force_replan_hint = (
                        f'\nREPLAN REQUIRED: The same error has occurred {same_error_streak} times consecutively.'
                        '\nYou MUST change the sub-plan and generate a different SQL/operator.'
                        '\nDo NOT repeat the previous SQL.'
                    )

                prev_result = f'Error in previous step: {str(e)}{failed_sql_hint}\n{schema_hint}{force_replan_hint}'
                prompt = prompt + '\n\n' + QUERY_REACT_EXECUTOR.format(
                    prev_result=prev_result,
                    error_instruction=_REACT_ERR,
                    question=question,
                    choices=choices_str,
                    answer_type=answer_type,
                    reasoning_plan=reasoning_plan,
                    error=str(e)
                )
            react_records.append(record)

        if use_fsm and last_result and last_result.get('estimate') is not None:
            final_answer = str(last_result['estimate'])
        # Use candidate_answer from NL2Code scalar path if no final_answer yet
        if final_answer is None and candidate_answer is not None:
            final_answer = candidate_answer

        # One-shot judge check before final answer extraction
        judge_hint = None
        judge_flagged = False
        if judge and not use_fsm and working_df is not None and len(working_df) > 0 and self._needs_judge(working_df, answer_type):
            previous_context = str([r.get('action') for r in react_records[-3:]])
            judge_result = judge.judge_execution(
                step_description='Final answer extraction',
                step_result=self._get_table_str(working_df),
                question=question,
                plan=reasoning_plan,
                previous_context=previous_context
            )
            if not judge_result.get('step_ok', True):
                issue = judge_result.get('issue', '')
                self.logger.log_message(level='debug',
                    msg=f'Judge flagged final result: {issue}')
                # Ignore judge hints that suggest value mapping/labeling — the raw DB values are the answer
                _IGNORE_PATTERNS = ('map', 'label', 'convert', 'translate', 'correspond', 'represent', 'actual name', 'numeric code')
                if any(p in issue.lower() for p in _IGNORE_PATTERNS):
                    self.logger.log_message(level='debug',
                        msg=f'Judge suggestion ignored (value mapping): {issue}')
                else:
                    judge_hint = judge_result.get('suggestion')
                    judge_flagged = True
                    # If judge flagged a column name mismatch, clear result and output None.
                    if 'column' in issue.lower() and ('mismatch' in issue.lower() or 'not exist' in issue.lower() or 'wrong' in issue.lower() or 'no such' in issue.lower()):
                        working_df = pd.DataFrame()
                        judge_hint = 'The queried column does not match the question. The data does not contain this information. Output None.'
                        judge_flagged = False  # already handled by clearing df
                    else:
                        # Try a correction query based on judge's suggestion
                        correction_answer = self._try_judge_correction(
                            question, working_df, judge_hint, conn, table_name, answer_type, choices
                        )
                        if correction_answer is not None:
                            final_answer = correction_answer
                            judge_flagged = False

        # Build final result
        # If judge flagged the result, skip direct extraction and use _direct_answer with hint
        if final_answer is None and judge_flagged and judge_hint:
            final_answer = direct_answer(question, working_df, choices, judge_hint=judge_hint, answer_type=answer_type)

        if final_answer is None and working_df is not None and len(working_df) > 0:
            if choices:
                first_val = str(working_df.iloc[0, 0]) if len(working_df.columns) > 0 else ''
                match_result = AQPOperators.match_to_choices(first_val, choices)
                if match_result:
                    final_answer = match_result['choice_letter']
            elif answer_type == 'list' and len(working_df.columns) > 0 and sql_traces:
                # For list answers from SQL: extract first column, deduplicate
                vals = working_df.iloc[:, 0].dropna().unique().tolist()
                final_answer = str(vals)
            elif _is_wikitq_benchmark(bm) and self._wikitq_question_wants_list(question) and len(working_df.columns) > 0:
                vals = working_df.iloc[:, 0].dropna().tolist()
                if vals:
                    final_answer = str(vals)
            elif len(working_df) == 1 and len(working_df.columns) == 1:
                # Single cell result: take directly regardless of FSM mode
                cell = working_df.iloc[0, 0]
                final_answer = 'None' if (cell is None or (isinstance(cell, float) and pd.isna(cell))) else str(cell)
            elif not use_fsm:
                first_val = str(working_df.iloc[0, 0]) if len(working_df.columns) > 0 else ''
                final_answer = first_val

        # Fallback: use LLM to interpret multi-row results
        if final_answer is None:
            # If SQL was executed and returned empty, don't fall back to sample_df —
            # the empty result IS the answer (e.g. "Unsupported" for fact-checking questions).
            sql_ran = bool(sql_traces)
            working_empty = working_df is None or len(working_df) == 0
            fallback_df = working_df if (not working_empty) else (None if sql_ran else sample_df)
            final_answer = direct_answer(question, fallback_df, choices, judge_hint=judge_hint, answer_type=answer_type)

        # Summarize forced AQP vs SQL results
        if forced_aqp_result:
            _est, _ci_lo, _ci_hi = forced_aqp_result
            self.logger.log_message(
                msg=f'[Result Comparison] '
                    f'AQP estimate={_est:.4f} CI=[{_ci_lo:.4f}, {_ci_hi:.4f}] | '
                    f'SQL answer={final_answer}'
            )

        if _is_wikitq_benchmark(bm):
            final_answer = self._postprocess_wikitq_final_answer(question, final_answer)

        execution_result = {
            'answer': final_answer,
            'status': 'ok',
            'react_records': react_records,
            'sql_traces': sql_traces,
            'operator_timings': operator_timings,
            'point_estimate': last_result.get('estimate') if last_result else None,
            'ci_lower': final_ci[0] if final_ci else None,
            'ci_upper': final_ci[1] if final_ci else None,
            'matched_choice': None,
            'aqp_estimate': forced_aqp_result[0] if forced_aqp_result else None,
            'aqp_ci_lower': forced_aqp_result[1] if forced_aqp_result else None,
            'aqp_ci_upper': forced_aqp_result[2] if forced_aqp_result else None,
        }

        self.logger.log_message(msg=f'Executor final answer: {final_answer}')

        # Export FSM stats after case ends
        if use_fsm and router:
            execution_result['observations'] = list(router.step_records)
            execution_result['verification_status'] = 'Verified' if router.state == FSMState.TERMINAL else 'Unverified'
            execution_result['termination_reason'] = router.termination_reason or 'StepLimit'
            execution_result['evidence_score'] = router.evidence_score
            execution_result['status'] = 'ok' if router.state == FSMState.TERMINAL else 'unverified'
            execution_result['recovery_requested'] = router.state == FSMState.REFINEMENT
            execution_result['error_bound'] = next((r.get('error_bound') for r in reversed(react_records) if r.get('statistical_bound')), None)

        return execution_result

    def _get_estimated_exact_latency(self, sampling_package):
        from .cost_latency_estimator import CostLatencyEstimator
        rows = sampling_package.get('row_count', 0)
        columns = len(sampling_package.get('columns', []))
        return CostLatencyEstimator().estimate_latency('NL2SQL', (rows, columns))

    def _needs_judge(self, working_df, answer_type):
        """Rule-based gate: only invoke LLM judge when result looks suspicious."""
        if working_df is None or len(working_df) == 0:
            return False
        n_rows, n_cols = len(working_df), len(working_df.columns)
        if n_rows == 1 and n_cols == 1:
            return False
        if n_cols == 1 and n_rows <= 10:
            return False
        if answer_type in ('bool', 'number') and n_cols > 2:
            return True
        if n_cols > 5:
            return True
        return False

    def _try_judge_correction(self, question, working_df, judge_hint, conn, table_name, answer_type, choices):
        """Attempt a correction query based on judge's suggestion instead of falling back to _direct_answer."""
        if not conn or not table_name:
            return None
        schema_str = self._get_table_str(working_df) if working_df is not None and len(working_df) > 0 else ''
        correction_prompt = (
            f"The previous query result was flagged by quality check: {judge_hint}\n\n"
            f"Question: {question}\n"
            f"Current result:\n{schema_str}\n\n"
            f"Write a single corrective SQL query on table `{table_name}` to get the correct answer.\n"
            f"SQL:"
        )
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(self.gpt.query, correction_prompt)
                sql_out = future.result(timeout=45)
            sql = parse_any_string(sql_out, code_type='SQL')
            if not sql:
                return None
            sql, _ = post_process_sql(sql, working_df, table_name)
            result_df = pd.read_sql(sql, conn)
            if result_df is None or len(result_df) == 0:
                return None
            if len(result_df) == 1 and len(result_df.columns) == 1:
                cell = result_df.iloc[0, 0]
                if cell is None or (isinstance(cell, float) and pd.isna(cell)):
                    return None
                return str(cell)
            return self._direct_answer(question, result_df, choices, judge_hint=None, answer_type=answer_type)
        except (FuturesTimeoutError, Exception):
            return None

    def _direct_answer(self, question, df, choices, judge_hint=None, answer_type='free_form'):
        """Last resort: ask LLM to directly answer from available data."""
        table_str = self._get_table_str(df) if df is not None and len(df) > 0 else 'No data available'

        if choices:
            choices_str = '\n'.join([f'{chr(65 + i)}) {c}' for i, c in enumerate(choices)])
            prompt = (
                f'Based on the following data, answer the question. '
                f'Output ONLY the choice letter (A, B, C, or D).\n\n'
                f'Data:\n{table_str}\n\n'
                f'Question: {question}\n'
                f'Choices:\n{choices_str}\n\n'
                f'Answer:'
            )
        else:
            # Build type-specific instruction based on answer_type
            type_hints = {
                'bool': (
                    '- This is a yes/no or fact verification question\n'
                    '- For existence/verification: output "Supported" if evidence exists in data, "Unsupported" if no evidence or NULL/empty values\n'
                    '- For yes/no: output True or False only\n'
                ),
                'number': '- This is a numeric question: output the number only (no units, no explanation)\n',
                'list': (
                    "- This is a list question: output a Python list literal only, e.g. ['a', 'b', 'c']\n"
                    "- Include ONLY items that satisfy the question's condition — do NOT output the entire column\n"
                    "- Deduplicate: each item must appear exactly once unless the question explicitly asks for duplicates\n"
                    "- Do NOT nest lists: output ['a', 'b'] not [['a'], ['b']]\n"
                    "- Order: preserve the order returned by the query (do NOT sort unless asked)\n"
                ),
            }
            q_lower = question.lower()
            if answer_type in type_hints:
                type_hint = type_hints[answer_type]
            elif any(kw in q_lower for kw in ('how many', 'how much', 'what number', 'count', 'total', 'sum', 'average')):
                type_hint = '- This is a numeric question: output the number only\n'
            elif any(kw in q_lower for kw in ('how long', 'how far', 'how old', 'how often')):
                type_hint = '- Output a specific value (e.g. "17 years", "3 times") — NOT True/False\n'
            elif any(kw in q_lower for kw in ('is ', 'are ', 'was ', 'were ', 'did ', 'does ', 'do ')):
                type_hint = '- Look for the specific value in the data that answers this question. Only output True/False if the question is purely yes/no with no entity to name.\n'
            else:
                wants_dict = any(kw in q_lower for kw in ('dict', 'full row', 'entire row'))
                type_hint = '- Row/dict question: output the full row as a Python dict\n' if wants_dict else '- Other: output the specific field value only, NOT the entire row or dict\n'

            prompt = (
                f'Based on the following data, answer the question directly.\n'
                f'Output ONLY the answer value with no explanation.\n'
                f'{type_hint}\n'
                f'Data:\n{table_str}\n\n'
                f'Question: {question}\n'
                f'Answer:'
            )
        if judge_hint:
            prompt = f'Note from quality check: {judge_hint}\n\n' + prompt
        self.logger.log_message(line_limit=cut_log, level='debug',
            msg=f'[LLM Request] Caller: Executor._direct_answer\nQuery Prompt: {prompt[:500]}')
        raw = self.gpt.query(prompt)
        self.logger.log_message(line_limit=False, level='debug',
            msg=f'[LLM Response]\nDirect answer: {raw}')

        if choices:
            match = re.search(r'([A-D])', raw)
            if match:
                return match.group(1)
            return raw.strip()[:1] if raw else 'A'

        result = raw.strip()
        # Fallback: if LLM returned empty, take first column of df directly
        if not result and df is not None and len(df) > 0 and len(df.columns) > 0:
            if answer_type == 'list' or len(df) > 1:
                vals = df.iloc[:, 0].dropna().tolist()
                result = str(vals) if len(vals) != 1 else str(vals[0])
            else:
                cell = df.iloc[0, 0]
                result = 'None' if (cell is None or (isinstance(cell, float) and pd.isna(cell))) else str(cell)
        # Last resort: empty result means no answer found
        if not result:
            result = 'None'

        # Post-process bool: force True/False even if LLM returned noise
        if answer_type == 'bool' and result not in ('True', 'False'):
            low = result.lower()
            if 'true' in low or 'yes' in low:
                result = 'True'
            elif 'false' in low or 'no' in low:
                result = 'False'

        # Post-process list answers: flatten nested lists only
        if answer_type == 'list' and result:
            try:
                import ast
                parsed = ast.literal_eval(result)
                if isinstance(parsed, list):
                    flat = []
                    for item in parsed:
                        if isinstance(item, list):
                            flat.extend(item)
                        else:
                            flat.append(item)
                    result = str(flat)
            except Exception:
                # Comma-separated string → convert to list
                if ',' in result and not result.startswith('['):
                    items = [x.strip() for x in result.split(',') if x.strip()]
                    result = str(items)

        return result
