"""
Unified AQP operator wrapper.
Uses python_aqpp when installed and a local NumPy fallback otherwise.
"""
import math
import sqlite3
import pandas as pd
import numpy as np

try:
    from ..third_party.aqppp.python_aqpp import (
        Aqpp, Condition, Sampling, StratifiedSampling,
        Tool, Precompute, Bootstrap, QueryTemplate, Settings
    )
    AQPP_AVAILABLE = True
except Exception:
    AQPP_AVAILABLE = False


class AQPOperators:
    """Unified interface to all AQP operators from python_aqpp."""

    CI_INDEX = 1.96  # 95% confidence

    @staticmethod
    def is_available():
        return True

    @staticmethod
    def build_artifacts(conn_or_df, table_name, target_col, condition_cols=None,
                        sample_rate=0.1, max_sample_rows=200000, filter_hint=None):
        """Build a uniform probability sample separately from the reasoning view."""
        if not 0 < float(sample_rate) <= 1:
            raise ValueError('Sample rate must lie in (0, 1]')
        condition_cols = list(condition_cols or [])
        is_expr = any(op in target_col for op in ('*', '+', '-', '/'))
        target_alias = '__target__' if is_expr else target_col
        cap = min(int(max_sample_rows), 20000)
        if cap < 2:
            return None
        if isinstance(conn_or_df, pd.DataFrame):
            population = len(conn_or_df)
            reservoir = conn_or_df.sample(n=min(cap, population), random_state=42).copy()
            if is_expr:
                try:
                    reservoir[target_alias] = reservoir.eval(target_col)
                except Exception:
                    return None
        else:
            safe_table = str(table_name).replace('"', '""')
            population = int(conn_or_df.execute(f'SELECT COUNT(*) FROM "{safe_table}"').fetchone()[0])
            target_sql = target_col if is_expr else '"' + target_col.replace('"', '""') + '"'
            projection = target_sql + ' AS "' + target_alias.replace('"', '""') + '"'
            for column in condition_cols:
                if column != target_alias:
                    projection += ', "' + column.replace('"', '""') + '"'
            try:
                reservoir = pd.read_sql(f'SELECT {projection} FROM "{safe_table}" ORDER BY RANDOM() LIMIT {cap}', conn_or_df)
            except Exception:
                return None
        if population < 2 or target_alias not in reservoir:
            return None
        working = pd.DataFrame(index=reservoir.index)
        numeric = pd.to_numeric(reservoir[target_alias], errors='coerce')
        if (reservoir[target_alias].notna() & numeric.isna()).any():
            return None
        working[target_alias] = numeric.fillna(0.0)
        dates = []
        valid_columns = []
        for column in condition_cols:
            if column not in reservoir:
                return None
            numeric = pd.to_numeric(reservoir[column], errors='coerce')
            if (reservoir[column].notna() & numeric.isna()).any():
                converted = pd.to_datetime(reservoir[column], errors='coerce')
                if (reservoir[column].notna() & converted.isna()).any():
                    return None
                numeric = pd.to_numeric(converted.dt.strftime('%Y%m%d'), errors='coerce')
                dates.append(column)
            working[column] = numeric
            valid_columns.append(column)
        pool = [working[c].astype(float).tolist() for c in [target_alias] + valid_columns]
        if not np.isfinite(np.asarray(pool[0])).all():
            return None
        size = min(len(working), max(2, int(math.ceil(population * sample_rate))))
        artifacts = {
            'target_column': target_alias, 'target_expr': target_col,
            'condition_columns': valid_columns, 'date_columns': dates,
            'sampling_design': 'uniform_without_replacement',
            'total_rows': population, 'max_sample_rows': len(working),
            '_reservoir_matrix': pool, 'mtl_points': None, 'mtl_res': None,
        }
        AQPOperators._reveal_sample(artifacts, size)
        return artifacts

    @staticmethod
    def _reveal_sample(artifacts, size):
        artifacts['matrix'] = [column[:size] for column in artifacts['_reservoir_matrix']]
        artifacts['small_matrix'] = [column[:max(2, size // 3)] for column in artifacts['matrix']]
        artifacts['sample_row_num'] = size
        artifacts['sample_rate'] = size / artifacts['total_rows']
        artifacts['inclusion_probability'] = artifacts['sample_rate']

    @staticmethod
    def expand_artifacts(artifacts, relative_half_width, epsilon=0.05):
        if not artifacts or not math.isfinite(relative_half_width) or epsilon <= 0 or relative_half_width <= epsilon:
            return False
        size = artifacts['sample_row_num']
        cap = artifacts['max_sample_rows']
        target = min(cap, max(size + 1, math.ceil(size * (relative_half_width / epsilon) ** 2)))
        if target <= size:
            return False
        AQPOperators._reveal_sample(artifacts, target)
        return True

    @staticmethod
    def _uniform_estimate(artifacts, kind, filter_conditions=None):
        matrix = np.asarray(artifacts['matrix'], dtype=float)
        n = matrix.shape[1]
        population = artifacts['total_rows']
        if n < 2 or population < n:
            return None
        mask = np.ones(n, dtype=bool)
        columns = artifacts['condition_columns']
        for condition in filter_conditions or []:
            if condition.get('column') not in columns:
                return None
            values = matrix[1 + columns.index(condition['column'])]
            mask &= np.isfinite(values) & (values >= float(condition.get('lb', -np.inf))) & (values <= float(condition.get('ub', np.inf)))
        if not mask.any() and n < population:
            return None
        x = mask.astype(float)
        g = x if kind == 'count' else np.where(mask, matrix[0], 0.0)
        if kind == 'avg':
            if x.sum() == 0:
                return None
            point = float(g.sum() / x.sum())
            residual = g - point * x
            variance = population ** 2 * (1 - n / population) * residual.var(ddof=1) / n
            se = math.sqrt(max(0, variance)) / (population * x.mean())
        else:
            point = float(population * g.mean())
            variance = population ** 2 * (1 - n / population) * g.var(ddof=1) / n
            se = math.sqrt(max(0, variance))
        half_width = AQPOperators.CI_INDEX * se
        return point, point - half_width, point + half_width

    @staticmethod
    def _build_demands(filter_conditions, condition_columns):
        """Convert filter dict to Condition list."""
        demands = []
        filter_map = {}
        if isinstance(filter_conditions, list):
            for item in filter_conditions:
                if isinstance(item, dict) and 'column' in item:
                    filter_map[item['column']] = item

        for col in condition_columns:
            item = filter_map.get(col, {})
            lb = float(item.get('lb', float('-inf')))
            ub = float(item.get('ub', float('inf')))
            demands.append(Condition(lb=lb, ub=ub))

        if not demands and not condition_columns:
            # No conditions - empty demand list
            pass

        return demands

    @staticmethod
    def _filtered_target(artifacts, filter_conditions=None):
        """Return sampled target values satisfying the supplied ranges."""
        matrix = np.asarray(artifacts["matrix"], dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            return np.asarray([], dtype=float)
        mask = np.ones(matrix.shape[1], dtype=bool)
        filter_map = {
            item.get("column"): item
            for item in (filter_conditions or [])
            if isinstance(item, dict) and item.get("column")
        }
        for index, column in enumerate(artifacts.get("condition_columns", []), start=1):
            if index >= matrix.shape[0]:
                break
            item = filter_map.get(column, {})
            lower = float(item.get("lb", float("-inf")))
            upper = float(item.get("ub", float("inf")))
            mask &= (matrix[index] >= lower) & (matrix[index] <= upper)
        values = matrix[0, mask]
        return values[np.isfinite(values)]

    @staticmethod
    def _sum_estimate(values, sample_rate):
        """Estimate a population sum and normal-approximation confidence interval."""
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return 0.0, 0.0, 0.0
        rate = max(float(sample_rate), 1e-8)
        point = float(values.sum() / rate)
        if values.size < 2:
            return point, point, point
        standard_error = math.sqrt(values.size * float(values.var(ddof=1))) / rate
        half_width = AQPOperators.CI_INDEX * standard_error
        return point, point - half_width, point + half_width

    @staticmethod
    def estimate_sum(artifacts, filter_conditions=None):
        """
        Estimate SUM using AQP++.
        Returns (estimate, ci_lower, ci_upper) or None on error.
        """
        if artifacts and artifacts.get('sampling_design') == 'uniform_without_replacement':
            return AQPOperators._uniform_estimate(artifacts, 'sum', filter_conditions)

        if not artifacts:
            return None

        if not AQPP_AVAILABLE or artifacts.get("mtl_points") is None:
            values = AQPOperators._filtered_target(artifacts, filter_conditions)
            return AQPOperators._sum_estimate(values, artifacts["sample_rate"])

        try:
            demands = AQPOperators._build_demands(
                filter_conditions or [],
                artifacts.get('condition_columns', [])
            )
            aqpp = Aqpp(
                sample_row_num=artifacts['sample_row_num'],
                sample_rate=artifacts['sample_rate'],
                ci_index=AQPOperators.CI_INDEX
            )
            point, ci = aqpp.aqpp_sum_query(
                0, artifacts['matrix'], artifacts['small_matrix'],
                artifacts['mtl_points'], artifacts['mtl_res'], demands
            )
            return float(point), float(point - ci), float(point + ci)
        except Exception:
            return None

    @staticmethod
    def estimate_count(artifacts, filter_conditions=None):
        """
        Estimate COUNT using sampling with ones-vector.
        Returns (estimate, ci_lower, ci_upper) or None on error.
        """
        if artifacts and artifacts.get('sampling_design') == 'uniform_without_replacement':
            return AQPOperators._uniform_estimate(artifacts, 'count', filter_conditions)

        if not artifacts:
            return None

        if not AQPP_AVAILABLE:
            sample_size = len(artifacts["matrix"][0])
            matched = len(AQPOperators._filtered_target(artifacts, filter_conditions))
            rate = max(float(artifacts["sample_rate"]), 1e-8)
            point = matched / rate
            if sample_size < 2:
                return float(point), float(point), float(point)
            proportion = matched / sample_size
            standard_error = math.sqrt(sample_size * proportion * (1.0 - proportion)) / rate
            half_width = AQPOperators.CI_INDEX * standard_error
            return float(point), float(max(0.0, point - half_width)), float(point + half_width)

        try:
            demands = AQPOperators._build_demands(
                filter_conditions or [],
                artifacts.get('condition_columns', [])
            )
            matrix = artifacts['matrix']
            # Replace target column with ones for counting
            ones_matrix = [[1.0] * len(matrix[0])]
            for i in range(1, len(matrix)):
                ones_matrix.append(matrix[i])

            sampler = Sampling(artifacts['sample_rate'], AQPOperators.CI_INDEX)
            point, ci = sampler.sampling_for_sum_query(ones_matrix, demands)
            return float(point), float(point - ci), float(point + ci)
        except Exception:
            return None

    @staticmethod
    def estimate_avg(artifacts, filter_conditions=None):
        """
        Estimate AVG using SUM/COUNT.
        Returns (estimate, ci_lower, ci_upper) or None on error.
        """
        if artifacts and artifacts.get('sampling_design') == 'uniform_without_replacement':
            return AQPOperators._uniform_estimate(artifacts, 'avg', filter_conditions)

        sum_result = AQPOperators.estimate_sum(artifacts, filter_conditions)
        count_result = AQPOperators.estimate_count(artifacts, filter_conditions)

        if sum_result is None or count_result is None:
            return None

        sum_est, sum_lo, sum_hi = sum_result
        count_est, count_lo, count_hi = count_result

        if abs(count_est) < 1e-9:
            return None

        avg_est = sum_est / count_est
        # Propagate CI via ratio uncertainty
        sum_ci = (sum_hi - sum_lo) / 2
        count_ci = (count_hi - count_lo) / 2
        rel_sum = abs(sum_ci) / max(abs(sum_est), 1e-9)
        rel_count = abs(count_ci) / max(abs(count_est), 1e-9)
        avg_ci = abs(avg_est) * (rel_sum + rel_count)

        return float(avg_est), float(avg_est - avg_ci), float(avg_est + avg_ci)

    @staticmethod
    def estimate_bootstrap(sample_data, sample_rate, est_fun='avg',
                           filter_conditions=None, resample_num=500, ci_level=0.95):
        """
        Bootstrap estimation.
        sample_data: column-major List[List[float]], [0]=target, rest=conditions
        Returns (estimate, ci_lower, ci_upper) or None on error.
        """
        try:
            if not AQPP_AVAILABLE:
                matrix = np.asarray(sample_data, dtype=float)
                if matrix.ndim != 2 or matrix.shape[1] == 0:
                    return None
                mask = np.ones(matrix.shape[1], dtype=bool)
                for index, item in enumerate(filter_conditions or [], start=1):
                    if index >= matrix.shape[0]:
                        break
                    lower = float(item.get("lb", float("-inf")))
                    upper = float(item.get("ub", float("inf")))
                    mask &= (matrix[index] >= lower) & (matrix[index] <= upper)
                values = matrix[0, mask]
                values = values[np.isfinite(values)]
                if values.size == 0:
                    return None
                rng = np.random.default_rng(42)
                draws = rng.choice(values, size=(resample_num, values.size), replace=True)
                rate = max(float(sample_rate), 1e-8)
                if est_fun == "sum":
                    estimates = draws.sum(axis=1) / rate
                    point = values.sum() / rate
                elif est_fun == "count":
                    estimates = np.full(resample_num, values.size / rate)
                    point = values.size / rate
                elif est_fun in ("variance", "var"):
                    estimates = draws.var(axis=1)
                    point = values.var()
                elif est_fun in ("median", "percentile"):
                    estimates = np.median(draws, axis=1)
                    point = np.median(values)
                else:
                    estimates = draws.mean(axis=1)
                    point = values.mean()
                alpha = (1.0 - ci_level) / 2.0
                lower, upper = np.quantile(estimates, [alpha, 1.0 - alpha])
                return float(point), float(lower), float(upper)

            query_condition = []
            if filter_conditions:
                conds = []
                for fc in filter_conditions:
                    lb = float(fc.get('lb', float('-inf')))
                    ub = float(fc.get('ub', float('inf')))
                    conds.append(Condition(lb=lb, ub=ub))
                query_condition = [conds]
            else:
                query_condition = [[]]

            result = Bootstrap.bootstrap_estimator(
                sample_data,
                sample_rate=sample_rate,
                query_condition=query_condition,
                est_fun=est_fun,
                resample_num=resample_num,
                ci_level=ci_level,
                rand_seed=42
            )
            return float(result[0]), float(result[1]), float(result[2])
        except Exception:
            return None

    @staticmethod
    def compute_correlation(data_x, data_y):
        """Compute Pearson correlation between two lists."""
        if AQPP_AVAILABLE:
            try:
                return float(Tool.compute_correlation(data_x, data_y))
            except Exception:
                pass
        # Fallback to numpy
        try:
            x = np.array(data_x, dtype=float)
            y = np.array(data_y, dtype=float)
            mask = ~(np.isnan(x) | np.isnan(y))
            x, y = x[mask], y[mask]
            if len(x) < 2:
                return None
            return float(np.corrcoef(x, y)[0, 1])
        except Exception:
            return None

    @staticmethod
    def match_to_choices(value, choices, ci_lower=None, ci_upper=None, tolerance=0.05):
        """
        Match a numeric value (with optional CI) against multiple-choice options.

        Returns dict: {matched_choice, choice_letter, choice_value, distance, within_ci}
        """
        if not choices:
            return None

        # Try to parse choices as numbers
        numeric_choices = {}
        for i, c in enumerate(choices):
            letter = chr(65 + i)
            try:
                val = float(str(c).replace(',', '').replace('%', '').strip())
                numeric_choices[letter] = val
            except (ValueError, TypeError):
                numeric_choices[letter] = None

        # If value is numeric and we have numeric choices
        try:
            value_float = float(value)
        except (ValueError, TypeError):
            # Text matching fallback
            value_str = str(value).strip().lower()
            for i, c in enumerate(choices):
                letter = chr(65 + i)
                if value_str in str(c).strip().lower() or str(c).strip().lower() in value_str:
                    return {
                        'matched_choice': str(c),
                        'choice_letter': letter,
                        'choice_value': str(c),
                        'distance': 0,
                        'within_ci': True
                    }
            return None

        best_letter = None
        best_distance = float('inf')
        best_within_ci = False

        for letter, num_val in numeric_choices.items():
            if num_val is None:
                continue
            distance = abs(value_float - num_val)

            within_ci = True
            if ci_lower is not None and ci_upper is not None:
                within_ci = ci_lower <= num_val <= ci_upper

            # Use tolerance band
            tol_band = max(abs(value_float * tolerance), 1.0)
            if ci_lower is not None and ci_upper is not None:
                tol_band = max(tol_band, (ci_upper - ci_lower) / 2)

            if distance < best_distance:
                best_distance = distance
                best_letter = letter
                best_within_ci = within_ci

        if best_letter is None:
            return None

        idx = ord(best_letter) - 65
        return {
            'matched_choice': str(choices[idx]),
            'choice_letter': best_letter,
            'choice_value': numeric_choices[best_letter],
            'distance': best_distance,
            'within_ci': best_within_ci
        }

    @staticmethod
    def fuzzy_score(value, correct_value, tolerance=0.05):
        """
        Compute a continuous score [0, 1] instead of binary 0/1.
        Score = 1.0 if exact match, decreases linearly within tolerance band.
        """
        try:
            v = float(value)
            c = float(correct_value)
            if abs(c) < 1e-9:
                return 1.0 if abs(v) < 1e-9 else 0.0
            rel_err = abs(v - c) / abs(c)
            if rel_err <= tolerance:
                return 1.0
            elif rel_err <= tolerance * 3:
                return max(0.0, 1.0 - (rel_err - tolerance) / (tolerance * 2))
            else:
                return 0.0
        except (ValueError, TypeError):
            return 1.0 if str(value).strip() == str(correct_value).strip() else 0.0
