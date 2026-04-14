"""
FSM cross-case statistics: tracks (state, operator) performance across benchmark cases.
Persists to JSON for cumulative learning across experiment runs.
"""
import json
import os
from collections import defaultdict

GAMMA = 0.8  # discount factor for rounds_saved attribution


def _default_entry():
    return {'count': 0, 'avg_delta_error': 0.0, 'avg_cost': 0.0, 'avg_rounds_saved': 0.0}


class FSMStats:
    def __init__(self, stats_path=None):
        self.stats_path = stats_path
        # stats[state][operator] = {count, avg_delta_error, avg_cost, avg_rounds_saved}
        self.stats = defaultdict(lambda: defaultdict(_default_entry))
        if stats_path and os.path.exists(stats_path):
            self._load()

    def _load(self):
        with open(self.stats_path, 'r') as f:
            raw = json.load(f)
        for state, ops in raw.items():
            for op, entry in ops.items():
                self.stats[state][op] = entry

    def save(self):
        if not self.stats_path:
            return
        os.makedirs(os.path.dirname(self.stats_path), exist_ok=True)
        out = {s: dict(ops) for s, ops in self.stats.items()}
        with open(self.stats_path, 'w') as f:
            json.dump(out, f, indent=2)

    def update(self, step_records, total_rounds, max_rounds=10):
        """
        Update stats after one case finishes.

        step_records: list of dicts with keys:
            fsm_state, operator, error_bound, prev_error_bound, token_cost
        total_rounds: actual number of rounds used
        """
        n = len(step_records)
        rounds_saved_total = max_rounds - total_rounds

        for i, rec in enumerate(step_records):
            state = rec.get('fsm_state')
            op = rec.get('operator')
            if not state or not op:
                continue

            cost = rec.get('token_cost', 0) or 0
            prev_eb = rec.get('prev_error_bound', 1.0) or 1.0
            cur_eb = rec.get('error_bound', 1.0) or 1.0
            delta_error = max(0.0, prev_eb - cur_eb)

            # Discount rounds_saved: later steps get more credit
            rounds_contrib = rounds_saved_total * (GAMMA ** (n - 1 - i))

            entry = self.stats[state][op]
            c = entry['count']
            # Exponential moving average
            entry['avg_delta_error'] = (entry['avg_delta_error'] * c + delta_error) / (c + 1)
            entry['avg_cost'] = (entry['avg_cost'] * c + cost) / (c + 1)
            entry['avg_rounds_saved'] = (entry['avg_rounds_saved'] * c + rounds_contrib) / (c + 1)
            entry['count'] = c + 1

    def get_historical_gain(self, state, operator, min_samples=5):
        """Return historical avg_delta_error if enough samples, else None."""
        entry = self.stats.get(state, {}).get(operator)
        if entry and entry['count'] >= min_samples:
            return entry['avg_delta_error']
        return None
