"""Label-free, across-query calibration of operator observations."""
import copy
import json
import math
import os


class FSMStats:
    VERSION = 2

    def __init__(self, stats_path=None, beta=0.30, beta_min=0.05,
                 prior_strength=5.0, read_only=False):
        if not 0 < beta <= 1 or not 0 < beta_min <= 1 or prior_strength < 0:
            raise ValueError('Invalid calibration parameters')
        self.stats_path = stats_path
        self.beta = float(beta)
        self.beta_min = float(beta_min)
        self.prior_strength = float(prior_strength)
        self.read_only = read_only
        self.stats = {}
        self.query_count = 0
        if stats_path and os.path.exists(stats_path):
            with open(stats_path, encoding='utf-8') as stream:
                raw = json.load(stream)
            if raw.get('version') != self.VERSION:
                raise ValueError('Incompatible statistics; start a new experiment run')
            self.stats = raw['stats']
            self.query_count = raw.get('query_count', 0)

    def snapshot(self):
        return copy.deepcopy(self)

    def reset(self):
        if not self.read_only:
            self.stats = {}
            self.query_count = 0

    def estimates(self, context, operator, priors):
        entry = self.stats.get(context, {}).get(operator, {})
        count = entry.get('count', 0)
        weight = count / (count + self.prior_strength) if count else 0.0
        values = {key: weight * entry.get(key, value) + (1 - weight) * value
                  for key, value in priors.items()}
        values['count'] = count
        values['context_count'] = sum(x['count'] for x in self.stats.get(context, {}).values())
        return values

    def update(self, step_records, total_rounds=None, max_rounds=None,
               verified=False, eta=0.60, gamma=0.90):
        if self.read_only:
            return
        records = [r for r in step_records if r.get('context_key') and r.get('operator')]
        for index, record in enumerate(records):
            confidence = float(record.get('feedback_confidence', 0.0))
            rate = self.beta * max(self.beta_min, min(1.0, confidence))
            terminal_credit = float(verified) * gamma ** (len(records) - 1 - index)
            credit = eta * float(record.get('local_progress', 0)) + (1 - eta) * terminal_credit
            targets = {
                'gain': max(0.0, min(1.0, credit)),
                'token_cost': max(0.0, min(1e6, float(record.get('token_cost', 0)))),
                'latency_ms': max(0.0, min(1e6, float(record.get('latency_ms', 0)))),
                'failure': float(bool(record.get('failed', False))),
            }
            if not all(math.isfinite(x) for x in targets.values()):
                continue
            ops = self.stats.setdefault(record['context_key'], {})
            entry = ops.setdefault(record['operator'], {'count': 0})
            for key, value in targets.items():
                entry[key] = value if entry['count'] == 0 else (1 - rate) * entry[key] + rate * value
            entry['count'] += 1
            entry['last_update_rate'] = rate
        self.query_count += 1

    def save(self):
        if self.read_only or not self.stats_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.stats_path)), exist_ok=True)
        temporary = self.stats_path + '.tmp'
        with open(temporary, 'w', encoding='utf-8') as stream:
            json.dump({'version': self.VERSION, 'query_count': self.query_count,
                       'stats': self.stats}, stream, indent=2, allow_nan=False)
        os.replace(temporary, self.stats_path)
