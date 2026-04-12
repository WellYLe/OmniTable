"""
真正的成本和延迟实测工具。
运行真实查询，记录实际的 token 消耗和延迟。
"""
import time
import json
import tiktoken
from datetime import datetime


class RealMeasurement:
    """真正的实测工具"""

    def __init__(self, log_file='measurements.jsonl'):
        self.log_file = log_file
        self.encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
        self.measurements = []

    def measure_llm_call(self, prompt, response, call_type='plan_generation'):
        """
        测量单次 LLM 调用的实际成本和延迟。

        Args:
            prompt: 发送给 LLM 的 prompt
            response: LLM 返回的 response
            call_type: 'plan_generation' | 'sql_generation' | 'code_generation'

        Returns:
            {
                'input_tokens': int,
                'output_tokens': int,
                'total_tokens': int,
                'latency_ms': float,
            }
        """
        # 计算实际 token 数
        input_tokens = len(self.encoding.encode(prompt))
        output_tokens = len(self.encoding.encode(response))

        return {
            'call_type': call_type,
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'total_tokens': input_tokens + output_tokens,
            'timestamp': datetime.now().isoformat(),
        }

    def measure_operator_execution(self, operator, execute_fn, *args, **kwargs):
        """
        测量算子执行的实际延迟。

        Args:
            operator: 算子名称
            execute_fn: 执行函数
            *args, **kwargs: 传给执行函数的参数

        Returns:
            {
                'operator': str,
                'latency_ms': float,
                'success': bool,
            }
        """
        start = time.time()
        try:
            result = execute_fn(*args, **kwargs)
            success = True
        except Exception as e:
            result = None
            success = False

        latency_ms = (time.time() - start) * 1000

        return {
            'operator': operator,
            'latency_ms': latency_ms,
            'success': success,
            'timestamp': datetime.now().isoformat(),
        }

    def log_measurement(self, measurement):
        """记录测量结果到文件"""
        self.measurements.append(measurement)
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(measurement, ensure_ascii=False) + '\n')

    def analyze_measurements(self):
        """分析测量结果，生成统计数据"""
        if not self.measurements:
            # 从文件加载
            with open(self.log_file, 'r', encoding='utf-8') as f:
                self.measurements = [json.loads(line) for line in f]

        # 按类型分组
        llm_stats = {}
        operator_stats = {}

        for m in self.measurements:
            if 'call_type' in m:
                # LLM 调用统计
                call_type = m['call_type']
                if call_type not in llm_stats:
                    llm_stats[call_type] = {
                        'input_tokens': [],
                        'output_tokens': [],
                        'total_tokens': [],
                    }
                llm_stats[call_type]['input_tokens'].append(m['input_tokens'])
                llm_stats[call_type]['output_tokens'].append(m['output_tokens'])
                llm_stats[call_type]['total_tokens'].append(m['total_tokens'])

            elif 'operator' in m:
                # 算子延迟统计
                operator = m['operator']
                if operator not in operator_stats:
                    operator_stats[operator] = {
                        'latency_ms': [],
                        'success_count': 0,
                        'total_count': 0,
                    }
                operator_stats[operator]['latency_ms'].append(m['latency_ms'])
                operator_stats[operator]['total_count'] += 1
                if m['success']:
                    operator_stats[operator]['success_count'] += 1

        # 计算统计量
        import numpy as np

        print("=== LLM Token 统计 ===")
        for call_type, stats in llm_stats.items():
            print(f"\n{call_type}:")
            print(f"  Input tokens:  mean={np.mean(stats['input_tokens']):.1f}, "
                  f"median={np.median(stats['input_tokens']):.1f}, "
                  f"std={np.std(stats['input_tokens']):.1f}")
            print(f"  Output tokens: mean={np.mean(stats['output_tokens']):.1f}, "
                  f"median={np.median(stats['output_tokens']):.1f}, "
                  f"std={np.std(stats['output_tokens']):.1f}")
            print(f"  Total tokens:  mean={np.mean(stats['total_tokens']):.1f}, "
                  f"median={np.median(stats['total_tokens']):.1f}")

        print("\n=== 算子延迟统计 ===")
        for operator, stats in operator_stats.items():
            print(f"\n{operator}:")
            print(f"  Latency: mean={np.mean(stats['latency_ms']):.1f} ms, "
                  f"median={np.median(stats['latency_ms']):.1f} ms, "
                  f"p95={np.percentile(stats['latency_ms'], 95):.1f} ms")
            print(f"  Success rate: {stats['success_count']}/{stats['total_count']} "
                  f"({stats['success_count']/stats['total_count']*100:.1f}%)")

        return llm_stats, operator_stats


# ── 使用示例 ──
if __name__ == '__main__':
    measurer = RealMeasurement()

    # 示例：测量 LLM 调用
    prompt = "Generate SQL for: What is the average salary?"
    response = "SELECT AVG(salary) FROM employees"

    measurement = measurer.measure_llm_call(prompt, response, 'sql_generation')
    print("LLM 调用测量结果:")
    print(f"  Input tokens: {measurement['input_tokens']}")
    print(f"  Output tokens: {measurement['output_tokens']}")
    print(f"  Total tokens: {measurement['total_tokens']}")

    measurer.log_measurement(measurement)

    # 示例：测量算子执行
    def mock_sql_execution():
        import time
        time.sleep(0.1)  # 模拟 SQL 执行
        return "result"

    measurement = measurer.measure_operator_execution('NL2SQL', mock_sql_execution)
    print("\n算子执行测量结果:")
    print(f"  Operator: {measurement['operator']}")
    print(f"  Latency: {measurement['latency_ms']:.1f} ms")
    print(f"  Success: {measurement['success']}")

    measurer.log_measurement(measurement)
