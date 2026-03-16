import sys
import os
import time
import copy
import json

current_dir = os.path.dirname(os.path.abspath(__file__))
autoprep_path = os.path.join(current_dir, '../AutoPrep')
sys.path.append(autoprep_path)

from src.tools.logger import Logger
from src.data import TQAData
from global_values import *

from .agent.sampler import QAQPSampler
from .agent.executor import QAQPExecutor
from .agent.reasoner import QAQPReasoner
from .agent.judge import QAQPJudge

class QAQP:
    def __init__(self, llm_name=LLM_NAME, logger_root='tmp/qaqp_log', logger_file='qaqp.log', max_reasoning_rounds=4):
        self.llm_name = llm_name
        self.logger_root = logger_root
        self.logger_file = logger_file
        self.max_reasoning_rounds = max_reasoning_rounds
        self.reasoner = QAQPReasoner(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file)
        self.sampler = QAQPSampler(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file)
        self.judge = QAQPJudge(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file)
        self.executor = QAQPExecutor(llm_name=llm_name, logger_root=logger_root, logger_file=logger_file)
        self.logger = Logger(name='QAQP', root=logger_root, log_file=logger_file)
        self.last_result = None

    def process(self, data: TQAData):
        self.logger.log_message(msg=f"Processing question: {data.question}")
        start_time = time.time()
        original_data = copy.deepcopy(data)
        history = []
        final_answer = None
        final_execution_result = None
        for rid in range(self.max_reasoning_rounds):
            self.logger.log_message(msg=f"--- Reasoning Round {rid + 1}/{self.max_reasoning_rounds} ---")
            reasoning_plan = self.reasoner.process(copy.deepcopy(original_data), history)
            self.logger.log_message(msg=f"Reasoning Plan: {json.dumps(reasoning_plan, ensure_ascii=False)}")
            sampling_package = self.sampler.process(copy.deepcopy(original_data), reasoning_plan=reasoning_plan)
            sampled_data = sampling_package['sampled_data']
            judge_result = self.judge.process(
                original_data=original_data,
                sampled_data=sampled_data,
                reasoning_plan=reasoning_plan,
                sampling_meta=sampling_package.get('sample_profile', {})
            )
            self.logger.log_message(msg=f"Judge Result: {json.dumps(judge_result, ensure_ascii=False)}")
            if judge_result.get('need_adjustment'):
                reasoning_plan = self.reasoner.refine_plan_on_feedback(reasoning_plan, judge_result=judge_result, execution_result=None)
                history.append({
                    'plan': reasoning_plan,
                    'judge_result': judge_result,
                    'execution_result': None
                })
                continue
            execution_result = self.executor.process(
                sampled_data,
                reasoning_plan=reasoning_plan,
                sampling_package=sampling_package,
                original_data=original_data
            )
            final_execution_result = execution_result
            final_answer = execution_result.get('answer') if isinstance(execution_result, dict) else str(execution_result)
            finish = self.reasoner.should_finalize(execution_result, reasoning_plan)
            history.append({
                'plan': reasoning_plan,
                'judge_result': judge_result,
                'execution_result': execution_result
            })
            if finish and not reasoning_plan.get('should_wait', False):
                break
            reasoning_plan = self.reasoner.refine_plan_on_feedback(reasoning_plan, judge_result=judge_result, execution_result=execution_result)
        if final_answer is None:
            fallback_data = copy.deepcopy(original_data)
            fallback_package = self.sampler.process(fallback_data, reasoning_plan={
                'sampling_method': 'uniform',
                'sampling_budget_ratio': 0.3,
                'tool_choice': 'text2code',
                'aqpp_request': {}
            })
            fallback_result = self.executor.process(
                fallback_package['sampled_data'],
                reasoning_plan={'tool_choice': 'text2code'},
                sampling_package=fallback_package,
                original_data=original_data
            )
            final_execution_result = fallback_result
            final_answer = fallback_result.get('answer') if isinstance(fallback_result, dict) else str(fallback_result)
        self.last_result = {
            'history': history,
            'execution_result': final_execution_result,
            'answer': final_answer
        }
        answer = final_answer
        self.logger.log_message(msg=f"Final Answer: {answer}")
        self.logger.log_message(msg=f"Time taken: {time.time() - start_time:.2f}s")
        return answer
