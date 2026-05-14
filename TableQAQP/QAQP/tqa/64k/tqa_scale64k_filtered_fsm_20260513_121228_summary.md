# QAQP Experiment — tqa
**Date**: 2026-05-13 12:31:44
**LLM**: deepseek-chat

## Overall Results
- Total tasks: 122
- Correct: 34
- Errors (no pred): 0
- Overall accuracy: 27.87%
- Valid accuracy (excl. errors): 27.87%

## Per Question-Type Breakdown
- average: 1/2 = 50.00%  |  avg_time=7.3s  avg_input_tok=11580  avg_output_tok=303  avg_rounds=1.0
- correlation: 9/36 = 25.00%  |  avg_time=13.2s  avg_input_tok=30710  avg_output_tok=798  avg_rounds=1.0
- count: 8/34 = 23.53%  |  avg_time=7.2s  avg_input_tok=11017  avg_output_tok=278  avg_rounds=1.0
- difference: 9/39 = 23.08%  |  avg_time=8.6s  avg_input_tok=14276  avg_output_tok=414  avg_rounds=1.0
- item_select: 4/7 = 57.14%  |  avg_time=8.5s  avg_input_tok=17682  avg_output_tok=355  avg_rounds=1.0
- sum: 3/4 = 75.00%  |  avg_time=7.0s  avg_input_tok=11542  avg_output_tok=270  avg_rounds=1.0

## Token & Timing Summary
- Total prompt tokens: 2,229,988
- Total completion tokens: 58,490
- Total tokens: 2,288,478
- Total LLM calls: 1078
- Total LLM time: 1142.7s
- Total elapsed: 1155.8s

### Per-Phase Breakdown
- sampler: prompt_tok=30,320  compl_tok=365  calls=122  llm_time=88.3s
- judge: prompt_tok=77,260  compl_tok=10,291  calls=117  llm_time=172.3s
- reasoner: prompt_tok=673,393  compl_tok=13,284  calls=244  llm_time=264.9s
- executor: prompt_tok=1,449,015  compl_tok=34,550  calls=595  llm_time=617.2s