python experiment_multi.py --benchmark databench --databench_split semeval_test --samples 11101 > ./databench/test/qaqp_dsv4_05182.log 2>&1
python experiment_multi.py --benchmark databench --databench_split semeval_dev --samples 11101 > ./databench/dev/qaqp_dsv4_05182.log 2>&1
python experiment_multi.py --benchmark databench --databench_split semeval_train --samples 11101 > ./databench/train/qaqp_dsv4_05182.log 2>&1

