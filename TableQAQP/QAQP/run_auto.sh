# python experiment_autotqa.py --benchmark tqa --scale 8k --samples 500 --seed 42 --random_sample 500 > ./tqa/8k/auto_dsv4_0517.log 2>&1
# python experiment_autotqa.py --benchmark tqa --scale 16k --samples 500 --seed 42 --random_sample 500 > ./tqa/16k/auto_dsv4_0517.log 2>&1
# python experiment_autotqa.py --benchmark tqa --scale 32k --samples 500 --seed 42 --random_sample 500 > ./tqa/32k/auto_dsv4_0517.log 2>&1
python experiment_autotqa.py --benchmark databench --databench_split semeval_train --samples 111000 > ./databench/train/auto_dsv4_0522.log 2>&1
python experiment_autotqa.py --benchmark databench --databench_split semeval_test --samples 111000 > ./databench/test/auto_dsv4_0522.log 2>&1
python experiment_autotqa.py --benchmark databench --databench_split semeval_dev --samples 111000 > ./databench/dev/auto_dsv4_0522.log 2>&1
# python experiment_autotqa.py --benchmark wikitq --samples 10000 > ./wikitqall/auto_dsv4_0517.log 2>&1