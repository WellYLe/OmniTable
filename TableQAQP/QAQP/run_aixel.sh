# python experiment_aixelask.py --benchmark tqa --scale 8k --samples 500 --seed 42 --random_sample 500 > ./tqa/8k/aixel_dsv4_0517.log 2>&1
# python experiment_aixelask.py --benchmark tqa --scale 16k --samples 500 --seed 42 --random_sample 500 > ./tqa/16k/aixel_dsv4_0517.log 2>&1
# python experiment_aixelask.py --benchmark tqa --scale 32k --samples 500 --seed 42 --random_sample 500 > ./tqa/32k/aixel_dsv4_0517.log 2>&1
# python experiment_aixelask.py --benchmark databench --databench_split semeval_train --samples 11100 > ./databench/train/aixel_dsv4_0517.log 2>&1
# python experiment_aixelask.py --benchmark databench --databench_split semeval_test --samples 11100 > ./databench/test/aixel_dsv4_0517.log 2>&1
# python experiment_aixelask.py --benchmark databench --databench_split semeval_dev --samples 11100 > ./databench/dev/aixel_dsv4_0517.log 2>&1
python experiment_aixelask.py --benchmark wikitq --samples 10000 > ./wikitqall/aixel_dsv4_0517.log 2>&1