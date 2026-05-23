# python experiment_tablezoomer.py --benchmark tqabench --scale 8k --samples 500 --seed 42 --random_sample 500 > ./tqa/8k/zoomer_dsv4_0517.log 2>&1
python experiment_tablezoomer.py --benchmark tqabench --scale 16k --samples 500 --seed 42 --random_sample 500 > ./tqa/16k/zoomer_dsv4_0517.log 2>&1
python experiment_tablezoomer.py --benchmark tqabench --scale 32k --samples 500 --seed 42 --random_sample 500 > ./tqa/32k/zoomer_dsv4_0517.log 2>&1
python experiment_tablezoomer.py --benchmark wikitq --samples 10000 --offset 1706 > ./wikitqall/zoomer_dsv4_05172.log 2>&1