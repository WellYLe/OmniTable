# python experiment_deepeye.py --benchmark tqa --scale 8k --random_sample --samples 500 --seed 42 > ./tqa/8k/eye_dsv4_05191420.log 2>&1
# python experiment_deepeye.py --benchmark tqa --scale 16k --random_sample --samples 500 --seed 42 > ./tqa/16k/eye_dsv4_05191420.log 2>&1
# python experiment_deepeye.py --benchmark tqa --scale 32k --random_sample --samples 500 --seed 42 > ./tqa/32k/eye_dsv4_05191420.log 2>&1
python experiment_deepeye.py --benchmark tqa --scale 64k --random_sample --samples 500 --seed 42 > ./tqa/64k/eye_dsv4_0522.log 2>&1
