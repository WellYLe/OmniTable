python experiment_deepeye.py --benchmark ltb --scale 8k --split single --samples 12345 > ./ltb/8k/single/eye_dsv4_0522.log 2>&1
python experiment_deepeye.py --benchmark ltb --scale 32k --split single --samples 12345 > ./ltb/32k/single/eye_dsv4_0522.log 2>&1
python experiment_deepeye.py --benchmark ltb --scale inf --split single --samples 12345 > ./ltb/inf/single/eye_dsv4_0522.log 2>&1
python experiment_deepeye.py --benchmark ltb --scale 8k --split multi --samples 12345 > ./ltb/8k/multi/eye_dsv4_0522.log 2>&1
python experiment_deepeye.py --benchmark ltb --scale 32k --split multi --samples 12344 > ./ltb/32k/multi/eye_dsv4_0522.log 2>&1
python experiment_deepeye.py --benchmark ltb --scale inf --split multi --samples 12344 > ./ltb/inf/multi/eye_dsv4_0522.log 2>&1