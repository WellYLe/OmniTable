# OmniTable

## Install

From the repository root:

```text
cd OmniTable
python -m pip install -r requirements.txt
```

## Configure the model

```text
# PowerShell
$env:OPENAI_API_KEY = "<your-api-key>"
$env:OMNITABLE_LLM_NAME = "<model-identifier>"
$env:OPENAI_BASE_URL = "<provider-api-base-url>"
```

## Run experiments

Run the following commands in the `OmniTable` directory with the benchmark data
in place. Use `python experiment_multi.py --help` to view dataset path options.

```text
# TQA-Bench
python experiment_multi.py --benchmark tqa --scale 32k --samples 50

# LongTableBench
python experiment_multi.py --benchmark ltb --split single --scale 32k --samples 50

# DataBench
python experiment_multi.py --benchmark databench --databench_split semeval_test --samples 50

# WikiTQ-4k
python experiment_multi.py --benchmark wikitq4k --samples 50

# Prepare TPC-H (once, with standard .tbl files)
python benchmarks/tpch_loader.py --tpch-root "<tpch-data-directory>" --db-path "<tpch-database-path>"

# Run all 35 TPC-H questions
python experiment_multi.py --benchmark tpch --tpch_root "<tpch-data-directory>" --tpch_db "<tpch-database-path>" --samples 35 --allow-approximate

# Calibration modes
python experiment_multi.py --benchmark tqa --scale 32k --samples 50 --calibration continual
python experiment_multi.py --benchmark tqa --scale 32k --samples 50 --calibration frozen
python experiment_multi.py --benchmark tqa --scale 32k --samples 50 --calibration reset

# Use the same random task order across runs
python experiment_multi.py --benchmark tqa --scale 32k --samples 50 --random_sample --seed 42

# Enable approximate aggregates
python experiment_multi.py --benchmark tqa --scale 32k --samples 50 --allow-approximate

# Check environment and dataset access
python experiment_multi.py --benchmark tqa --scale 32k --samples 1 --validate-only
```

## Parameters and outputs

| Option | Default |
|---|---:|
| `--calibration` | `continual` |
| `--token-budget` | `10000` |
| `--max-operator-steps` | `6` |
| `--confidence-threshold` | `0.80` |
| `--exploration-coefficient` | `0.10` |
| `--ewma-beta` | `0.30` |
| `--prior-strength` | `5.0` |

Outputs are written to `OmniTable/experiments/omnitable_multi`. Use `--output_dir`
to choose another directory. Results include predictions, accuracy, token usage,
latency, verification status, and execution traces.

## Local tests

From the repository root:

```text
python -m unittest discover -s tests -v
```
