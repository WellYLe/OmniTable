# OrchTable

OrchTable is an agentic framework for question answering over tabular data.
It combines query-aware sampling, reasoning, operator execution, and answer
verification, with feedback-based routing and calibration across queries.

This repository contains the implementation for **OrchTable: Self-Tuning Operator
Orchestration for Question Answering over Heterogeneous Tables**. The implementation
uses the `OrchTable/` package directory and retains `OmniTable` / `omnitable`
in Python APIs, module names, and environment variables; these names refer to the same OrchTable system described in the paper.

## Benchmarks

- TQA-Bench
- LongTableBench
- DataBench
- WikiTableQuestions / WikiTQ-4k
- TPC-H

## Repository structure

```text
OrchTable/
  agent/                 Sampling, reasoning, execution, and FSM routing
  benchmarks/            Benchmark adapters and 35 TPC-H task definitions
  prompt/                Agent prompts
  third_party/aqppp/     AQP backend
  omnitable.py           Main pipeline
  experiment_multi.py    Experiment entry point
  global_values.py       Model configuration
```

## Model configuration

Set the model and API credentials through the environment:

```text
# PowerShell
$env:OPENAI_API_KEY = "<your-api-key>"
$env:OMNITABLE_LLM_NAME = "<model-name>"
$env:OPENAI_BASE_URL = "<api-base-url>"
```

## Running experiments

Run the following commands from the `OrchTable` directory with the corresponding
benchmark data in place:

```text
# TQA-Bench
python experiment_multi.py --benchmark tqa --scale 32k

# LongTableBench
python experiment_multi.py --benchmark ltb --split single --scale 32k

# DataBench
python experiment_multi.py --benchmark databench

# WikiTQ-4k
python experiment_multi.py --benchmark wikitq4k

# TPC-H
python experiment_multi.py --benchmark tpch --tpch_db "<tpch-database-path>" --allow-approximate
```

Each benchmark uses the same experiment entry point. Dataset locations and other
run options can be supplied through the command line.
