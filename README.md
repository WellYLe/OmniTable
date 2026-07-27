# QAQP

QAQP is a compact experimental framework for question answering over large
tables. It combines sampling, reasoning, execution, and answer verification in
one pipeline, with an optional finite-state router that selects a suitable
processing path for each question.

The primary experiment suite is self-contained under `TableQAQP/QAQP`: the
core implementation, benchmark adapters, prompts, local benchmark data, and
the Python AQP++ backend are bundled together. Runtime paths are derived from
the repository location, while credentials are supplied only through the
environment.

## Supported benchmarks

- **TQA-Bench**
- **LongTableBench**
- **DataBench**
- **WikiTableQuestions**
- **WikiTQ-4k**
- **TPC-H** (when an external TPC-H dataset is supplied)

## Setup

Python 3.9 or newer is recommended. Starting from the repository root:

```text
cd TableQAQP/QAQP
python -m venv .venv
python -m pip install -r requirements.txt
```

Set credentials through the environment. Never add an API key to the
repository.

```text
# PowerShell
$env:OPENAI_API_KEY = "<your-api-key>"
$env:QAQP_LLM_NAME = "deepseek-chat"
$env:OPENAI_BASE_URL = "https://api.deepseek.com/v1"
```

`QAQP_LLM_NAME` and `OPENAI_BASE_URL` are optional; the values above are the
defaults. If a separately managed key file is required, set `QAQP_KEY_FILE` to
its path outside this repository.

## Running experiments

The following commands assume the working directory is
`TableQAQP/QAQP`. All experiments use the same entry point.

```text
# TQA-Bench
python experiment_multi.py --benchmark tqa --scale 32k --samples 50

# LongTableBench
python experiment_multi.py --benchmark ltb --split single --scale 32k --samples 50

# DataBench
python experiment_multi.py --benchmark databench --samples 50
python experiment_multi.py --benchmark databench --databench_split semeval_dev --samples 100

# WikiTableQuestions
python experiment_multi.py --benchmark wikitq --samples 50

# Disable the FSM router
python experiment_multi.py --benchmark tqa --scale 32k --samples 50 --no-fsm
```

To check the environment, data access, SQLite input, and QAQP initialization
without sending an LLM request, add `--validate-only`:

```text
python experiment_multi.py --benchmark tqa --scale 32k --samples 1 --validate-only
```

Experiment outputs are written to `TableQAQP/QAQP/experiments/qaqp_multi`
relative to the repository root. The runtime directory is ignored by Git.

## Repository layout

```text
.
|-- README.md
`-- TableQAQP/
    `-- QAQP/
        |-- agent/               QAQP agents, FSM router, and AQP operators
        |-- benchmarks/          Benchmark loaders and answer matching
        |-- data/                Repository-local benchmark data
        |-- prompt/              Benchmark-aware prompts
        |-- third_party/aqppp/   Bundled Python AQP++ implementation
        |-- experiment_multi.py  Unified experiment entry point
        |-- qaqp.py              Main QAQP pipeline
        |-- global_values.py     Environment-driven configuration
        `-- paths.py             Repository-relative data paths
```

## Reproducibility and privacy

- All bundled paths are relative to the checked-out repository.
- API credentials are read from the environment and are never committed.
- Generated logs, caches, databases, and experiment outputs are ignored.
- `--seed` controls random task selection when `--random_sample` is used.
