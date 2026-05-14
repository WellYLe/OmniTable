"""
TableZoomer experiment runner — supports DataBench, WikiTQ, TQA-Bench, LongTableBench.

Usage:
    # DataBench (original)
    python experiment_tablezoomer.py --benchmark databench --samples 50
    python experiment_tablezoomer.py --benchmark databench --databench_split semeval_dev --samples 100

    # WikiTableQuestions
    python experiment_tablezoomer.py --benchmark wikitq --samples 50

    # TQA-Bench
    python experiment_tablezoomer.py --benchmark tqabench --scale 32k --samples 50

    # LongTableBench
    python experiment_tablezoomer.py --benchmark ltb --ltb_root "C:/Users/11326/Desktop/Data agent/LongTableBench" --split single --scale 32k --samples 50

    # Voting
    python experiment_tablezoomer.py --benchmark databench --vote --vote_k 3 --samples 50
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import re
import sys
import json
import time
import sqlite3
import tempfile
import argparse
import traceback
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
try:
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)                    # TableQAQP
AGENT_ROOT = os.path.dirname(PROJECT_ROOT)                     # Data agent
TABLEZOOMER_ROOT = os.path.join(AGENT_ROOT, 'TableZoomer')
METAGPT_PATH = os.path.join(TABLEZOOMER_ROOT, 'MetaGPT')

for _p in [TABLEZOOMER_ROOT, METAGPT_PATH, CURRENT_DIR, PROJECT_ROOT]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Reuse QAQP evaluation helpers
from experiment_multi import check_correct, normalize_answer, check_correct_wikitq
from benchmarks.answer_matcher import check_ltb_correct

# TableZoomer
from table_agent import TableZoomer
from postprocess import response_format


# ---------------------------------------------------------------------------
# Per-dataset prompt examples
# ---------------------------------------------------------------------------

# Marker in code_generate_prompt that separates guidelines from examples
_EXAMPLES_MARKER = '#### Examples'

# Dataset-specific few-shot examples to inject into code_generate_prompt
_DATASET_EXAMPLES = {
    'databench': '''#### Examples
**User Query**: Which label has the highest number of products?
**Response**: {
    "code_thought": "Parse the labels_en column, explode into individual labels, count occurrences, find the max.",
    "code": "import pandas as pd\\n\\ndef parse_labels(s):\\n    if s == '[]':\\n        return []\\n    return [label.strip() for label in s.strip('[]').split(',')]\\n\\ndf = pd.read_csv('all.csv')\\nlabels = df['labels_en'].apply(parse_labels).explode()\\nlabel_counts = labels.value_counts()\\nmost_common_label = label_counts.idxmax()\\nprint('label with highest products:', most_common_label)"
}

**User Query**: Is the average rating above 4.0?
**Response**: {
    "code_thought": "Compute mean of rating column, compare to 4.0, output True or False.",
    "code": "import pandas as pd\\ndf = pd.read_csv('all.csv')\\nresult = df['rating'].mean() > 4.0\\nprint('above 4.0:', result)"
}''',

    'wikitq': '''#### Examples
**User Query**: What is the total number of medals won by the United States?
**Response**: {
    "code_thought": "Filter rows where country contains 'United States', sum the medals column.",
    "code": "import pandas as pd\\ndf = pd.read_csv('file_path')\\nus = df[df['Country'].str.contains('United States', case=False, na=False, regex=False)]\\ntotal = us['Total'].sum()\\nprint('Total medals:', total)"
}

**User Query**: Which player scored the most points in the final round?
**Response**: {
    "code_thought": "Sort by points descending, take the first row, extract player name.",
    "code": "import pandas as pd\\ndf = pd.read_csv('file_path')\\nsorted_df = df.sort_values(by='Points', ascending=False, kind='mergesort')\\nprint('Top scorer:', sorted_df.iloc[0]['Player'])"
}''',

    'tqabench': '''#### Examples
**User Query**: Which of the following best describes the average salary? A) Below 50000 B) Between 50000 and 70000 C) Between 70000 and 90000 D) Above 90000
**Response**: {
    "code_thought": "Compute mean salary, then determine which range it falls into and output the matching letter.",
    "code": "import pandas as pd\\ndf = pd.read_csv('file_path')\\navg = df['salary'].mean()\\nif avg < 50000:\\n    ans = 'A'\\nelif avg < 70000:\\n    ans = 'B'\\nelif avg < 90000:\\n    ans = 'C'\\nelse:\\n    ans = 'D'\\nprint('Answer:', ans)"
}

**User Query**: How many distinct departments are there? A) 3 B) 5 C) 7 D) 10
**Response**: {
    "code_thought": "Count distinct values in department column, match to the closest choice.",
    "code": "import pandas as pd\\ndf = pd.read_csv('file_path')\\ncount = df['department'].nunique()\\nprint('Distinct departments:', count)"
}''',

    'ltb': '''#### Examples
**User Query**: What is the name of the student with the highest GPA?
**Response**: {
    "code_thought": "Sort by GPA descending, return the student name from the first row.",
    "code": "import pandas as pd\\ndf = pd.read_csv('file_path')\\nsorted_df = df.sort_values(by='GPA', ascending=False, kind='mergesort')\\nprint('Top student:', sorted_df.iloc[0]['name'])"
}

**User Query**: List all project IDs that have a budget over 100000.
**Response**: {
    "code_thought": "Filter rows where budget > 100000, extract project_id column as a list.",
    "code": "import pandas as pd\\ndf = pd.read_csv('file_path')\\nresult = df[df['budget'] > 100000]['project_id'].tolist()\\nprint('Project IDs:', result)"
}''',
}

# Dataset-specific final_answer_prompt suffix rules
_FINAL_ANSWER_FACT_CHECK_RULE = '3. query is a fact-checking problem, please only contain "1" which means the query is right else "0".'
_FINAL_ANSWER_CHOICE_RULE = '3. If the query is a multiple-choice problem, output only the letter (A, B, C, or D) of the correct option.'
_FINAL_ANSWER_FREE_RULE = '3. For list answers, output a Python list like [\'item1\', \'item2\']. For numeric answers, output the number only.'


def _patch_prompts(pipe, benchmark):
    """Replace dataset-specific examples in code_generate_prompt and adjust final_answer rule."""
    examples_block = _DATASET_EXAMPLES.get(benchmark, _DATASET_EXAMPLES['databench'])

    # Replace everything from #### Examples onward in code_generate_prompt
    cg = pipe.code_generate_prompt
    marker_idx = cg.find(_EXAMPLES_MARKER)
    if marker_idx != -1:
        # Keep everything before the marker, then inject dataset examples + closing line
        before = cg[:marker_idx]
        # Preserve the "Let's begin!" section that follows examples if present
        lets_begin = "\n\n### Let's begin!"
        begin_idx = cg.find(lets_begin)
        after = cg[begin_idx:] if begin_idx != -1 else ''
        pipe.code_generate_prompt = before + examples_block + '\n' + after

    # Patch final_answer_prompt: replace rule 3
    fa = pipe.answer_summary_prompt
    if _FINAL_ANSWER_FACT_CHECK_RULE in fa:
        if benchmark == 'tqabench':
            new_rule = _FINAL_ANSWER_CHOICE_RULE
        elif benchmark in ('wikitq', 'ltb'):
            new_rule = _FINAL_ANSWER_FREE_RULE
        else:
            new_rule = _FINAL_ANSWER_FACT_CHECK_RULE  # keep for databench
        pipe.answer_summary_prompt = fa.replace(_FINAL_ANSWER_FACT_CHECK_RULE, new_rule)


# ---------------------------------------------------------------------------
# SQLite → CSV helper (for tqabench / ltb)
# ---------------------------------------------------------------------------

def _sqlite_primary_table_to_csv(db_path, table_name, csv_dir):
    """Export a SQLite table to CSV, return the CSV path."""
    os.makedirs(csv_dir, exist_ok=True)
    safe = re.sub(r'[^\w\-]', '_', table_name)
    csv_path = os.path.join(csv_dir, f'{safe}.csv')
    if os.path.exists(csv_path):
        return csv_path
    import pandas as pd
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
    conn.close()
    df.to_csv(csv_path, index=False)
    return csv_path


def _get_sqlite_tables(db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    tables = [r[0] for r in cur.fetchall()]
    conn.close()
    return tables


# ---------------------------------------------------------------------------
# Dataset loaders (wikitq / tqabench / ltb) — return tasks with csv_path
# ---------------------------------------------------------------------------

def load_wikitq_tasks_csv(wikitq_root, split='unseen', limit=None, tmp_dir=None):
    """Load WikiTQ tasks; CSV files are used directly (no SQLite needed)."""
    split_files = {'unseen': 'pristine-unseen-tables.tsv', 'seen': 'pristine-seen-tables.tsv'}
    assert split in split_files
    import csv as _csv
    tsv_path = os.path.join(wikitq_root, 'data', split_files[split])
    tasks = []
    with open(tsv_path, encoding='utf-8') as f:
        reader = _csv.DictReader(f, delimiter='\t')
        for row in reader:
            csv_path = os.path.join(wikitq_root, row['context'])
            if not os.path.exists(csv_path):
                continue
            tasks.append({
                'task_id':     f'WikiTQ-{row["id"]}',
                'question':    row['utterance'],
                'answer':      row['targetValue'],
                'answer_type': 'free_form',
                'csv_path':    csv_path,
                'dataset_id':  f'wikitq_{row["id"]}',
                'benchmark':   'wikitq',
            })
            if limit and len(tasks) >= limit:
                break
    return tasks


def load_wikitq4k_tasks_csv(wikitq4k_root, split='test', limit=None, tmp_dir=None):
    """Load WikiTQ-4k tasks; write inline table_text to temporary CSV files."""
    import json as _json
    import csv as _csv
    split_files = {
        'train': 'train.jsonl', 'valid': 'valid.jsonl', 'test': 'test.jsonl',
        'test&valid': 'test&valid.jsonl',
        'all': ['train.jsonl', 'valid.jsonl', 'test.jsonl'],
    }
    assert split in split_files
    if tmp_dir is None:
        tmp_dir = tempfile.gettempdir()
    os.makedirs(tmp_dir, exist_ok=True)
    fnames = split_files[split] if isinstance(split_files[split], list) else [split_files[split]]
    tasks = []
    for fname in fnames:
        path = os.path.join(wikitq4k_root, fname)
        split_tag = fname.replace('.jsonl', '')
        with open(path, encoding='utf-8') as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                record = _json.loads(line)
                table_text = record['table_text']
                if len(table_text) < 2:
                    continue
                # Write table_text to a temp CSV
                fd, csv_path = tempfile.mkstemp(suffix='.csv', dir=tmp_dir)
                os.close(fd)
                with open(csv_path, 'w', newline='', encoding='utf-8') as cf:
                    w = _csv.writer(cf)
                    for row in table_text:
                        w.writerow(row)
                tasks.append({
                    'task_id':     f'WikiTQ4k-{split_tag}-{idx}',
                    'question':    record['statement'],
                    'answer':      record.get('answer', ''),
                    'answer_type': 'free_form',
                    'csv_path':    csv_path,
                    'dataset_id':  f'wikitq4k_{split_tag}_{idx}',
                    'benchmark':   'wikitq4k',
                })
                if limit and len(tasks) >= limit:
                    return tasks
    return tasks


def load_tqabench_tasks_csv(scale='32k', limit=50, tmp_dir=None):
    """Load TQA-Bench tasks; export primary SQLite table to CSV."""
    import pandas as pd
    TQABENCH_ROOT = os.path.join(AGENT_ROOT, 'TQA-Bench')
    task_db_path = os.path.join(TQABENCH_ROOT, 'symDataset', 'tasks', 'TableQA', 'dataset.sqlite')
    scaled_db_root = os.path.join(TQABENCH_ROOT, 'symDataset', 'scaledDB')

    if tmp_dir is None:
        tmp_dir = os.path.join(tempfile.gettempdir(), 'tablezoomer_tqabench')

    conn = sqlite3.connect(task_db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    db_names = [r[0] for r in cur.fetchall()]

    tasks = []
    for db_name in db_names:
        cur.execute(f'SELECT * FROM "{db_name}" WHERE scale=?', [scale])
        for row in cur.fetchall():
            row_scale, dbIdx, sampleIdx, questionIdx, qtype, question, rightIdx = row[0:7]
            choices = list(row[7:11])
            db_path = os.path.join(scaled_db_root, row_scale, db_name, f'{dbIdx}.sqlite')
            if not os.path.exists(db_path):
                continue
            try:
                right_letter = chr(65 + int(str(rightIdx)[0]))
            except (ValueError, IndexError):
                right_letter = 'A'

            # Export first table to CSV
            tables = _get_sqlite_tables(db_path)
            if not tables:
                continue
            csv_dir = os.path.join(tmp_dir, db_name, str(dbIdx))
            csv_path = _sqlite_primary_table_to_csv(db_path, tables[0], csv_dir)

            # Build choices string for prompt context
            choice_str = ' '.join(f'{chr(65+i)}) {c}' for i, c in enumerate(choices))
            full_question = f'{question} {choice_str}'

            tasks.append({
                'task_id':     f'{db_name}_{row_scale}_{dbIdx}_{sampleIdx}_{questionIdx}',
                'question':    full_question,
                'answer':      right_letter,
                'answer_type': 'choice',
                'choices':     choices,
                'csv_path':    csv_path,
                'dataset_id':  f'{db_name}_{dbIdx}',
                'benchmark':   'tqabench',
                'qtype':       qtype,
            })
            if limit and len(tasks) >= limit:
                conn.close()
                return tasks
    conn.close()
    return tasks


def _merge_tables_with_llm(csv_dir, table_names, question, evidence, tmp_dir):
    """Use LLM to generate JOIN code for multiple tables, execute it, return merged CSV path."""
    import pandas as pd
    import anthropic

    headers = {}
    for t in table_names:
        p = os.path.join(csv_dir, f'{t}.csv')
        if os.path.exists(p):
            try:
                headers[t] = pd.read_csv(p, nrows=2).to_csv(index=False)
            except Exception:
                pass
    if not headers:
        return None

    schema_str = '\n'.join(f'### {t}.csv\n{h}' for t, h in headers.items())
    paths_str  = '\n'.join(f"{t}: {os.path.join(csv_dir, t+'.csv')}" for t in headers)

    prompt = f"""You are given multiple CSV tables. Write Python pandas code to merge/join them into a single DataFrame `result` that contains all columns needed to answer the question.

Table schemas (first 2 rows):
{schema_str}

File paths:
{paths_str}

Question: {question}
Evidence: {evidence}

Rules:
- Use pd.merge() with appropriate keys inferred from column names
- If no clear join key exists, use pd.concat(axis=1) or keep the most relevant table
- Store final DataFrame in variable `result`
- Do NOT print anything
- Only output the Python code block, no explanation"""

    keys = open(os.path.join(os.path.dirname(__file__), 'keys.txt')).read().split()
    from openai import OpenAI
    client = OpenAI(api_key=keys[0], base_url='https://api.deepseek.com')
    msg = client.chat.completions.create(
        model='deepseek-chat',
        max_tokens=512,
        messages=[{'role': 'user', 'content': prompt}]
    )
    code = msg.choices[0].message.content
    # Extract code block
    m = re.search(r'```python\n(.*?)```', code, re.DOTALL)
    if m:
        code = m.group(1)

    local_vars = {}
    try:
        exec(code, {'pd': pd, 'os': os}, local_vars)  # noqa: S102
        result_df = local_vars.get('result')
        if result_df is None or not isinstance(result_df, pd.DataFrame) or result_df.empty:
            return None
    except Exception:
        return None

    fd, out_path = tempfile.mkstemp(suffix='_merged.csv', dir=tmp_dir)
    os.close(fd)
    result_df.to_csv(out_path, index=False)
    return out_path


def load_ltb_tasks_csv(ltb_root, split='single', scale='32k', limit=50, tmp_dir=None, merge_multi=False):
    """Load LongTableBench tasks; export primary CSV table (already CSV, just pick the highlighted one)."""
    questions_file = os.path.join(ltb_root, 'datasets', 'questions', scale,
                                  f'longtablebench_{split}.json')
    with open(questions_file, encoding='utf-8') as f:
        questions = json.load(f)

    tables_root = os.path.join(ltb_root, 'datasets', 'tables')
    tasks = []
    for q in questions:
        db_rel  = q['db_path']
        db_id   = q['db_id']
        csv_dir = os.path.join(tables_root, db_rel, db_id)
        if not os.path.isdir(csv_dir):
            continue

        highlighted = q.get('highlighted_table', [])
        csv_name = None

        # Multi-table: try LLM-based merge first
        if merge_multi and len(highlighted) > 1:
            _evidence = q.get('evidence', '')
            # Use first QA question as representative question for merge
            _q_text = ''
            if 'question' in q:
                _q_text = q['question']
            elif isinstance(q.get('QA'), list) and q['QA']:
                _q_text = q['QA'][0].get('question', '')
            merged = _merge_tables_with_llm(csv_dir, highlighted, _q_text, _evidence, tmp_dir or tempfile.gettempdir())
            if merged:
                csv_name = merged

        # Fallback: pick first highlighted CSV, or first alphabetically
        if csv_name is None:
            if highlighted:
                for h in highlighted:
                    candidate = os.path.join(csv_dir, f'{h}.csv')
                    if os.path.exists(candidate):
                        csv_name = candidate
                        break
            if csv_name is None:
                csvs = sorted(f for f in os.listdir(csv_dir) if f.endswith('.csv'))
                if csvs:
                    csv_name = os.path.join(csv_dir, csvs[0])
        if csv_name is None:
            continue

        qtype = q.get('question_type', 'unknown')
        answer_type = 'list' if qtype.upper() == 'BCF' else 'free_form'

        # Parse table format from db_path suffix (e.g. "..._INI" → "INI", else "CSV")
        db_path_str = q.get('db_path', '')
        _fmt_match = re.search(r'_(Markdown|HTML|JSON|LaTeX|SQL|XML|CSV|INI)$', db_path_str, re.IGNORECASE)
        table_format = _fmt_match.group(1).upper() if _fmt_match else 'CSV'

        def _append_task(question, answer, round_idx=None):
            task_id = f'LTB-{q["question_id"]}'
            if round_idx is not None:
                task_id = f'{task_id}-R{round_idx}'
            tasks.append({
                'task_id':      task_id,
                'question_id':  q.get('question_id'),
                'question':     question,
                'answer':       answer,
                'answer_type':  answer_type,
                'csv_path':     csv_name,
                'dataset_id':   q['db_id'],
                'benchmark':    'ltb',
                'qtype':        qtype,
                'table_format': table_format,
                'round':        round_idx,
            })

        if 'question' in q and 'answer' in q:
            _append_task(q['question'], q['answer'])
            if limit and len(tasks) >= limit:
                break
            continue

        qa_rounds = q.get('QA')
        if isinstance(qa_rounds, list):
            for idx, qa in enumerate(qa_rounds, start=1):
                if not isinstance(qa, dict):
                    continue
                if 'question' not in qa or 'answer' not in qa:
                    continue
                _append_task(qa['question'], qa['answer'], qa.get('round', idx))
                if limit and len(tasks) >= limit:
                    break
            if limit and len(tasks) >= limit:
                break
    return tasks


# ---------------------------------------------------------------------------
# DataBench loader — returns tasks with CSV paths (not SQLite)
# ---------------------------------------------------------------------------

_SPLITS = {
    'train':         ('qa',       'train'),
    'semeval_train': ('semeval',  'train'),
    'semeval_dev':   ('semeval',  'dev'),
    'semeval_test':  ('semeval',  'test'),
}

_HF_REPO = 'cardiffnlp/databench'


def _infer_answer_type(answer_raw) -> str:
    if answer_raw is None:
        return 'free_form'
    s = str(answer_raw).strip()
    if s.startswith('['):
        return 'list'
    if s.lower() in ('true', 'false'):
        return 'bool'
    try:
        float(s.replace(',', ''))
        return 'number'
    except ValueError:
        pass
    return 'free_form'


def load_databench_tasks_csv(split='semeval_dev', limit=None, cache_dir=None,
                             csv_root=None):
    """
    Load DataBench tasks with CSV table paths for TableZoomer.
    Downloads parquet from HuggingFace and saves as CSV.
    """
    import pandas as pd
    from datasets import load_dataset

    assert split in _SPLITS, f'split must be one of {list(_SPLITS.keys())}'
    hf_name, hf_split = _SPLITS[split]
    qa_ds = load_dataset(_HF_REPO, name=hf_name, split=hf_split,
                         cache_dir=cache_dir)

    if csv_root is None:
        csv_root = os.path.join(tempfile.gettempdir(), 'tablezoomer_databench')
    os.makedirs(csv_root, exist_ok=True)

    csv_cache: dict = {}
    tasks = []

    for i, row in enumerate(qa_ds):
        ds_id = row['dataset']
        question = row.get('question', '')
        answer_raw = row.get('answer', None)
        answer_type = _infer_answer_type(answer_raw)

        # Build CSV if not cached
        if ds_id not in csv_cache:
            csv_dir = os.path.join(csv_root, ds_id)
            csv_path = os.path.join(csv_dir, 'all.csv')
            if not os.path.exists(csv_path):
                parquet_url = f'hf://datasets/{_HF_REPO}/data/{ds_id}/all.parquet'
                try:
                    df = pd.read_parquet(parquet_url)
                    os.makedirs(csv_dir, exist_ok=True)
                    df.to_csv(csv_path, index=False)
                except Exception as e:
                    print(f'[DataBench] Warning: could not load {parquet_url}: {e}')
                    continue
            csv_cache[ds_id] = csv_path

        tasks.append({
            'task_id':      f'DB-{split}-{i}',
            'question':     question,
            'answer':       str(answer_raw) if answer_raw is not None else '',
            'answer_type':  answer_type,
            'dataset_id':   ds_id,
            'csv_path':     csv_cache[ds_id],
            'benchmark':    'databench',
        })

        if limit and len(tasks) >= limit:
            break

    return tasks


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_experiment(tasks, output_dir, config_file, react_round=5,
                   vote=False, vote_k=1, debug=False, run_tag='', benchmark='databench'):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    vote_tag = f'_vote{vote_k}' if vote and vote_k > 1 else ''
    name = f'tablezoomer_{benchmark}_{run_tag}{vote_tag}_{timestamp}'
    jsonl_path = os.path.join(output_dir, f'{name}_results.jsonl')
    summary_path = os.path.join(output_dir, f'{name}_summary.md')

    # Table schema cache dir
    schema_dir = os.path.join(output_dir, 'table_schemas')
    os.makedirs(schema_dir, exist_ok=True)

    # Init TableZoomer — must chdir because its config uses relative paths
    original_cwd = os.getcwd()
    os.chdir(TABLEZOOMER_ROOT)
    pipe = TableZoomer(config_file=config_file, max_react_round=react_round)
    os.chdir(original_cwd)

    # Patch prompts with dataset-specific examples and rules
    _patch_prompts(pipe, benchmark)

    results = []
    correct = 0
    total = 0
    errors = 0

    for task in tqdm(tasks, desc=f'Running TableZoomer on {benchmark}'):
        task_id = task['task_id']
        question = task['question']
        gold = task['answer']
        answer_type = task['answer_type']
        csv_path = task['csv_path']
        ds_id = task['dataset_id']

        table_desc_file = os.path.join(schema_dir, f'{ds_id}.json')

        if debug:
            print(f'\n[{task_id}] {question[:100]}')
            print(f'  gold={gold}  answer_type={answer_type}')

        pred = None
        elapsed = 0
        attempt_errors = []
        log_item = None
        _in_tok = _out_tok = -1

        # For multiple-choice tasks, append options to the question
        choices = task.get('choices')
        query = question
        if answer_type == 'choice' and choices:
            choice_str = ' '.join(f'{chr(65+i)}) {c}' for i, c in enumerate(choices))
            query = f'{question}\nOptions: {choice_str}\nAnswer with the option letter only (A/B/C/D).'

        try:
            # Snapshot cost_manager before call to compute per-case token delta
            try:
                from metagpt.context import Context
                _ctx = Context()
                _tok_before = (_ctx.cost_manager.total_prompt_tokens,
                               _ctx.cost_manager.total_completion_tokens)
            except Exception:
                _tok_before = None

            t0 = time.time()
            if vote and vote_k > 1:
                response, log_item = pipe.simple_voting(
                    query, csv_path, table_desc_file, k=vote_k)
            else:
                response, log_item = pipe.execute_qa(
                    query, csv_path, table_desc_file)
            elapsed = time.time() - t0

            if _tok_before is not None:
                try:
                    _ctx2 = Context()
                    _in_tok  = _ctx2.cost_manager.total_prompt_tokens     - _tok_before[0]
                    _out_tok = _ctx2.cost_manager.total_completion_tokens  - _tok_before[1]
                except Exception:
                    _in_tok = _out_tok = -1
            else:
                _in_tok = _out_tok = -1

            # Post-process answer
            try:
                pred = response_format(question, response)
            except Exception:
                pred = response
        except Exception as e:
            tb = traceback.format_exc()
            attempt_errors.append(tb)
            errors += 1
            if debug:
                print(f'  [ERROR] {e}')

        if pred is None:
            pred = ''

        if benchmark in ('wikitq', 'wikitq4k'):
            is_correct = check_correct_wikitq(str(pred), gold)
        elif benchmark in ('ltb', 'longtablebench'):
            is_correct = check_ltb_correct(str(pred), gold, answer_type)
        else:
            is_correct = check_correct(str(pred), gold, answer_type)
        if is_correct:
            correct += 1
        total += 1

        n_rounds = len(log_item.get('code_prompt', [])) if log_item else -1

        record = {
            'task_id':        task_id,
            'dataset_id':     ds_id,
            'question':       question,
            'gold':           gold,
            'pred':           str(pred),
            'pred_raw':       response if 'response' in dir() else '',
            'correct':        is_correct,
            'answer_type':    answer_type,
            'qtype':          task.get('qtype', ''),
            'table_format':   task.get('table_format', ''),
            'elapsed_seconds': round(elapsed, 2),
            'n_rounds':       n_rounds,
            'input_tokens':   _in_tok,
            'output_tokens':  _out_tok,
            'attempt_errors': attempt_errors,
        }
        results.append(record)

        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

        status = 'CORRECT' if is_correct else 'WRONG'
        acc_so_far = correct / total if total > 0 else 0
        print(f'  [{task_id}] {status}  pred={repr(str(pred)[:80])}  '
              f'gold={repr(str(gold)[:80])}  running_acc={acc_so_far:.2%}')

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    def _acc_stats(records, key):
        stats = {}
        for r in records:
            v = r.get(key, '') or 'unknown'
            stats.setdefault(v, {'correct': 0, 'total': 0})
            stats[v]['total'] += 1
            if r['correct']:
                stats[v]['correct'] += 1
        return stats

    type_stats   = _acc_stats(results, 'answer_type')
    qtype_stats  = _acc_stats(results, 'qtype')
    format_stats = _acc_stats(results, 'table_format')

    overall_acc = correct / total if total > 0 else 0
    valid_total = total - errors
    valid_acc = correct / valid_total if valid_total > 0 else 0

    total_time   = sum(r['elapsed_seconds'] for r in results)
    avg_time     = total_time / total if total > 0 else 0
    valid_rounds = [r['n_rounds'] for r in results if r.get('n_rounds', -1) >= 0]
    avg_rounds   = sum(valid_rounds) / len(valid_rounds) if valid_rounds else 0
    valid_in     = [r['input_tokens']  for r in results if r.get('input_tokens',  -1) >= 0]
    valid_out    = [r['output_tokens'] for r in results if r.get('output_tokens', -1) >= 0]
    avg_in_tok   = sum(valid_in)  / len(valid_in)  if valid_in  else -1
    avg_out_tok  = sum(valid_out) / len(valid_out) if valid_out else -1

    lines = [
        f'# TableZoomer Experiment — {benchmark}',
        f'**Date**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'**Config**: {config_file}',
        f'**Vote**: {"k=" + str(vote_k) if vote else "off"}',
        '',
        '## Overall Results',
        f'- Total tasks: {total}',
        f'- Correct: {correct}',
        f'- Errors (no pred): {errors}',
        f'- Overall accuracy: {overall_acc:.2%}',
        f'- Valid accuracy (excl. errors): {valid_acc:.2%}',
        f'- Total elapsed: {total_time:.1f}s  avg: {avg_time:.1f}s/case',
        f'- Avg reasoning rounds: {avg_rounds:.2f}',
        f'- Avg input tokens: {avg_in_tok:.0f}  avg output tokens: {avg_out_tok:.0f}',
        '',
        '## Per Answer-Type Breakdown',
    ]
    for at, s in sorted(type_stats.items()):
        acc = s['correct'] / s['total'] if s['total'] > 0 else 0
        lines.append(f'- {at}: {s["correct"]}/{s["total"]} = {acc:.2%}')

    # Per question-type breakdown (EM/BCF/FCM/FR/EKF/INI)
    if any(r.get('qtype') for r in results):
        lines.extend(['', '## Per Question-Type Breakdown (EM/BCF/FCM/FR/EKF/INI)'])
        for qt, s in sorted(qtype_stats.items()):
            acc = s['correct'] / s['total'] if s['total'] > 0 else 0
            lines.append(f'- {qt}: {s["correct"]}/{s["total"]} = {acc:.2%}')

    # Per table-format breakdown (Markdown/HTML/JSON/LaTeX/SQL/XML/CSV/INI)
    if any(r.get('table_format') for r in results):
        lines.extend(['', '## Per Table-Format Breakdown'])
        for fmt, s in sorted(format_stats.items()):
            acc = s['correct'] / s['total'] if s['total'] > 0 else 0
            lines.append(f'- {fmt}: {s["correct"]}/{s["total"]} = {acc:.2%}')

    # Per-case detail (only for ltb)
    if benchmark == 'ltb':
        lines.extend(['', '## Per-Case Detail'])
        lines.append('| task_id | qtype | format | correct | rounds | in_tok | out_tok | elapsed_s |')
        lines.append('|---------|-------|--------|---------|--------|--------|---------|-----------|')
        for r in results:
            lines.append(
                f'| {r["task_id"]} | {r.get("qtype","")} | {r.get("table_format","")} '
                f'| {"Y" if r["correct"] else "N"} '
                f'| {r.get("n_rounds",-1)} '
                f'| {r.get("input_tokens",-1)} '
                f'| {r.get("output_tokens",-1)} '
                f'| {r["elapsed_seconds"]} |'
            )

    # Per dataset breakdown
    ds_stats = {}
    for r in results:
        ds = r['dataset_id']
        ds_stats.setdefault(ds, {'correct': 0, 'total': 0})
        ds_stats[ds]['total'] += 1
        if r['correct']:
            ds_stats[ds]['correct'] += 1

    lines.extend(['', '## Per Dataset Breakdown'])
    for ds, s in sorted(ds_stats.items()):
        acc = s['correct'] / s['total'] if s['total'] > 0 else 0
        lines.append(f'- {ds}: {s["correct"]}/{s["total"]} = {acc:.2%}')

    summary_text = '\n'.join(lines)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)

    print('\n' + summary_text)
    print(f'\nResults: {jsonl_path}')
    print(f'Summary: {summary_path}')
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='TableZoomer multi-benchmark experiment runner')
    p.add_argument('--benchmark', default='databench',
                   choices=['databench', 'wikitq', 'wikitq4k', 'tqabench', 'ltb'],
                   help='Which benchmark to run')
    # DataBench
    p.add_argument('--databench_split', default='semeval_test',
                   choices=['train', 'semeval_train', 'semeval_dev', 'semeval_test'])
    p.add_argument('--databench_cache', default=None)
    p.add_argument('--csv_root', default=None)
    # WikiTQ
    p.add_argument('--wikitq_root',
                   default=r'C:/Users/11326/Desktop/Data agent/ReAcTable/dataset/WikiTableQuestions')
    p.add_argument('--wikitq_split', default='unseen', choices=['unseen', 'seen'])
    # WikiTQ-4k
    p.add_argument('--wikitq4k_root',
                   default=r'C:/Users/11326/Desktop/Data agent/AixelAsk/dataset/WikiTQ-4k')
    p.add_argument('--wikitq4k_split', default='all',
                   choices=['train', 'valid', 'test', 'test&valid', 'all'])
    # TQA-Bench
    p.add_argument('--scale', default='32k')
    # LongTableBench
    p.add_argument('--ltb_root',
                   default=r'C:/Users/11326/Desktop/Data agent/LongTableBench')
    p.add_argument('--split', default='single', choices=['single', 'multi'])
    p.add_argument('--merge_multi', action='store_true', help='Pre-merge multi-table LTB tasks via LLM')
    # Common
    p.add_argument('--samples', type=int, default=50)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--random_sample', type=int, default=None,
                   help='Randomly sample N tasks from the full dataset (overrides offset/samples slicing)')
    p.add_argument('--seed', type=int, default=42, help='Random seed for --random_sample')
    p.add_argument('--config', default='agent_config/example.yaml')
    p.add_argument('--react_round', type=int, default=5)
    p.add_argument('--vote', action='store_true')
    p.add_argument('--vote_k', type=int, default=3)
    p.add_argument('--output_dir', default='experiments/tablezoomer')
    p.add_argument('--debug', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    load_limit = 999999 if args.random_sample else args.offset + args.samples

    print(f'Benchmark : {args.benchmark}')
    print(f'Samples   : {args.samples} (offset={args.offset})')
    if args.random_sample:
        print(f'Random    : {args.random_sample} cases, seed={args.seed}')
    print(f'Config    : {args.config}')
    print(f'Vote      : {"k=" + str(args.vote_k) if args.vote else "off"}')
    print(f'Output    : {args.output_dir}')

    if args.benchmark == 'databench':
        tasks = load_databench_tasks_csv(
            split=args.databench_split, limit=load_limit,
            cache_dir=args.databench_cache, csv_root=args.csv_root)
        run_tag = args.databench_split
    elif args.benchmark == 'wikitq':
        tasks = load_wikitq_tasks_csv(
            wikitq_root=args.wikitq_root, split=args.wikitq_split, limit=load_limit)
        run_tag = args.wikitq_split
    elif args.benchmark == 'wikitq4k':
        tasks = load_wikitq4k_tasks_csv(
            wikitq4k_root=args.wikitq4k_root, split=args.wikitq4k_split, limit=load_limit)
        run_tag = f'wikitq4k_{args.wikitq4k_split}'
    elif args.benchmark == 'tqabench':
        tasks = load_tqabench_tasks_csv(scale=args.scale, limit=load_limit)
        run_tag = f'scale{args.scale}'
    elif args.benchmark == 'ltb':
        tasks = load_ltb_tasks_csv(
            ltb_root=args.ltb_root, split=args.split, scale=args.scale, limit=load_limit,
            merge_multi=args.merge_multi)
        run_tag = f'{args.scale}_{args.split}'

    if args.random_sample:
        import random
        rng = random.Random(args.seed)
        if args.random_sample < len(tasks):
            tasks = rng.sample(tasks, args.random_sample)
        run_tag = f'{run_tag}_rand{args.random_sample}_seed{args.seed}'
    else:
        tasks = tasks[args.offset:]
        if args.samples:
            tasks = tasks[:args.samples]
        if args.offset:
            run_tag = f'{run_tag}_from{args.offset}'

    print(f'Loaded {len(tasks)} tasks.')
    if not tasks:
        print('No tasks found.')
        sys.exit(1)

    from collections import Counter
    print('Answer types:', dict(Counter(t['answer_type'] for t in tasks)))

    run_experiment(
        tasks,
        output_dir=args.output_dir,
        config_file=args.config,
        react_round=args.react_round,
        vote=args.vote,
        vote_k=args.vote_k,
        debug=args.debug,
        run_tag=run_tag,
        benchmark=args.benchmark,
    )
