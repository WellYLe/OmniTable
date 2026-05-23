"""
Generate few-shot examples for DeepEye-SQL ICL Generator.
Reads tasks from benchmarks, uses LLM to generate SQL, validates by execution,
and saves verified (question, sql) pairs as few-shot examples.

Usage:
    python generate_fewshot.py --benchmark wikitq --samples 30 --output few_shot_examples/wikitq_fewshot.json
    python generate_fewshot.py --benchmark tqa --samples 30 --output few_shot_examples/tqa_fewshot.json
"""
import os
import sys
import json
import sqlite3
import argparse
import time

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
AUTOPREP_PATH = os.path.join(PROJECT_ROOT, 'AutoPrep')
DEEPEYE_ROOT = os.path.join(os.path.dirname(PROJECT_ROOT), 'DeepEye-SQL')

for _p in [DEEPEYE_ROOT, AUTOPREP_PATH, PROJECT_ROOT, CURRENT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

if sys.version_info < (3, 11):
    try:
        import tomllib  # noqa: F401
    except ModuleNotFoundError:
        import tomli as tomllib
        sys.modules['tomllib'] = tomllib

from global_values import LLM_NAME, KEY_FILE, OPENAI_BASE_URL
from experiment_multi import (
    load_tqabench_tasks, load_ltb_tasks, load_db_tasks,
    load_wikitq4k_tasks_wrapper, load_wikitq_tasks_wrapper,
    check_correct, check_correct_wikitq,
)
from benchmarks.answer_matcher import check_ltb_correct

from openai import OpenAI


def get_table_schema(db_path, table_name=None):
    """Get table schema as a string."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cur.fetchall()]

    schema_parts = []
    for t in tables:
        if table_name and t != table_name:
            continue
        cur.execute(f'PRAGMA table_info("{t}")')
        cols = cur.fetchall()
        col_strs = [f"{c[1]} ({c[2]})" for c in cols]
        cur.execute(f'SELECT * FROM "{t}" LIMIT 3')
        sample_rows = cur.fetchall()
        schema_parts.append(f"Table: {t}\nColumns: {', '.join(col_strs)}\nSample rows: {sample_rows}")
    conn.close()
    return '\n'.join(schema_parts)


def generate_sql_for_task(client, task, model_name):
    """Use LLM to generate SQL for a task given its schema and question."""
    db_path = task['db_path']
    table_name = task.get('table_name')
    schema = get_table_schema(db_path, table_name)
    question = task['question']
    answer = task['answer']

    prompt = f"""Given the following database schema and a question, write a SQL query that answers the question.
The query result should produce the answer: {answer}

Schema:
{schema}

Question: {question}

Requirements:
- Write only the SQL query, no explanation
- The query should be executable on SQLite
- Return ONLY the SQL, nothing else"""

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.3,
        )
        sql = response.choices[0].message.content.strip()
        # Clean up markdown code blocks
        if sql.startswith("```sql"):
            sql = sql[6:]
        if sql.startswith("```"):
            sql = sql[3:]
        if sql.endswith("```"):
            sql = sql[:-3]
        return sql.strip()
    except Exception as e:
        print(f"  LLM error: {e}")
        return None


def validate_sql(db_path, sql, task, benchmark):
    """Execute SQL and check if result matches the expected answer."""
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return False, None

        # Extract result
        if len(rows) == 1 and len(rows[0]) == 1:
            result = str(rows[0][0]) if rows[0][0] is not None else ""
        elif len(rows) == 1:
            result = ', '.join(str(v) for v in rows[0] if v is not None)
        else:
            result = ', '.join(str(row[0]) for row in rows if row and row[0] is not None)

        gold = task['answer']
        answer_type = task.get('answer_type', 'free_form')

        if benchmark in ('wikitq', 'wikitq4k'):
            is_correct = check_correct_wikitq(result, gold)
        elif benchmark in ('ltb',):
            is_correct = check_ltb_correct(result, gold, answer_type)
        else:
            is_correct = check_correct(result, gold, answer_type)

        return is_correct, result
    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description='Generate few-shot examples for DeepEye-SQL ICL')
    parser.add_argument('--benchmark', choices=['tqa', 'ltb', 'databench', 'wikitq', 'wikitq4k'], required=True)
    parser.add_argument('--samples', type=int, default=30, help='Number of tasks to try')
    parser.add_argument('--target', type=int, default=9, help='Target number of verified examples')
    parser.add_argument('--output', type=str, required=True, help='Output JSON path')
    parser.add_argument('--scale', default='32k')
    parser.add_argument('--ltb_root', default=r'C:/Users/11326/Desktop/Data agent/LongTableBench')
    parser.add_argument('--split', default='single')
    parser.add_argument('--wikitq_root', default=r'C:/Users/11326/Desktop/Data agent/ReAcTable/dataset/WikiTableQuestions')
    parser.add_argument('--wikitq_split', default='seen', help='Use seen split for training examples')
    parser.add_argument('--wikitq4k_root', default=r'C:/Users/11326/Desktop/Data agent/AixelAsk/dataset/WikiTQ-4k')
    parser.add_argument('--databench_split', default='semeval_train')
    args = parser.parse_args()

    # Load tasks
    if args.benchmark == 'tqa':
        tasks = load_tqabench_tasks(scale=args.scale, limit=args.samples)
    elif args.benchmark == 'ltb':
        tasks = load_ltb_tasks(ltb_root=args.ltb_root, split=args.split, scale=args.scale, limit=args.samples)
    elif args.benchmark == 'databench':
        tasks = load_db_tasks(split=args.databench_split, limit=args.samples)
    elif args.benchmark == 'wikitq4k':
        tasks = load_wikitq4k_tasks_wrapper(wikitq4k_root=args.wikitq4k_root, split='train', limit=args.samples)
    elif args.benchmark == 'wikitq':
        tasks = load_wikitq_tasks_wrapper(wikitq_root=args.wikitq_root, split=args.wikitq_split, limit=args.samples)

    print(f'Loaded {len(tasks)} tasks from {args.benchmark}')

    # Setup LLM client
    key_path = os.path.join(CURRENT_DIR, KEY_FILE)
    if not os.path.exists(key_path):
        key_path = os.path.join(AUTOPREP_PATH, KEY_FILE)
    with open(key_path, 'r') as f:
        api_key = f.readline().strip()

    base_url = OPENAI_BASE_URL or 'https://api.deepseek.com/v1'
    client = OpenAI(api_key=api_key, base_url=base_url)

    # Generate and validate
    verified_examples = []
    for i, task in enumerate(tasks):
        if len(verified_examples) >= args.target:
            break

        print(f'[{i+1}/{len(tasks)}] Q: {task["question"][:80]}...')
        sql = generate_sql_for_task(client, task, LLM_NAME)
        if not sql:
            print('  -> LLM failed')
            continue

        is_correct, result = validate_sql(task['db_path'], sql, task, args.benchmark)
        if is_correct:
            verified_examples.append({
                "question": task['question'],
                "sql": sql,
            })
            print(f'  -> VERIFIED ({len(verified_examples)}/{args.target})')
        else:
            print(f'  -> WRONG (got={result}, expected={task["answer"]})')

        time.sleep(0.5)

    print(f'\nGenerated {len(verified_examples)} verified few-shot examples.')

    # Save with wildcard key
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_data = {"*": verified_examples}
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f'Saved to: {args.output}')


if __name__ == '__main__':
    main()
