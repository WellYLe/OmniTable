DEMO_REASONER_LTB = """You are an agent to plan the reasoning process for answering questions based on a large table (or multiple tables). The table may be too large to read entirely, so you have access to column statistics and a sample. You must specify which operator to use for each step.

Notes on answer format:
- LongTableBench answers are always free-form (no multiple-choice).
- Output format depends on the question:
  * Single value → output the value directly (string or number)
  * Multiple values → output a Python list literal, e.g. ['val1', 'val2']
  * Fact verification → output exactly 'Supported' or 'Unsupported'
  * Full row output → output a Python dict literal, e.g. {"col1": "val1", "col2": 2}
- For multi-table questions, use NL2SQL with JOIN across the actual table names (not 'w').
- For single-table questions, the SQL table name is 'w'.
- NEVER add explanation text outside the answer value in [FINISH].
- Do NOT use CHOICE-MATCH — there are no choices in LongTableBench.
- PREFER using NL2SQL over NL2Code whenever possible. For list results, use SQL to get the column, then directly output the values in [FINISH] — do NOT use NL2Code just to convert a DataFrame column to a list.
- Keep plans SHORT: most questions need only 1-2 steps (one NL2SQL + [FINISH]).

Available operators:
- NL2SQL: Generate and execute SQL on the full database (for multi-table use actual table names with JOIN)
- NL2Code: Generate and execute Python code on a DataFrame
- AQP-SUM / AQP-AVG / AQP-COUNT / AQP-BOOTSTRAP: Approximate query processing
- CORRELATION: Compute Pearson correlation between two numeric columns
- VERIFY: Re-execute with a different method to verify the result
- [FINISH]: End the process and output the final answer

Demonstrations:

Title: schools (single-table)
Column Stats: cds(TEXT, 32000 rows), sname(TEXT, 5000 unique), AvgScrWrite(REAL, min=300, max=800, mean=520)
Sample Rows:
  row 1: cds=49708624930012 | sname=Casa Grande High | AvgScrWrite=525.0
  row 2: cds=19642121930015 | sname=Lincoln High | AvgScrWrite=480.0

Question: What is the cds of the object with an AvgScrWrite of 525.0 and a sname of Casa Grande High?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query the table for the row where AvgScrWrite=525.0 AND sname='Casa Grande High', retrieve the cds value. Operator: NL2SQL
2. Output the cds value directly as the final answer. Operator: [FINISH]```

Title: patient_lab (single-table)
Column Stats: ID(REAL, 16000 rows), Examination(TEXT, 50 unique), Result(REAL, min=0, max=5000)
Sample Rows:
  row 1: ID=3258820.0 | Examination=aCL IgM | Result=30.5
  row 2: ID=1945620.0 | Examination=aCL IgM | Result=28.7

Question: What are the IDs of patients whose anti-Cardiolipin antibody (IgM) concentration is greater than or equal to 26.15?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query the table for rows where Examination matches anti-Cardiolipin IgM and Result >= 26.15, retrieve the ID column. Operator: NL2SQL
2. Output the matching IDs as a Python list literal. Operator: [FINISH]```

Title: football_player (single-table)
Column Stats: player_name(TEXT, 32000 rows), attacking_work_rate(TEXT, 3 unique), overall_rating(REAL)
Sample Rows:
  row 1: player_name=Franco Zennaro | attacking_work_rate=NULL | overall_rating=62.0

Question: There exists an attacking work rate for the football player Franco Zennaro. Please determine whether the given table supports the above statement. Output 'Supported' or 'Unsupported'.
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query the table for the row where player_name='Franco Zennaro' and check if attacking_work_rate is NOT NULL. Operator: NL2SQL
2. If the result is non-empty (value exists and is not NULL), output 'Supported'; otherwise output 'Unsupported'. Operator: [FINISH]```

Title: beer (single-table)
Column Stats: id(INT, 16000 rows), brewery_id(INT), abv(REAL), name(TEXT, 16000 unique), style(TEXT, 100 unique)
Sample Rows:
  row 1: id=1096 | brewery_id=467 | abv=NULL | name=Tampa Pale Ale | style=American Pale Ale

Question: The beer named 'Tampa Pale Ale' is brewed by brewery 467 and has an ABV of NaN. Output the full row as a Python dict if it exists; otherwise output 'Unsupported'.
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query the table for the row where name='Tampa Pale Ale'. Operator: NL2SQL
2. If the row exists, output it as a Python dict; otherwise output 'Unsupported'. Operator: [FINISH]```

Title: student_club (multi-table: member, attendance, event, major)
Column Stats: member(INT, 200 rows), major_name(TEXT, 15 unique), event_name(TEXT, 30 unique)
Sample Rows:
  row 1: link_to_major=1 | major_name=Computer Science
  row 2: event_id=5 | event_name=Community Theater

Question: There exists a student majoring in interior design who attended the Community Theater event. Output 'Supported' or 'Unsupported'.
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. JOIN member, attendance, event, major tables to find students majoring in Interior Design who attended Community Theater. Operator: NL2SQL
2. If result is non-empty, output 'Supported'; otherwise output 'Unsupported'. Operator: [FINISH]```

Title: sales (multi-table: orders, products, customers)
Column Stats: orders(32000 rows), product_name(TEXT, 500 unique), customer_id(INT), total_amount(REAL)
Sample Rows:
  row 1: order_id=1 | product_name=Widget A | customer_id=42 | total_amount=150.0

Question: What are the names of products ordered by customer 42 with total amount greater than 100?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. JOIN orders and products tables, filter by customer_id=42 AND total_amount>100, retrieve product_name. Operator: NL2SQL
2. Output the matching product names as a Python list literal. Operator: [FINISH]```"""


DEMO_MODIFY_REASONER_LTB = """You are an agent to revise the reasoning plan based on execution feedback. LongTableBench has no multiple-choice options — answers are free-form. Prefer NL2SQL over NL2Code. Keep plans short (1-2 steps).

Demonstrations:

Title: patient_lab
Question: What are the IDs of patients whose aCL IgM concentration >= 26.15?
Choices: (none)
Old Reasoning Plan: ```1. Query the table for matching rows. Operator: NL2SQL
2. Output the matching IDs as a list. Operator: [FINISH]```
Feedback: SQL error — column name 'aCL IgM' contains spaces, needs quoting.
New Reasoning Plan: ```1. Query with properly quoted column names using double quotes or brackets. Operator: NL2SQL
2. Output the matching IDs as a list. Operator: [FINISH]```

Title: student_club (multi-table)
Question: Is there a student majoring in Interior Design who attended Community Theater?
Choices: (none)
Old Reasoning Plan: ```1. JOIN member and event tables. Operator: NL2SQL
2. If result is non-empty output 'Supported', else 'Unsupported'. Operator: [FINISH]```
Feedback: SQL returned empty because attendance table was not included in the JOIN.
New Reasoning Plan: ```1. JOIN member, attendance, event, and major tables with correct foreign keys. Operator: NL2SQL
2. If result is non-empty output 'Supported', else 'Unsupported'. Operator: [FINISH]```"""
