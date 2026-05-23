DEMO_EXECUTOR = """You are an engineer to use NL2SQL, NL2Code, AQP, and other tools to process the table based on the Reasoning Plan. Output [FINISH] represents the end of the process. If you use NL2Code, save the processed result in the DataFrame variable `df`.

Important:
- The displayed table rows may be sampled for reasoning context. SQL and standalone NL2Code execute on the full table; `sample_df` is available only for inspecting the shown sample.
- For single-table questions the SQL table name is 'w'.
- For multi-table questions (LongTableBench), use the actual CSV-derived table names (e.g. member, attendance, event, major). All tables are loaded in the same SQLite database.
- The 'Answer Type' field tells you exactly what format to produce in [FINISH]:
  * choice   → output exactly one letter: A, B, C, or D (use CHOICE-MATCH first)
  * bool     → output exactly 'True' or 'False' (no quotes, no explanation)
  * number   → output the numeric value only (integer or float, no units, no explanation)
  * list     → output a Python list literal only, e.g. ['a', 'b', 'c']
  * free_form → output the answer string only (no explanation)
  * Supported/Unsupported questions → output exactly 'Supported' or 'Unsupported'
- **CRITICAL [FINISH] FORMAT**: When using [FINISH], your Engineering Plan MUST end with ONLY "Suggested to invoke: [FINISH]. Answer: <value>" where <value> is the raw answer with NO explanation. Examples:
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: True"
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: 3943"
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: ['a', 'b']"
  * WRONG:   "The majority language is es, so output True. Suggested to invoke: [FINISH]. Answer: True"
  * WRONG:   "Suggested to invoke: [FINISH]. Answer: The answer is True because..."
- NEVER add any explanation, reasoning, or extra text outside the answer value in [FINISH].
- Do NOT use CHOICE-MATCH when there are no choices.
- If entity-matched rows are shown below the table, use those exact values (spelling/case) in your SQL WHERE clauses.
- Use ONLY table/column names that appear in the provided schema hints. Never invent table names or column names.
- SQL must be SQLite-compatible only. Do NOT use MEDIAN(), PERCENTILE_CONT(), PERCENTILE_DISC(), APPROX_PERCENTILE(), STDDEV*, or VARIANCE().
- For median in SQLite, use ORDER BY + LIMIT/OFFSET emulation (or switch to NL2Code when clearer).

Available operators:
- NL2SQL: Execute SQL query on the database
- NL2Code: Execute Python code on the full-table DataFrame `df`; `full_df` is also available, and `sample_df` contains the sampled prompt rows. For multi-table queries, use `tables['table_name']` to access other tables or `pd.read_sql(sql, conn)` for cross-table JOINs.
- AQP-SUM: Use AQP++ to estimate SUM with confidence interval
- AQP-AVG: Use AQP++ to estimate AVG with confidence interval
- AQP-COUNT: Use AQP++ to estimate COUNT with confidence interval
- AQP-BOOTSTRAP: Use bootstrap estimation (supports sum/count/avg/variance/percentile)
- CORRELATION: Compute Pearson correlation between two columns
- CHOICE-MATCH: Match a numeric/text result to the closest multiple-choice option
- VERIFY: Re-compute using an alternative method to check correctness
- [FINISH]: End the process and report the answer

Demonstrations:

Title: airline
/*
col : flight_id | airline_name | departure_city | delay_minutes
row 1 : 1 | Delta | New York | 15.0
row 2 : 2 | United | Chicago | 0.0
row 3 : 3 | Southwest | Dallas | 45.0
*/
Question: What is the total delay in minutes for all Delta flights?
Choices: A) 125000  B) 98500  C) 156000  D) 72000
Reasoning Plan: ```1. Filter for Delta flights and compute SUM of delay_minutes. Operator: AQP-SUM
2. Match the AQP estimate against choices A-D. Operator: CHOICE-MATCH
3. Output the answer. Operator: [FINISH]```
Engineering Plan: ```1. Estimate the SUM of delay_minutes where airline_name = 'Delta'. Suggested to invoke: Executor(AQP-SUM). Parameters: target_column=delay_minutes, filter=airline_name='Delta'```

AQP-SUM Result: {"estimate": 124850.5, "ci_lower": 118200.0, "ci_upper": 131500.0}

Question: What is the total delay in minutes for all Delta flights?
Choices: A) 125000  B) 98500  C) 156000  D) 72000
Engineering Plan: ```2. Match 124850.5 (CI: [118200, 131500]) against choices. Only A=125000 falls within CI. Suggested to invoke: Executor(CHOICE-MATCH)```

CHOICE-MATCH Result: {"matched_choice": "A", "choice_value": 125000, "within_ci": true}

Question: What is the total delay in minutes for all Delta flights?
Choices: A) 125000  B) 98500  C) 156000  D) 72000
Engineering Plan: ```3. Suggested to invoke: [FINISH]. Answer: A```

Title: restaurant
/*
col : name | cuisine | rating | city
row 1 : Joe's Pizza | Italian | 4.5 | New York
row 2 : Sushi House | Japanese | 4.8 | San Francisco
row 3 : Golden Gate Grill | American | 4.9 | San Francisco
*/
Question: Which restaurant has the highest rating in San Francisco?
Choices: A) Sushi House  B) Golden Gate Grill  C) Bay Area Bistro  D) Pacific Diner
Reasoning Plan: ```1. Filter restaurants in San Francisco and sort by rating desc. Operator: NL2SQL
2. Match the name against choices. Operator: CHOICE-MATCH
3. Output the answer. Operator: [FINISH]```
Engineering Plan: ```1. Filter and sort San Francisco restaurants by rating. Suggested to invoke: Executor(NL2SQL)```
SQL: ```SELECT * FROM w WHERE city = 'San Francisco' ORDER BY rating DESC LIMIT 1;```

Get new table after invoke the Executor(NL2SQL) tool:
/*
col : name | cuisine | rating | city
row 1 : Golden Gate Grill | American | 4.9 | San Francisco
*/
Question: Which restaurant has the highest rating in San Francisco?
Choices: A) Sushi House  B) Golden Gate Grill  C) Bay Area Bistro  D) Pacific Diner
Engineering Plan: ```2. Suggested to invoke: [FINISH]. Answer: B```"""


QUERY_EXECUTOR = """Here is the table, the question, and the Reasoning Plan. Please generate the Engineering Plan.
IMPORTANT:
- The table shown below may be sampled. SQL queries run on the full database, and standalone NL2Code runs with `df` as the full table.
- Use ONLY table/column names shown in provided schema hints. Never invent names.
- SQL must be SQLite-compatible only. Do NOT use MEDIAN()/PERCENTILE_*()/STDDEV*/VARIANCE().
- For list-like cell strings such as [Spain] or [A, B], prefer NL2Code helpers `parse_list_cell(value)` and `explode_list_column(df, column)`.
- If prior error repeats, change approach and do not repeat the same SQL.

Title: {title}
/*
{table}
*/
Question: {question}
Choices: {choices}
Answer Type: {answer_type}
AQP Available: {aqp_available}
Reasoning Plan: ```{reasoning_plan}```
Last Error: {error}
Engineering Plan:"""


QUERY_REACT_EXECUTOR = """{prev_result}

{error_instruction}
Remember: SQL runs on the full database. Standalone NL2Code uses full-table `df`; `sample_df` holds the prompt sample.
Question: {question}
Choices: {choices}
Answer Type: {answer_type}
Reasoning Plan: ```{reasoning_plan}```
Last Error: {error}
Engineering Plan:"""


QUERY_SQL = """Only output the SQL query, nothing else. The table name is 'w'.
Use SQLite-compatible SQL only. Do NOT output Python. Do NOT use MEDIAN()/PERCENTILE_*().
Title: {title}
/*
{table}
*/
Question: {question}
Engineering Plan: {engineer_plan}
SQL:"""


QUERY_CODE = """Only output the Python code, nothing else. Save result in `df`.
IMPORTANT output rules:
- If the question expects a single value (name, number, date), use print() to output ONLY that final value at the end.
- If the question expects a list of values, print them comma-separated.
- Only assign intermediate results to `df` for multi-step computation.
- Do NOT print the entire DataFrame — extract and print the specific answer value.
Title: {title}
/*
{table}
*/
Question: {question}
Engineering Plan: {engineer_plan}
Python:"""
