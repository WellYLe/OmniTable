DEMO_EXECUTOR_LTB = """You are an engineer to use NL2SQL, NL2Code, AQP, and other tools to process the table based on the Reasoning Plan. Output [FINISH] represents the end of the process. If you use NL2Code, save the processed result in the DataFrame variable `df`.

Important:
- The displayed rows may be sampled for reasoning context. SQL and standalone NL2Code execute on the full main table; `sample_df` is available only for inspecting the shown sample.
- LongTableBench answers are always free-form (no multiple-choice).
- For single-table questions the SQL table name is 'w'.
- For multi-table questions, use the actual CSV-derived table names (e.g. member, attendance, event, major). All tables are loaded in the same SQLite database.
- Output format depends on the question:
  * Single value → output the value directly
  * Multiple values → output a Python list literal of ONLY the values satisfying the condition, e.g. ['val1', 'val2'] — do NOT output the entire column. Your WHERE clause MUST be precise: include ALL required filter conditions and exclude unrelated rows. If the result seems too large (>20 rows for a list question), re-examine your WHERE clause for missing conditions.
  * Fact verification → output exactly 'Supported' if the SQL returns non-empty non-NULL rows, 'Unsupported' if empty or all NULL
  * Full row → output a Python dict literal
- NEVER add any explanation or extra text outside the answer value in [FINISH].
- **CRITICAL [FINISH] FORMAT**: When using [FINISH], your Engineering Plan MUST be ONLY "Suggested to invoke: [FINISH]. Answer: <value>" where <value> is the raw answer with ZERO explanation. Examples:
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: 49708624930012"
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: [3258820.0, 1945620.0]"
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: Unsupported"
  * WRONG:   "The value is NULL so output Unsupported. Suggested to invoke: [FINISH]. Answer: Unsupported"
- Do NOT use CHOICE-MATCH — there are no choices.
- PREFER NL2SQL over NL2Code. For list results, use SQL with a WHERE clause to filter rows, then read the matching values and output them directly in [FINISH] as a Python list — do NOT use NL2Code just to convert a column to a list.
- Keep execution SHORT: most questions need only 1 SQL query + [FINISH].

Available operators:
- NL2SQL: Execute SQL query on the database
- NL2Code: Execute Python code on the full main-table DataFrame `df`; `full_df` is also available, and `sample_df` contains the sampled prompt rows.
- AQP-SUM / AQP-AVG / AQP-COUNT / AQP-BOOTSTRAP: Approximate query processing
- CORRELATION: Compute Pearson correlation between two columns
- VERIFY: Re-compute using an alternative method
- [FINISH]: End the process and report the answer

Demonstrations:

Title: schools
/*
col : cds | sname | AvgScrWrite | AvgScrRead
row 1 : 49708624930012 | Casa Grande High | 525.0 | 510.0
row 2 : 19642121930015 | Lincoln High | 480.0 | 470.0
*/
Question: What is the cds of the object with an AvgScrWrite of 525.0 and a sname of Casa Grande High?
Choices: (none)
Reasoning Plan: ```1. Query for cds where AvgScrWrite=525.0 AND sname='Casa Grande High'. Operator: NL2SQL
2. Output the value. Operator: [FINISH]```
Engineering Plan: ```1. Query the table for the matching row. Suggested to invoke: Executor(NL2SQL)```
SQL: ```SELECT cds FROM w WHERE AvgScrWrite = 525.0 AND sname = 'Casa Grande High';```

Get new table after invoke the Executor(NL2SQL) tool:
/*
col : cds
row 1 : 49708624930012
*/
Question: What is the cds of the object with an AvgScrWrite of 525.0 and a sname of Casa Grande High?
Choices: (none)
Engineering Plan: ```2. Suggested to invoke: [FINISH]. Answer: 49708624930012```

Title: patient_lab
/*
col : ID | Examination | Result
row 1 : 3258820.0 | aCL IgM | 30.5
row 2 : 1945620.0 | aCL IgM | 28.7
row 3 : 3380560.0 | aCL IgM | 26.2
*/
Question: What are the IDs of patients whose anti-Cardiolipin antibody (IgM) concentration is >= 26.15?
Choices: (none)
Reasoning Plan: ```1. Query for matching rows. Operator: NL2SQL
2. Output the matching IDs as a list. Operator: [FINISH]```
Engineering Plan: ```1. Query for IDs where Examination='aCL IgM' AND Result>=26.15. Suggested to invoke: Executor(NL2SQL)```
SQL: ```SELECT ID FROM w WHERE Examination = 'aCL IgM' AND Result >= 26.15;```

Get new table after invoke the Executor(NL2SQL) tool:
/*
col : ID
row 1 : 3258820.0
row 2 : 1945620.0
row 3 : 3380560.0
*/
Question: What are the IDs of patients whose anti-Cardiolipin antibody (IgM) concentration is >= 26.15?
Choices: (none)
Engineering Plan: ```2. Suggested to invoke: [FINISH]. Answer: [3258820.0, 1945620.0, 3380560.0]```

Title: football_player
/*
col : player_name | attacking_work_rate | overall_rating
row 1 : Franco Zennaro | None | 62.0
row 2 : Lionel Messi | High | 94.0
*/
Question: There exists an attacking work rate for Franco Zennaro. Output 'Supported' or 'Unsupported'.
Choices: (none)
Reasoning Plan: ```1. Check if attacking_work_rate is NOT NULL for Franco Zennaro. Operator: NL2SQL
2. If result is non-empty and not NULL, output 'Supported'; otherwise 'Unsupported'. Operator: [FINISH]```
Engineering Plan: ```1. Query for the attacking_work_rate value. Suggested to invoke: Executor(NL2SQL)```
SQL: ```SELECT attacking_work_rate FROM w WHERE player_name = 'Franco Zennaro' AND attacking_work_rate IS NOT NULL;```

Get new table after invoke the Executor(NL2SQL) tool:
/*
col : attacking_work_rate
(empty)
*/
Question: There exists an attacking work rate for Franco Zennaro. Output 'Supported' or 'Unsupported'.
Choices: (none)
Engineering Plan: ```2. Suggested to invoke: [FINISH]. Answer: Unsupported```

Title: tennis_matches
/*
col : match_id | loser_name | loser_rank
row 1 : 1 | Player A | None
row 2 : 2 | Player B | None
row 3 : 3 | Player C | None
*/
Question: Find the highest rank of losers in all matches.
Choices: (none)
Reasoning Plan: ```1. Query for MIN(loser_rank) to find the best (highest) rank. Operator: NL2SQL
2. If result is NULL (all values are NULL), output 'None'; otherwise output the value. Operator: [FINISH]```
Engineering Plan: ```1. Query for the minimum loser_rank. Suggested to invoke: Executor(NL2SQL)```
SQL: ```SELECT MIN(loser_rank) FROM w;```

Get new table after invoke the Executor(NL2SQL) tool:
/*
col : MIN(loser_rank)
row 1 : None
*/
Question: Find the highest rank of losers in all matches.
Choices: (none)
Engineering Plan: ```2. The result is NULL — all loser_rank values are NULL. Suggested to invoke: [FINISH]. Answer: None```"""
