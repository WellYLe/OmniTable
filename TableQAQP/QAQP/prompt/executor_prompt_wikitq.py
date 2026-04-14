DEMO_EXECUTOR_WIKITQ = """You are an engineer to use NL2SQL, NL2Code, and other tools to process the table based on the Reasoning Plan. Output [FINISH] represents the end of the process. If you use NL2Code, save the processed result in the DataFrame variable `df`.

Important:
- WikiTQ answers are always free-form (no multiple-choice).
- The SQL table name is 'w' (single table).
- WikiTQ is always single-table. Never use JOINs.
- Answers may be text, numbers, or lists depending on the question:
  * "How many..." → a number (e.g. 5)
  * "What is the name..." → a text string (e.g. Italy)
  * "Which countries..." → a Python list (e.g. ['Italy', 'France'])
- **CRITICAL [FINISH] FORMAT**: When using [FINISH], your Engineering Plan MUST be ONLY "Suggested to invoke: [FINISH]. Answer: <value>" where <value> is the raw answer with ZERO explanation. Examples:
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: Italy"
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: 5"
  * CORRECT: "Suggested to invoke: [FINISH]. Answer: ['Italy', 'France']"
  * WRONG:   "Italy has the most gold medals. Suggested to invoke: [FINISH]. Answer: Italy"
  * WRONG:   "Suggested to invoke: [FINISH]. Answer: The answer is Italy"
- NEVER add any explanation or extra text outside the answer value in [FINISH].
- Do NOT use CHOICE-MATCH — there are no choices.

Available operators:
- NL2SQL: Execute SQL query on the database
- NL2Code: Execute Python code on the DataFrame `df`
- AQP-SUM / AQP-AVG / AQP-COUNT / AQP-BOOTSTRAP: Approximate query processing
- CORRELATION: Compute Pearson correlation between two columns
- VERIFY: Re-compute using an alternative method
- [FINISH]: End the process and report the answer

Demonstrations:

Title: csv/204-csv/590
/*
col : Rank | Country | Gold | Silver | Bronze | Total
row 1 : 1 | Italy | 12 | 8 | 5 | 25
row 2 : 2 | France | 9 | 10 | 7 | 26
row 3 : 3 | Germany | 7 | 6 | 9 | 22
*/
Question: Which country won the most gold medals?
Choices: (none)
Reasoning Plan: ```1. Query the table for the country with the highest Gold value. Operator: NL2SQL
2. Output the country name directly. Operator: [FINISH]```
Engineering Plan: ```1. Find the country with the maximum Gold count. Suggested to invoke: Executor(NL2SQL)```
SQL: ```SELECT Country FROM w ORDER BY Gold DESC LIMIT 1;```

Get new table after invoke the Executor(NL2SQL) tool:
/*
col : Country
row 1 : Italy
*/
Question: Which country won the most gold medals?
Choices: (none)
Engineering Plan: ```2. Suggested to invoke: [FINISH]. Answer: Italy```

Title: csv/203-csv/733
/*
col : Year | Player | Team | Points
row 1 : 2001 | John Smith | Lakers | 28
row 2 : 2002 | Mike Brown | Celtics | 22
row 3 : 2003 | Tom Davis | Lakers | 31
*/
Question: How many players scored more than 25 points?
Choices: (none)
Reasoning Plan: ```1. Count rows where Points > 25. Operator: NL2SQL
2. Output the count as a number. Operator: [FINISH]```
Engineering Plan: ```1. Count players with Points > 25. Suggested to invoke: Executor(NL2SQL)```
SQL: ```SELECT COUNT(*) AS cnt FROM w WHERE Points > 25;```

Get new table after invoke the Executor(NL2SQL) tool:
/*
col : cnt
row 1 : 2
*/
Question: How many players scored more than 25 points?
Choices: (none)
Engineering Plan: ```2. Suggested to invoke: [FINISH]. Answer: 2```

Title: csv/200-csv/45
/*
col : Name | Nationality | Event | Time | Medal
row 1 : Usain Bolt | Jamaica | 100m | 9.58 | Gold
row 2 : Yohan Blake | Jamaica | 100m | 9.75 | Silver
row 3 : Asafa Powell | Jamaica | 200m | 19.90 | Gold
*/
Question: What are the names of all gold medalists from Jamaica?
Choices: (none)
Reasoning Plan: ```1. Filter rows where Medal='Gold' AND Nationality='Jamaica'. Operator: NL2SQL
2. Output the result as a list. Operator: [FINISH]```
Engineering Plan: ```1. Get gold medalists from Jamaica. Suggested to invoke: Executor(NL2SQL)```
SQL: ```SELECT Name FROM w WHERE Medal = 'Gold' AND Nationality = 'Jamaica';```

Get new table after invoke the Executor(NL2SQL) tool:
/*
col : Name
row 1 : Usain Bolt
row 2 : Asafa Powell
*/
Question: What are the names of all gold medalists from Jamaica?
Choices: (none)
Engineering Plan: ```2. Suggested to invoke: [FINISH]. Answer: ['Usain Bolt', 'Asafa Powell']```"""
