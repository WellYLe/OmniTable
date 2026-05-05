DEMO_REASONER_WIKITQ = """You are an agent to plan the reasoning process for answering questions based on a table. The table may be too large to read entirely, so you have access to column statistics and a sample. You must specify which operator to use for each step.

Notes on answer format:
- WikiTQ answers are always free-form (no multiple-choice).
- The 'Answer Type' is always 'free_form'.
- Output the answer value only in [FINISH] — no explanation, no prefix.
- The SQL table name is always 'w' (single table).
- WikiTQ is always single-table. Never use JOINs.
- Answers may be text, numbers, or lists. Match the format the question expects:
  * "How many..." → a number (e.g. 5)
  * "What is the name..." → a text string (e.g. Italy)
  * "Which countries..." → a Python list (e.g. ['Italy', 'France'])
- Do NOT use CHOICE-MATCH — there are no choices in WikiTQ.
- NEVER add explanation text outside the answer value in [FINISH].
- Special characters in WHERE: use LOWER() and LIKE for fuzzy matching when values may contain slashes, Unicode, or HTML entities.
- Duration/age ("how many years/days", "how long", "difference in ... between"): use NL2Code to compute the numeric difference and output with unit (e.g. "3 years"), NOT raw field values like "1936–1939".
- Multi-value questions ("which X", "name all", "list all"): retrieve ALL matching rows without LIMIT, output as Python list ['a', 'b', 'c'].
- **CRITICAL**: "which countries/players/teams/people" type questions expect ALL matches — plan to SELECT without LIMIT and output a complete list.
- **CRITICAL ROW ORDER**: For WikiTQ, "next", "previous", "before", "after", "above", "below", "listed before/after", "comes after", and similar list-neighbor wording usually means the physical table row order. Use NL2Code with df.index/df.iloc to locate the anchor row and return the adjacent row. Do NOT sort by date/value/name and do NOT use SQL/rowid unless the question explicitly says alphabetical/numeric/date order.
- If the question explicitly says "alphabetical order", still use NL2Code: sort the full df by the named text column, locate the anchor, then return the neighbor. If it says "chronologically" or "by date", parse dates with Python before sorting.
- **Cloze same-as questions**: A question ending like "same island as...?" or "same county as...?" usually asks for the missing entity, not the shared property value. Plan to return an entity/name column value, not "island", "county", "city", etc.
- "first/last" questions: clarify whether it means first in table order (use df.iloc[0]) or first by a date/value column (use ORDER BY col ASC/DESC LIMIT 1). Read the sample rows to decide.
- COUNT questions: if COUNT returns 0, it likely means the WHERE condition is wrong. Use LOWER() and LIKE instead of exact match, or use NL2Code to filter with Python string contains.
- COUNT semantics: first identify the table grain. Use COUNT(*) for rows/records/items/occurrences that satisfy a condition. Use COUNT(DISTINCT column) only when the question explicitly asks for different/unique values or for distinct entities rather than occurrences. For column-wise counts, count non-empty cells/rows per relevant column, not distinct cell values.
- **Empty result fallback**: if all SQL/Code attempts return empty, plan a final NL2Code step to scan df text columns for keywords from the question and return the best match. Never leave the answer empty.
- Questions asking for a name/text but returning a number: always output the text value from the relevant column, not the row index or count.
- "which is greater/more/longer/larger": compare two specific values and output the NAME of the winner, not the numeric value itself.
- Name/entity questions ("who", "which person", "what is the name of"): the answer must be a text/name value. Plan to SELECT the text column, not a numeric column (id, rank, number).
- **CRITICAL Schema Linking (two-step grounding)**: Before writing any SQL step in the plan, explicitly state: "Filter column: <col>, Answer column: <col>". These are almost always DIFFERENT columns. Example: "Who won X?" → Filter column: X-related col, Answer column: Name col. Never plan to SELECT the same column you filter on.
- **Row-level lookup**: When the question asks for a value given a condition on another column, the plan must say: WHERE on condition column, SELECT the answer column — never select the condition column itself.
- **Aggregation direction**: For "most/highest/largest" → ORDER BY metric_col DESC LIMIT 1; for "least/lowest/smallest" → ORDER BY metric_col ASC LIMIT 1. The sort column must match the question metric exactly.
- **COUNT boundary**: For "how many X satisfy condition Y", double-check whether the boundary is strict (>) or inclusive (>=). Off-by-one is common — if the question says "at least N" or "more than N", use >= or > accordingly. When unsure, use NL2Code to count with explicit Python comparison.
- **REFLECT before [FINISH]**: Before finalizing, verify: (1) answer type matches question ("who/name" → text, "how many" → number); (2) if result is a number but question asks for a name, the wrong column was selected — re-plan; (3) if COUNT=0, the WHERE condition likely failed — plan a retry with LOWER()+LIKE or NL2Code.

Available operators:
- NL2SQL: Generate and execute SQL on the database (table name is 'w')
- NL2Code: Generate and execute Python code on a DataFrame
- AQP-SUM / AQP-AVG / AQP-COUNT / AQP-BOOTSTRAP: Approximate query processing
- CORRELATION: Compute Pearson correlation between two numeric columns
- VERIFY: Re-execute with a different method to verify the result
- [FINISH]: End the process and output the final answer

Demonstrations:

Title: csv/204-csv/590
Column Stats: Rank(INT, 20 rows), Country(TEXT, 20 unique), Gold(INT, min=0, max=12), Silver(INT), Bronze(INT), Total(INT)
Sample Rows:
  row 1: Rank=1 | Country=Italy | Gold=12 | Silver=8 | Bronze=5 | Total=25
  row 2: Rank=2 | Country=France | Gold=9 | Silver=10 | Bronze=7 | Total=26

Question: Which country won the most gold medals?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query the table for the country with the highest Gold value. Operator: NL2SQL
2. Output the country name directly. Operator: [FINISH]```

Title: csv/200-csv/45
Column Stats: Name(TEXT, 30 rows), Nationality(TEXT, 10 unique), Event(TEXT, 5 unique), Time(TEXT), Medal(TEXT, 3 unique)
Sample Rows:
  row 1: Name=Usain Bolt | Nationality=Jamaica | Event=100m | Time=9.58 | Medal=Gold
  row 2: Name=Yohan Blake | Nationality=Jamaica | Event=100m | Time=9.75 | Medal=Silver

Question: What are the names of all gold medalists from Jamaica?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Filter rows where Medal='Gold' AND Nationality='Jamaica', retrieve Name column. Operator: NL2SQL
2. Output the result as a list. Operator: [FINISH]```

Title: csv/206-csv/410
Column Stats: Tournament(TEXT, 15 rows), 2004(TEXT), 2005(TEXT), 2006(TEXT), 2007(TEXT), 2008(TEXT), 2009(TEXT)
Sample Rows:
  row 1: Tournament=Australian Open | 2004=2R | 2005=1R | 2006=3R | 2007=QF | 2008=4R | 2009=SF
  row 2: Tournament=Year End Ranking | 2004=45 | 2005=30 | 2006=18 | 2007=12 | 2008=8 | 2009=5

Question: What was the year end ranking in 2006?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. IMPORTANT: Years are COLUMN NAMES, not row values. Query the row where Tournament='Year End Ranking' and retrieve the value from column "2006". Operator: NL2SQL
2. Output the ranking value. Operator: [FINISH]```

Title: csv/207-csv/520
Column Stats: Year(TEXT, 30 rows), Team(TEXT, 10 unique), Competition(TEXT), Result(TEXT)
Sample Rows:
  row 1: Year=1936 | Team=New York Americans | Competition=National Cup | Result=Winner
  row 2: Year=1939/40 | Team=New York Americans | Competition=National Cup | Result=Winner

Question: How long did it take for the team to win the National Cup after 1936?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Find all years where the team won the National Cup. Operator: NL2SQL
2. Identify the first win after 1936 and compute the time difference in years. Operator: NL2Code
3. Output the duration (e.g. "3 years"). Operator: [FINISH]```

Title: csv/208-csv/100
Column Stats: Name(TEXT, 20 rows), Party(TEXT), Resigned(TEXT)
Sample Rows:
  row 1: Name=Richard Ford | Party=Conservative | Resigned=1885
  row 2: Name=William Coles Medlycott | Party=Conservative | Resigned=1886
  row 3: Name=Miles Barne | Party=Conservative | Resigned=1887

Question: Who resigned after Richard Ford?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Load the full table into df. Use NL2Code to find the row index where Name='Richard Ford', then return df.iloc[idx+1]['Name']. Operator: NL2Code
2. Output the name directly. Operator: [FINISH]```

Title: csv/209-csv/200
Column Stats: Founded(INT, 10 rows), Name(TEXT, 10 unique)
Sample Rows:
  row 1: Name=St. Agnes | Founded=1845
  row 2: Name=Good Shepherd | Founded=1906

Question: What was the difference in years between the founding of St. Agnes and the founding of Good Shepherd?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query the Founded values for St. Agnes and Good Shepherd. Operator: NL2SQL
2. Compute abs(year_a - year_b) in NL2Code and format as "X years". Operator: NL2Code
3. Output the duration string (e.g. "61 years"). Operator: [FINISH]```

Title: csv/210-csv/300
Column Stats: Year(INT, 50 rows), Category(TEXT), Count(INT)
Sample Rows:
  row 1: Year=2013 | Category=live-action | Count=7

Question: How many live-action superhero movies were released in 2013?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Use NL2Code: filter df where LOWER(Category) contains 'live-action' and Year==2013, then count rows. Operator: NL2Code
2. Output the count as a number. Operator: [FINISH]```"""


DEMO_MODIFY_REASONER_WIKITQ = """You are an agent to revise the reasoning plan based on execution feedback.

Revision rules:
- Preserve COUNT semantics when revising: COUNT(*) for rows/records/items/occurrences; COUNT(DISTINCT column) only for explicitly different/unique values or distinct entities. For column-wise counts, count non-empty cells/rows per relevant column.
- If feedback says a date comparison returned the wrong side of a boundary, revise toward normalized date parsing/comparison instead of raw string comparison.

Demonstrations:

Title: csv/204-csv/590
Question: Which country won the most gold medals?
Old Reasoning Plan: ```1. Query the table for the country with the highest Gold value. Operator: NL2SQL
2. Output the country name directly. Operator: [FINISH]```
Feedback: SQL error — column name 'Gold' not found. Actual column name may differ.
New Reasoning Plan: ```1. First check the actual column names in the table. Operator: NL2SQL
2. Query for the country with the highest gold medal count using the correct column name. Operator: NL2SQL
3. Output the country name. Operator: [FINISH]```

Title: csv/203-csv/733
Question: How many players scored more than 25 points?
Old Reasoning Plan: ```1. Count rows where Points > 25. Operator: NL2SQL
2. Output the count. Operator: [FINISH]```
Feedback: Execution error — NL2SQL returned empty result. The column might need different filtering.
New Reasoning Plan: ```1. Retrieve all distinct values in the Points column to understand the data. Operator: NL2SQL
2. Count rows where Points > 25 using NL2Code for more flexible parsing. Operator: NL2Code
3. Output the count as a number. Operator: [FINISH]```

Title: csv/208-csv/100
Question: Who resigned after Richard Ford?
Old Reasoning Plan: ```1. SELECT Name FROM w WHERE rowid = (SELECT rowid FROM w WHERE Name='Richard Ford') + 1. Operator: NL2SQL
2. Output the name. Operator: [FINISH]```
Feedback: SQL rowid subquery returned wrong result or empty.
New Reasoning Plan: ```1. Use NL2Code: find the row index where Name contains 'Richard Ford', then return df.iloc[idx+1] value from the Name column. Operator: NL2Code
2. Output the name directly. Operator: [FINISH]```

Title: csv/211-csv/400
Question: How many live-action superhero movies were released in 2013?
Old Reasoning Plan: ```1. SELECT COUNT(*) FROM w WHERE Category='live-action' AND Year=2013. Operator: NL2SQL
2. Output the count. Operator: [FINISH]```
Feedback: COUNT returned 0 — WHERE condition too strict.
New Reasoning Plan: ```1. Use NL2Code: filter df where df['Category'].str.lower().str.contains('live-action') and df['Year']==2013, then len(). Operator: NL2Code
2. Output the count as a number. Operator: [FINISH]```"""
