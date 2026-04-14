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

Title: csv/203-csv/733
Column Stats: Year(INT, 50 rows), Player(TEXT, 50 unique), Team(TEXT, 15 unique), Points(INT, min=10, max=35)
Sample Rows:
  row 1: Year=2001 | Player=John Smith | Team=Lakers | Points=28
  row 2: Year=2002 | Player=Mike Brown | Team=Celtics | Points=22

Question: How many players scored more than 25 points?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Count rows where Points > 25. Operator: NL2SQL
2. Output the count as a number. Operator: [FINISH]```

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

Title: csv/201-csv/120
Column Stats: Date(TEXT, 40 rows), Opponent(TEXT, 20 unique), Result(TEXT), Score(TEXT), Venue(TEXT)
Sample Rows:
  row 1: Date=2005-03-12 | Opponent=Brazil | Result=Win | Score=2-1 | Venue=Home
  row 2: Date=2005-06-20 | Opponent=Argentina | Result=Loss | Score=0-3 | Venue=Away

Question: What was the score when they played against Argentina at home?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Filter rows where Opponent='Argentina' AND Venue='Home', retrieve Score. Operator: NL2SQL
2. Output the score value directly. Operator: [FINISH]```

Title: csv/202-csv/88
Column Stats: Season(TEXT, 25 rows), Episodes(INT, min=8, max=26), Viewers_millions(REAL, min=2.1, max=18.5), Rating(REAL)
Sample Rows:
  row 1: Season=Season 1 | Episodes=22 | Viewers_millions=15.3 | Rating=8.2

Question: What is the total number of episodes across all seasons?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Compute SUM of Episodes column. Operator: NL2SQL
2. Output the total as a number. Operator: [FINISH]```

Title: csv/205-csv/300
Column Stats: City(TEXT, 100 rows), Population(INT, min=50000, max=8000000), Country(TEXT, 30 unique), Area_km2(REAL)
Sample Rows:
  row 1: City=Tokyo | Population=8000000 | Country=Japan | Area_km2=2190.9

Question: Which city has the largest population?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query for the city with the maximum Population. Operator: NL2SQL
2. Output the city name. Operator: [FINISH]```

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
3. Output the duration (e.g. "3 years"). Operator: [FINISH]```"""


DEMO_MODIFY_REASONER_WIKITQ = """You are an agent to revise the reasoning plan based on execution feedback.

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
3. Output the count as a number. Operator: [FINISH]```"""
