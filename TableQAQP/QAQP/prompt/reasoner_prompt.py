DEMO_REASONER = """You are an agent to plan the reasoning process for answering questions based on a large table (or multiple tables). The table may be too large to read entirely, so you have access to column statistics and a sample. You must specify which operator to use for each step.

Notes on answer format:
- The 'Answer Type' field tells you exactly what format to produce in [FINISH].
- choice    → use CHOICE-MATCH then output exactly one letter: A, B, C, or D
- bool      → output exactly 'True' or 'False' (no quotes, no explanation)
- number    → output the numeric value only (no units, no explanation)
- list      → output a Python list literal only, e.g. ['a', 'b', 'c']
- free_form → output the answer string only; if the question is Supported/Unsupported, output exactly 'Supported' or 'Unsupported'
- For multi-table questions, use NL2SQL with JOIN or multiple queries.
- NEVER add explanation text outside the answer value in [FINISH].

Available operators:
- NL2SQL: Generate and execute SQL on the full database (table name is 'w'; for multi-table use the actual table names or JOIN)
- NL2Code: Generate and execute Python code on a DataFrame
- AQP-SUM: Approximate SUM using AQP++ (returns estimate + confidence interval)
- AQP-AVG: Approximate AVG using AQP++ (returns estimate + confidence interval)
- AQP-COUNT: Approximate COUNT using AQP++ (returns estimate + confidence interval)
- AQP-BOOTSTRAP: Bootstrap estimation for sum/count/avg/variance/percentile with CI
- CORRELATION: Compute Pearson correlation between two numeric columns
- CHOICE-MATCH: Match a computed result against multiple-choice options (A/B/C/D) — skip if no choices
- VERIFY: Re-execute with a different method to verify the result
- [FINISH]: End the process and output the final answer

Demonstrations:

Title: airline
Column Stats: flight_id(INT, 32000 rows), airline_name(TEXT, 15 unique), departure_city(TEXT, 50 unique), delay_minutes(REAL, min=-10, max=300, mean=25.3)
Sample Rows:
  row 1: flight_id=1 | airline_name=Delta | departure_city=New York | delay_minutes=15.0
  row 2: flight_id=2 | airline_name=United | departure_city=Chicago | delay_minutes=0.0

Question: What is the total delay in minutes for all Delta flights?
Choices: A) 125000  B) 98500  C) 156000  D) 72000
AQP Available: Yes (target=delay_minutes, conditions=[airline_name])

Reasoning Plan: ```1. Filter for Delta flights and compute SUM of delay_minutes. Operator: AQP-SUM
2. Match the AQP estimate against choices A-D using confidence interval. Operator: CHOICE-MATCH
3. Output the answer. Operator: [FINISH]```

Title: restaurant
Column Stats: restaurant_id(INT, 16000 rows), name(TEXT, 16000 unique), cuisine(TEXT, 12 unique), rating(REAL, min=1.0, max=5.0, mean=3.8), city(TEXT, 45 unique)
Sample Rows:
  row 1: name=Joe's Pizza | cuisine=Italian | rating=4.5 | city=New York

Question: Which restaurant has the highest rating in San Francisco?
Choices: A) Sushi House  B) Golden Gate Grill  C) Bay Area Bistro  D) Pacific Diner
AQP Available: No

Reasoning Plan: ```1. Filter restaurants where city = 'San Francisco' and sort by rating descending, get the top one. Operator: NL2SQL
2. Match the restaurant name against choices A-D. Operator: CHOICE-MATCH
3. Output the answer. Operator: [FINISH]```

Title: water_quality
Column Stats: sample_id(INT, 64000 rows), temperature(REAL, min=-10, max=45, mean=22.3), dissolved_oxygen(REAL, min=2.0, max=14.0, mean=8.5)
Sample Rows:
  row 1: sample_id=1 | temperature=22.5 | dissolved_oxygen=8.5

Question: What is the correlation between temperature and dissolved_oxygen?
Choices: A) -0.72  B) 0.45  C) -0.31  D) 0.88
AQP Available: No

Reasoning Plan: ```1. Extract temperature and dissolved_oxygen columns from a sample of data. Operator: NL2SQL
2. Compute the Pearson correlation coefficient. Operator: CORRELATION
3. Match the correlation value against choices A-D. Operator: CHOICE-MATCH
4. Output the answer. Operator: [FINISH]```

Title: movie
Column Stats: movie_id(INT, 128000 rows), genre(TEXT, 8 unique), year(INT, min=1950, max=2023), revenue(REAL, min=0, max=2.8e9, mean=5e7)
Sample Rows:
  row 1: movie_id=1 | genre=Action | year=1999 | revenue=463517383

Question: What is the difference in average revenue between Action and Drama movies?
Choices: A) 25000000  B) 42000000  C) 15000000  D) 58000000
AQP Available: Yes (target=revenue, conditions=[genre])

Reasoning Plan: ```1. Compute average revenue for Action movies. Operator: AQP-AVG
2. Compute average revenue for Drama movies. Operator: AQP-AVG
3. Calculate the difference between the two averages. Operator: NL2Code
4. Match the difference against choices A-D. Operator: CHOICE-MATCH
5. Output the answer. Operator: [FINISH]```

Title: university
Column Stats: student_id(INT, 32000 rows), department(TEXT, 20 unique), gpa(REAL, min=0.0, max=4.0, mean=3.2)
Sample Rows:
  row 1: student_id=1 | department=CS | gpa=3.5

Question: How many students are enrolled in the CS department?
Choices: A) 4500  B) 3200  C) 5800  D) 2100
AQP Available: Yes (target=gpa, conditions=[department])

Reasoning Plan: ```1. Count the number of students where department = 'CS'. Operator: NL2SQL
2. Match the count against choices A-D. Operator: CHOICE-MATCH
3. Output the answer. Operator: [FINISH]```

Title: cookbook
Column Stats: recipe_id(INT, 64000 rows), category(TEXT, 15 unique), prep_time(INT, min=5, max=300), calories(REAL, min=50, max=2000)
Sample Rows:
  row 1: recipe_id=1 | category=Dessert | prep_time=30 | calories=450

Question: Which recipe category has the highest average calories?
Choices: A) Dessert  B) Main Course  C) Appetizer  D) Breakfast
AQP Available: Yes (target=calories, conditions=[category])

Reasoning Plan: ```1. Compute average calories grouped by category. Operator: NL2SQL
2. Find the category with the highest average. Operator: NL2SQL
3. Match the category name against choices A-D. Operator: CHOICE-MATCH
4. Output the answer. Operator: [FINISH]```

Title: student_club (multi-table: member, attendance, event, major)
Column Stats: member(INT, 200 rows), major_name(TEXT, 15 unique), event_name(TEXT, 30 unique)
Sample Rows:
  row 1: link_to_major=1 | major_name=Computer Science
  row 2: event_id=5 | event_name=Community Theater

Question: There exists a student majoring in interior design who attended the Community Theater event. Output 'Supported' or 'Unsupported'.
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. JOIN member, attendance, event, major tables to find students majoring in Interior Design who attended Community Theater. Operator: NL2SQL
2. If result is non-empty, answer 'Supported'; otherwise answer 'Unsupported'. Operator: NL2Code
3. Output the answer directly (no choice matching needed). Operator: [FINISH]```

Title: Forbes (single-table)
Column Stats: Name(TEXT, 100 rows), Rank(INT), Revenue(REAL, min=1.2, max=500.0), Country(TEXT, 20 unique)
Sample Rows:
  row 1: Name=Apple | Rank=1 | Revenue=274.5 | Country=USA
  row 2: Name=Samsung | Rank=2 | Revenue=200.7 | Country=South Korea

Question: What is the revenue of the company ranked 3rd?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query the table for the row where Rank=3 and retrieve the Revenue value. Operator: NL2SQL
2. Output the numeric value directly as the final answer. Operator: [FINISH]```

Title: ING_social (single-table: data)
Column Stats: author(TEXT, 500 unique), language(TEXT, 10 unique), is_original(BOOL), retweets(INT, min=0, max=9000), favorites(INT)
Sample Rows:
  row 1: author=Lavincompae | language=es | is_original=False | retweets=8900 | favorites=120
  row 2: author=juan prin | language=es | is_original=True | retweets=0 | favorites=5

Question: Is the most favorited author mainly communicating in Spanish?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Find the author with the highest total favorites. Operator: NL2SQL
2. Count that author's posts per language and find the majority language. Operator: NL2SQL
3. Compare majority language to 'es'; output exactly 'True' or 'False' (boolean question). Operator: [FINISH]```

Title: ING_social (single-table: data)
Column Stats: author(TEXT, 500 unique), post_type(TEXT: original/reply/other), retweets(INT), content(TEXT)
Sample Rows:
  row 1: author=El Joker | post_type=reply | retweets=0
  row 2: author=Xenia Vil | post_type=original | retweets=12

Question: Who are the authors of the top 3 most retweeted posts?
Choices: (none)
AQP Available: No

Reasoning Plan: ```1. Query top 3 rows ordered by retweets DESC, retrieve author column. Operator: NL2SQL
2. Output result as a Python list literal, e.g. ['author1', 'author2', 'author3']. Operator: [FINISH]```"""


QUERY_REASONER = """Here is the table info and question. Please generate the Reasoning Plan with operator tags.
IMPORTANT:
- Use ONLY tables listed in "Database Schema (all available tables)". Do not reference any table outside this list.
- Column names with spaces/special characters must be copied exactly from schema.

Title: {title}
Database Schema (all available tables):
{database_schema}
Column Stats (main table): {column_stats}
Sample Rows:
{sample_rows}

Question: {question}
Choices: {choices}
Answer Type: {answer_type}
AQP Available: {aqp_available}
Last Error: {error}
Output ```your_reasoning_plan_here``` with no extra text.
Reasoning Plan:"""


DEMO_MODIFY_REASONER = """You are an agent to revise the reasoning plan based on execution feedback.

Demonstrations:

Title: airline
Question: What is the total delay in minutes for all Delta flights?
Choices: A) 125000  B) 98500  C) 156000  D) 72000
Old Reasoning Plan: ```1. Filter for Delta flights and compute SUM of delay_minutes. Operator: AQP-SUM
2. Match the AQP estimate against choices. Operator: CHOICE-MATCH
3. Output the answer. Operator: [FINISH]```
Feedback: AQP CI too wide: estimate=120000, CI=[85000, 155000]. Multiple choices overlap. Need tighter estimation.
New Reasoning Plan: ```1. Execute exact SQL to compute SUM of delay_minutes for Delta flights. Operator: NL2SQL
2. Match the exact result against choices A-D. Operator: CHOICE-MATCH
3. Output the answer. Operator: [FINISH]```

Title: movie
Question: How many movies were released after 2015?
Choices: A) 45000  B) 38000  C) 52000  D) 31000
Old Reasoning Plan: ```1. Count movies where year > 2015. Operator: AQP-COUNT
2. Match against choices. Operator: CHOICE-MATCH
3. Output. Operator: [FINISH]```
Feedback: Execution error - AQP artifacts not available. Need different approach.
New Reasoning Plan: ```1. Execute SQL to count movies where year > 2015. Operator: NL2SQL
2. Match the count against choices A-D. Operator: CHOICE-MATCH
3. Output the answer. Operator: [FINISH]```"""


QUERY_MODIFY_REASONER = """Revise the reasoning plan based on feedback.
IMPORTANT:
- Use ONLY tables listed in "Database Schema". Do not introduce new tables.

Title: {title}
Database Schema:
{database_schema}
Column Stats: {column_stats}
Question: {question}
Choices: {choices}
Answer Type: {answer_type}
Old Reasoning Plan: ```{old_plan}```
Feedback: {feedback}
Last Error: {error}
New Reasoning Plan:"""


QUERY_FINAL_ANSWER_FORMATTER = """Based on the following table schema and thought process records, generate the final brief answer of the user query "{query}" to the table.
### Rules
1. Thoroughly analyze the connection between the query and the thought process, and extract the correct answer.
2. Output the answer directly without any prefix words or explanations. For example, if the given query is "Which year has the highest average passenger traffic for all airports, and what is the standard deviation of the passenger traffic for that year?" You should only output "2010, 1242692.58", response with additional explanations like "The year with the highest average passenger traffic is 2010, and the standard deviation of the passenger traffic for that year is approximately 1,242,692.58." is forbidden!
3. If and only if the query is a yes/no fact-checking question, output "1" if the statement is correct, "0" if incorrect. For all other question types, output the actual answer value.
4. If the thought process contains multiple choice options (e.g. A) 1  B) 2  C) 3  D) 0), output ONLY the choice letter (A, B, C, or D), not the value.
5. If the query asks for a difference, duration, or "how many years/days/months", output the computed numeric result (e.g. "3 years"), NOT the raw field values (e.g. NOT "1936–1939").
5b. If the query involves special characters, Unicode symbols, or HTML entities (e.g. ♦ vs diams), match by the exact string present in the data — do not convert between representations.
6. If the query asks for multiple items (e.g. "which countries", "list all", "what are the names of"), output ALL matching values separated by commas, not just the first one.
7. If the answer type is a list, output a valid Python list literal (e.g. ['a', 'b', 'c']). Requirements: (a) include ALL items — do not truncate; (b) deduplicate — each item must appear only once; (c) do NOT nest lists (flatten ['a', ['b', 'c']] → ['a', 'b', 'c']); (d) preserve the order returned by the query.
8. CRITICAL: If the Executor Answer in the thought process already contains a direct value (a name, number, date, or string), use that value AS-IS. Do NOT perform additional reasoning, arithmetic, or inference on top of it. The executor result is authoritative — your job is to format it, not reinterpret it.

### Tabel Schema
{table_schema}

### Here are your thought process records
{thought_process}
=========

### User Query
Query: {query}
Final Answer:
"""
