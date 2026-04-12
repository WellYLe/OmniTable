DEMO_REASONER_DB = """You are an agent to plan the reasoning process for answering questions based on a table. The table may be too large to read entirely, so you have access to column statistics and a sample. You must specify which operator to use for each step.

Notes on answer format:
- DataBench answers are always free-form (no multiple-choice).
- The 'Answer Type' field tells you exactly what format to produce in [FINISH]:
  * bool     → output exactly 'True' or 'False' (no quotes, no explanation)
  * number   → output the numeric value only (integer or float, no units, no explanation)
  * list     → output a Python list literal only, e.g. ['a', 'b', 'c']
  * free_form → output the answer string only
- The SQL table name is always 'data' (or the view 'w').
- DataBench is always single-table. Never use JOINs.
- NEVER add explanation text outside the answer value in [FINISH].
- Do NOT use CHOICE-MATCH — there are no choices in DataBench.

Available operators:
- NL2SQL: Generate and execute SQL on the database (table name is 'data' or 'w')
- NL2Code: Generate and execute Python code on a DataFrame
- AQP-SUM / AQP-AVG / AQP-COUNT / AQP-BOOTSTRAP: Approximate query processing
- CORRELATION: Compute Pearson correlation between two numeric columns
- VERIFY: Re-execute with a different method to verify the result
- [FINISH]: End the process and output the final answer

Demonstrations:

Title: ING_social (single-table: data)
Column Stats: author(TEXT, 500 unique), language(TEXT, 10 unique), is_original(BOOL), retweets(INT, min=0, max=9000), favorites(INT, min=0, max=5000)
Sample Rows:
  row 1: author=Lavincompae | language=es | is_original=False | retweets=8900 | favorites=120
  row 2: author=juan prin | language=es | is_original=True | retweets=0 | favorites=5

Question: Is the most favorited author mainly communicating in Spanish?
Choices: (none)
Answer Type: bool
AQP Available: No

Reasoning Plan: ```1. Find the author with the highest total favorites. Operator: NL2SQL
2. Count that author's posts per language and find the majority language. Operator: NL2SQL
3. Compare majority language to 'es'; output exactly 'True' or 'False'. Operator: [FINISH]```

Title: ING_social (single-table: data)
Column Stats: author(TEXT, 500 unique), post_type(TEXT), retweets(INT, min=0, max=9000), content(TEXT)
Sample Rows:
  row 1: author=El Joker | post_type=reply | retweets=0
  row 2: author=Xenia Vil | post_type=original | retweets=12

Question: Who are the authors of the top 3 most retweeted posts?
Choices: (none)
Answer Type: list
AQP Available: No

Reasoning Plan: ```1. Query top 3 rows ordered by retweets DESC, retrieve author column. Operator: NL2SQL
2. Output result as a Python list literal, e.g. ['author1', 'author2', 'author3']. Operator: [FINISH]```

Title: Forbes (single-table: data)
Column Stats: Name(TEXT, 100 unique), Rank(INT, min=1, max=100), Revenue(REAL, min=1.2, max=500.0), Country(TEXT, 20 unique)
Sample Rows:
  row 1: Name=Apple | Rank=1 | Revenue=274.5 | Country=USA
  row 2: Name=Samsung | Rank=2 | Revenue=200.7 | Country=South Korea

Question: What is the revenue of the company ranked 3rd?
Choices: (none)
Answer Type: number
AQP Available: No

Reasoning Plan: ```1. Query the table for the row where Rank=3 and retrieve the Revenue value. Operator: NL2SQL
2. Output the numeric value directly as the final answer. Operator: [FINISH]```

Title: Forbes (single-table: data)
Column Stats: Name(TEXT, 100 unique), Country(TEXT, 20 unique), Revenue(REAL), Employees(INT)
Sample Rows:
  row 1: Name=Apple | Country=USA | Revenue=274.5 | Employees=147000

Question: How many companies are from the USA?
Choices: (none)
Answer Type: number
AQP Available: Yes (target=Revenue, conditions=[Country])

Reasoning Plan: ```1. Count rows where Country='USA'. Operator: NL2SQL
2. Output the count as a number. Operator: [FINISH]```

Title: weather (single-table: data)
Column Stats: city(TEXT, 50 unique), date(TEXT), temperature(REAL, min=-20, max=45), humidity(REAL, min=10, max=100)
Sample Rows:
  row 1: city=London | date=2023-01-01 | temperature=5.2 | humidity=80.0

Question: Is the average temperature in London above 15 degrees?
Choices: (none)
Answer Type: bool
AQP Available: Yes (target=temperature, conditions=[city])

Reasoning Plan: ```1. Compute the average temperature where city='London'. Operator: AQP-AVG
2. Compare the average to 15; output 'True' if above, 'False' otherwise. Operator: [FINISH]```

Title: ecommerce (single-table: data)
Column Stats: product(TEXT, 200 unique), category(TEXT, 10 unique), price(REAL), sold_count(INT)
Sample Rows:
  row 1: product=Widget X | category=Electronics | price=29.99 | sold_count=150

Question: What is the most expensive product?
Choices: (none)
Answer Type: free_form
AQP Available: No

Reasoning Plan: ```1. Query the table for the row with the maximum price, retrieve the product name. Operator: NL2SQL
2. Output the product name as the final answer. Operator: [FINISH]```"""


DEMO_MODIFY_REASONER_DB = """You are an agent to revise the reasoning plan based on execution feedback. DataBench has no multiple-choice options — answers are free-form with specific types (bool, number, list, free_form).

Demonstrations:

Title: ING_social
Question: Is the most favorited author mainly communicating in Spanish?
Answer Type: bool
Choices: (none)
Old Reasoning Plan: ```1. Find author with highest favorites. Operator: NL2SQL
2. Count posts per language. Operator: NL2SQL
3. Compare to 'es', output True/False. Operator: [FINISH]```
Feedback: SQL error — 'favorites' column is actually named 'favourite_count'.
New Reasoning Plan: ```1. Find author with highest total favourite_count. Operator: NL2SQL
2. Count that author's posts per language. Operator: NL2SQL
3. Compare majority language to 'es'; output 'True' or 'False'. Operator: [FINISH]```

Title: Forbes
Question: How many companies have revenue above 100?
Answer Type: number
Choices: (none)
Old Reasoning Plan: ```1. Count rows where Revenue > 100. Operator: AQP-COUNT
2. Output the count. Operator: [FINISH]```
Feedback: AQP artifacts not available. Need different approach.
New Reasoning Plan: ```1. Execute SQL to count rows where Revenue > 100. Operator: NL2SQL
2. Output the count as a number. Operator: [FINISH]```"""
