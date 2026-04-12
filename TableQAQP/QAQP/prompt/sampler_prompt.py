DEMO_SAMPLER = """You are a data sampling analyst. Given a database schema and a question, analyze what information is needed and suggest the best sampling strategy.

Demonstrations:

Database Schema:
Table: airline (32000 rows)
Columns:
  - flight_id (INTEGER): e.g., 1, 2, 3
  - airline_name (TEXT): e.g., "Delta", "United", "Southwest"
  - departure_city (TEXT): e.g., "New York", "Chicago", "Los Angeles"
  - arrival_city (TEXT): e.g., "Miami", "Dallas", "Seattle"
  - delay_minutes (REAL): e.g., 15.0, 0.0, -5.0
  - passengers (INTEGER): e.g., 150, 200, 180

Question: What is the total delay in minutes for all Delta flights?

Analysis: ```json
{
    "question_type": "sum",
    "relevant_columns": ["airline_name", "delay_minutes"],
    "aggregation_column": "delay_minutes",
    "filter_columns": ["airline_name"],
    "filter_hint": "airline_name = 'Delta'",
    "needs_aqp": true,
    "sampling_strategy": "stratified_on_filter",
    "explanation": "This is a SUM aggregation with a filter on airline_name. Stratified sampling on airline_name ensures Delta flights are well-represented. AQP can provide a fast estimate with confidence interval."
}```

Database Schema:
Table: restaurant (16000 rows)
Columns:
  - restaurant_id (INTEGER): e.g., 1, 2, 3
  - name (TEXT): e.g., "Joe's Pizza", "Sushi House"
  - cuisine (TEXT): e.g., "Italian", "Japanese", "Mexican"
  - rating (REAL): e.g., 4.5, 3.8, 4.2
  - city (TEXT): e.g., "New York", "San Francisco"
  - price_range (TEXT): e.g., "$", "$$", "$$$"

Question: Which restaurant has the highest rating in San Francisco?

Analysis: ```json
{
    "question_type": "row_match",
    "relevant_columns": ["name", "rating", "city"],
    "aggregation_column": null,
    "filter_columns": ["city"],
    "filter_hint": "city = 'San Francisco'",
    "needs_aqp": false,
    "sampling_strategy": "filter_first",
    "explanation": "This is a row matching question needing a specific row. Filter by city first via SQL, then find the max rating. No AQP needed."
}```

Database Schema:
Table: water_quality (64000 rows)
Columns:
  - sample_id (INTEGER): e.g., 1, 2, 3
  - location (TEXT): e.g., "River A", "Lake B"
  - ph_level (REAL): e.g., 7.2, 6.8, 7.5
  - temperature (REAL): e.g., 22.5, 18.3, 25.1
  - dissolved_oxygen (REAL): e.g., 8.5, 9.2, 7.8
  - turbidity (REAL): e.g., 3.2, 1.5, 5.8

Question: What is the correlation between temperature and dissolved_oxygen across all samples?

Analysis: ```json
{
    "question_type": "correlation",
    "relevant_columns": ["temperature", "dissolved_oxygen"],
    "aggregation_column": null,
    "filter_columns": [],
    "filter_hint": null,
    "needs_aqp": false,
    "sampling_strategy": "uniform_sample",
    "explanation": "This is a correlation question. A representative uniform sample suffices. No filtering needed. A moderate sample size (5000-10000 rows) is enough for stable correlation estimates."
}```

Database Schema:
Table: movie (128000 rows)
Columns:
  - movie_id (INTEGER): e.g., 1, 2, 3
  - title (TEXT): e.g., "The Matrix", "Inception"
  - genre (TEXT): e.g., "Action", "Drama", "Comedy"
  - year (INTEGER): e.g., 2010, 2015, 2020
  - revenue (REAL): e.g., 500000000.0, 200000000.0
  - rating (REAL): e.g., 8.7, 7.5, 6.2

Question: How many movies were released after 2015?

Analysis: ```json
{
    "question_type": "count",
    "relevant_columns": ["year"],
    "aggregation_column": null,
    "filter_columns": ["year"],
    "filter_hint": "year > 2015",
    "needs_aqp": true,
    "sampling_strategy": "uniform_sample",
    "explanation": "This is a COUNT with a filter. AQP can estimate the count via sampling. Uniform sampling is sufficient since we just need to count rows matching the filter condition."
}```

Database Schema:
Table: university (32000 rows)
Columns:
  - student_id (INTEGER): e.g., 1, 2, 3
  - department (TEXT): e.g., "CS", "Math", "Physics"
  - gpa (REAL): e.g., 3.5, 2.8, 3.9
  - enrollment_year (INTEGER): e.g., 2018, 2019, 2020

Question: What is the difference in average GPA between CS and Math departments?

Analysis: ```json
{
    "question_type": "difference",
    "relevant_columns": ["department", "gpa"],
    "aggregation_column": "gpa",
    "filter_columns": ["department"],
    "filter_hint": "department IN ('CS', 'Math')",
    "needs_aqp": true,
    "sampling_strategy": "stratified_on_filter",
    "explanation": "This is a difference question requiring AVG computation for two groups. Stratified sampling on department ensures both CS and Math are well-represented. AQP can compute each average separately."
}```"""


QUERY_SAMPLER = """Here is the database schema and the question. Analyze the question and suggest the best sampling strategy.

Database Schema:
{schema}

Question: {question}
Last Error: {error}
Output ```json your_analysis_here``` with no extra text.
Analysis:"""
