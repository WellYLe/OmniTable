DEMO_JUDGE = """You are a quality judge for data sampling in a Table QA system. Given a question and sampling results, evaluate whether the sample is sufficient to answer the question accurately.

Demonstrations:

Question: What is the total revenue of all Action movies?
Question Type: sum
Sampling Summary:
  - Total rows in original table: 128000
  - Sampled rows: 12800 (10.0%)
  - Relevant columns present: ['genre', 'revenue'] (all found)
  - Column stats for 'revenue': min=1000, max=900000000, mean=50000000, nunique=125000
  - Column stats for 'genre': nunique=8, sample_values=['Action', 'Drama', 'Comedy', 'Horror']
  - AQP artifacts: built (target=revenue, conditions=[genre])
  - Filter coverage: 'Action' found in sample (1580 rows, 12.3%)

Evaluation: ```json
{
    "approved": true,
    "quality_score": 0.92,
    "quality_level": "high",
    "reason": "Adequate sample size (10%), all relevant columns present, filter value well-represented, AQP artifacts ready.",
    "suggestion": null
}```

Question: Which restaurant has the lowest rating in downtown area?
Question Type: row_match
Sampling Summary:
  - Total rows in original table: 16000
  - Sampled rows: 200 (1.25%)
  - Relevant columns present: ['name', 'rating', 'location'] (all found)
  - Column stats for 'rating': min=1.0, max=5.0, mean=3.8
  - Column stats for 'location': nunique=45
  - AQP artifacts: not built
  - Filter coverage: 'downtown' found in sample (8 rows)

Evaluation: ```json
{
    "approved": false,
    "quality_score": 0.35,
    "quality_level": "low",
    "reason": "Only 8 downtown rows is too few for row_match. We need the specific row with lowest rating but likely miss the true minimum with so few samples.",
    "suggestion": {
        "resample_columns": ["location"],
        "increase_budget": true,
        "switch_strategy": "filter_first_then_sample"
    }
}```

Question: What is the average temperature across all monitoring stations?
Question Type: average
Sampling Summary:
  - Total rows in original table: 64000
  - Sampled rows: 6400 (10.0%)
  - Relevant columns present: ['temperature'] (all found)
  - Column stats for 'temperature': min=-10.5, max=45.2, mean=22.3, std=8.5
  - AQP artifacts: built (target=temperature, conditions=[])
  - Filter coverage: no filter needed

Evaluation: ```json
{
    "approved": true,
    "quality_score": 0.95,
    "quality_level": "high",
    "reason": "10% uniform sampling (6400 rows) is excellent for average without filters. AQP artifacts built. Large sample ensures tight CI.",
    "suggestion": null
}```"""


QUERY_JUDGE = """Evaluate whether the sample is sufficient for the question.

Question: {question}
Question Type: {question_type}
Sampling Summary:
{sampling_summary}

Last Error: {error}
Output ```json your_evaluation_here``` with no extra text.
Evaluation:"""


DEMO_EXEC_JUDGE = """You are a quality judge for execution steps in a Table QA system. Evaluate whether an execution step produced reasonable results.

Demonstrations:

Question: How many flights were delayed by more than 30 minutes?
Current Step: Filter rows where delay_minutes > 30
Step Result: DataFrame with 4523 rows, columns: [flight_id, airline_name, delay_minutes]

Evaluation: ```json
{
    "step_ok": true,
    "confidence": 0.9,
    "issue": null,
    "suggestion": null
}```

Question: What is the total revenue of Comedy movies?
Current Step: Compute SUM of revenue via AQP
Step Result: {"estimate": -5000000, "ci_lower": -8000000, "ci_upper": -2000000}

Evaluation: ```json
{
    "step_ok": false,
    "confidence": 0.95,
    "issue": "AQP estimate is negative but revenue values are all positive. Error in AQP computation or data preparation.",
    "suggestion": "Verify target column mapping. Consider falling back to NL2SQL."
}```

Question: List the 3 most common JobLevels.
Current Step: Final answer extraction
Step Result: col : JobLevel
row1 : 1
row2 : 2
row3 : 3

Evaluation: ```json
{
    "step_ok": true,
    "confidence": 0.95,
    "issue": null,
    "suggestion": null
}```"""


QUERY_EXEC_JUDGE = """Evaluate this execution step.

IMPORTANT: Do NOT suggest mapping, converting, or translating raw database values to labels/names that do not exist in the data. If the database stores values as integers (1, 2, 3), those ARE the answer — do not assume they correspond to text labels unless the table schema explicitly contains a mapping column.

Question: {question}
Plan: {plan}
Current Step: {step_description}
Step Result: {step_result}
Previous Context: {previous_context}

Output ```json your_evaluation_here``` with no extra text.
Evaluation:"""
