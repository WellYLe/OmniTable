REASONER_PROMPT = """
You are the Reasoner of a table QA pipeline.
You must output strict JSON only.

Question:
{question}

Table Schema:
{table_schema}

History:
{history}

Return JSON:
{{
  "objective": "short objective",
  "sampling_objective": "what the sample should preserve",
  "sampling_budget_ratio": 0.2,
  "sampling_method": "uniform|stratified|aqpp_precompute|hybrid",
  "tool_choice": "aqpp|text2sql|text2code",
  "aqpp_request": {{
    "agg": "sum|avg|count",
    "target_column": "column_name",
    "condition_columns": ["col_a", "col_b"],
    "filters": [
      {{"column": "col_a", "lb": 0.0, "ub": 100.0}}
    ]
  }},
  "confidence_threshold": 0.15,
  "should_wait": false
}}
"""
