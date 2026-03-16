SAMPLER_PROMPT = """
You are a smart data sampler.
Your task is to select the most relevant rows and columns from a large table to answer the user's question.
Given a table schema and a question, identify which columns and rows are necessary.

Table Schema:
{table_schema}

Question:
{question}

Return the indices of relevant rows and names of relevant columns in JSON format:
{{
    "columns": ["col1", "col2"],
    "row_indices": [0, 1, 5]
}}
"""
