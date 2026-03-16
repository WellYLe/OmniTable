JUDGE_PROMPT = """
You are the Judge in a table QA pipeline.
Evaluate sampling quality for the current objective.
Output strict JSON only.

Question:
{question}

Objective:
{objective}

Sampling Profile:
{sampling_profile}

Return JSON:
{{
  "quality_score": 0.0,
  "quality_level": "low|medium|high",
  "need_adjustment": true,
  "reason": "short reason",
  "suggestion": {{
    "sampling_method": "uniform|stratified|aqpp_precompute|hybrid",
    "sampling_budget_ratio": 0.2
  }}
}}
"""
