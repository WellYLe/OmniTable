"""Self-contained, environment-driven OmniTable configuration."""

import os

# Credentials are intentionally never stored in the repository. The standard
# OPENAI_API_KEY is preferred; OMNITABLE_KEY_FILE is retained
# only as an explicit opt-in for a key file managed outside the repository.
KEY_FILE = os.getenv("OMNITABLE_KEY_FILE")
LLM_NAME = os.getenv("OMNITABLE_LLM_NAME", "deepseek-chat")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")

LLM_HYPER_PARAMS = {
    "temperature": float(os.getenv("OMNITABLE_TEMPERATURE", "0.0")),
}

MAX_INPUT_LIMIT = int(os.getenv("OMNITABLE_MAX_INPUT_TOKENS", "128000"))
MAX_OUTPUT_LIMIT = int(os.getenv("OMNITABLE_MAX_OUTPUT_TOKENS", "4096"))
MAX_ERR_RAISE_CNT = int(os.getenv("OMNITABLE_MAX_ERRORS", "3"))
DEFAULT_ROW_CUT = int(os.getenv("OMNITABLE_DEFAULT_ROW_CUT", "50"))
SELF_CORRECTION = os.getenv("OMNITABLE_SELF_CORRECTION", "1") != "0"
debug = os.getenv("OMNITABLE_DEBUG", "0") == "1"
cut_log = os.getenv("OMNITABLE_CUT_LOG", "1") != "0"
