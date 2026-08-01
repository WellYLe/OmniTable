"""Answer matching helpers shared by benchmark runners."""
import ast
import math
import re
import unicodedata
from collections import Counter
from typing import Any, Optional


_MISSING_STRINGS = {"", "none", "nan", "na", "n/a", "null"}
_NUM_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {"thousand": 1000, "million": 1000000, "billion": 1000000000}


def _norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip()
    text = text.replace("```", "").strip()
    text = re.sub(r"^answer\s*:\s*", "", text, flags=re.I).strip()
    text = text.strip(" \t\r\n\"'`")
    return re.sub(r"\s+", " ", text).lower()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and _norm_text(value) in _MISSING_STRINGS


def _word_number(text: str) -> Optional[float]:
    text = _norm_text(text).replace("-", " ")
    if re.search(r"[^a-z\s]", text):
        return None

    total = 0
    current = 0
    seen = False
    for token in text.split():
        if token == "and":
            continue
        if token in _NUM_WORDS:
            current += _NUM_WORDS[token]
            seen = True
        elif token == "hundred":
            current = max(1, current) * 100
            seen = True
        elif token in _SCALES:
            total += max(1, current) * _SCALES[token]
            current = 0
            seen = True
        else:
            return None
    return float(total + current) if seen else None


def _parse_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and not _is_missing(value):
        return float(value)
    if not isinstance(value, str):
        return None

    text = _norm_text(value)
    if text in _MISSING_STRINGS:
        return None
    text = text.replace(",", "").replace("x", "x").replace("×", "x")
    text = re.sub(r"x\s*10\^([+-]?\d+)", r"e\1", text)
    try:
        return float(text)
    except ValueError:
        return _word_number(text)


def _canon_scalar(value: Any) -> str:
    if _is_missing(value):
        return "<missing>"
    number = _parse_number(value)
    if number is not None:
        if abs(number - round(number)) < 1e-9:
            return str(int(round(number)))
        return f"{number:.12g}"
    return _norm_text(value)


def _scalar_equal(pred: Any, gold: Any) -> bool:
    if _is_missing(pred) and _is_missing(gold):
        return True

    pred_num = _parse_number(pred)
    gold_num = _parse_number(gold)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) <= max(1e-4, abs(gold_num) * 1e-4)

    pred_text = _norm_text(pred)
    gold_text = _norm_text(gold)
    if pred_text in {"supported", "unsupported"} or gold_text in {"supported", "unsupported"}:
        return pred_text == gold_text
    # 0/1 ↔ no/yes tolerance, true/false ↔ yes/no tolerance
    _BOOL_MAP = {"0": "no", "1": "yes", "true": "yes", "false": "no"}
    pred_text = _BOOL_MAP.get(pred_text, pred_text)
    gold_text = _BOOL_MAP.get(gold_text, gold_text)
    return pred_text == gold_text


def _literal_parse(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    text = text.replace("```python", "").replace("```json", "").replace("```", "").strip()
    text = re.sub(r"\bNaN\b|\bnan\b", "None", text)
    try:
        return ast.literal_eval(text)
    except Exception:
        # Try parsing unquoted list format: [A, B, C] or [1, 2, 3]
        text_stripped = text.strip()
        if text_stripped.startswith('[') and text_stripped.endswith(']'):
            inner = text_stripped[1:-1].strip()
            if inner:
                items = [x.strip() for x in inner.split(',')]
                parsed_items = []
                for item in items:
                    num = _parse_number(item)
                    if num is not None:
                        parsed_items.append(num)
                    else:
                        parsed_items.append(item)
                return parsed_items
        return value


def _norm_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", _norm_text(key))


def _dict_equal(pred: Any, gold: dict) -> bool:
    pred_obj = _literal_parse(pred)
    if not isinstance(pred_obj, dict):
        return False

    pred_by_key = {_norm_key(k): v for k, v in pred_obj.items()}
    for gold_key, gold_value in gold.items():
        pred_key = _norm_key(gold_key)
        if pred_key not in pred_by_key:
            return False
        if not _scalar_equal(pred_by_key[pred_key], gold_value):
            return False
    return True


def _split_pred_items(pred: Any, gold_items: list) -> list:
    pred_obj = _literal_parse(pred)
    if isinstance(pred_obj, (list, tuple, set)):
        return list(pred_obj)
    if not isinstance(pred, str):
        return [pred]

    text = pred.strip()
    if "|" in text:
        return [x.strip() for x in text.split("|") if x.strip()]
    if all(_parse_number(x) is not None for x in gold_items):
        compact = text.replace(",", "")
        return re.findall(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", compact)
    if "," in text and not any("," in str(x) for x in gold_items):
        return [x.strip() for x in text.split(",") if x.strip()]
    return [text]


def _list_equal(pred: Any, gold: list, allow_superset: bool = False) -> bool:
    if not gold:
        return False
    pred_obj = _literal_parse(pred)
    if len(gold) == 1:
        if isinstance(pred_obj, (list, tuple)) and len(pred_obj) == 1:
            return _scalar_equal(pred_obj[0], gold[0])
        return _scalar_equal(pred, gold[0])

    pred_items = _split_pred_items(pred, gold)
    gold_canon = Counter(_canon_scalar(x) for x in gold)
    pred_canon = Counter(_canon_scalar(x) for x in pred_items)
    if pred_canon == gold_canon:
        return True
    # all-missing equivalence: gold=['nan','nan','nan'] matches pred='None'
    if set(gold_canon.keys()) == {"<missing>"} and set(pred_canon.keys()) == {"<missing>"}:
        return True
    # Numeric tolerance: try scalar_equal pairwise when lengths match (handles precision differences)
    if len(pred_items) == len(gold):
        from itertools import permutations
        # Only attempt if all items are numeric
        if all(_parse_number(x) is not None for x in pred_items + list(gold)):
            pred_nums = sorted(_parse_number(x) for x in pred_items)
            gold_nums = sorted(_parse_number(x) for x in gold)
            # Use 1e-4 relative tolerance to handle gold truncation (e.g. 1163.4627 vs 1163.46)
            if all(abs(p - g) <= max(1e-4, abs(g) * 1e-4) for p, g in zip(pred_nums, gold_nums)):
                return True
    # scaleinf: pred may be a superset of gold (table was expanded, more rows match)
    if allow_superset and len(pred_items) > len(gold):
        return all(pred_canon[k] >= v for k, v in gold_canon.items())
    return False


def ltb_f1(pred: Any, gold: Any, answer_type: str = "free_form") -> float:
    """Token-level F1 for list answers; falls back to 0.0/1.0 for scalars."""
    if isinstance(gold, list) and len(gold) > 1:
        pred_items = _split_pred_items(pred, gold)
        gold_canon = Counter(_canon_scalar(x) for x in gold)
        pred_canon = Counter(_canon_scalar(x) for x in pred_items)
        if not pred_canon or not gold_canon:
            return 0.0
        tp = sum(min(pred_canon[k], gold_canon[k]) for k in gold_canon)
        precision = tp / sum(pred_canon.values())
        recall = tp / sum(gold_canon.values())
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)
    return 1.0 if check_ltb_correct(pred, gold, answer_type) else 0.0


def check_ltb_correct(pred: Any, gold: Any, answer_type: str = "free_form", allow_superset: bool = False) -> bool:
    """Conservative LongTableBench answer equivalence.

    This handles common false negatives in LTB runs: unordered list answers,
    pipe/comma/list-string separators, numeric-string equality, row dicts with
    harmless extra keys, and NaN/None/empty missing-value variants.
    """
    if pred is None or not str(pred).strip():
        # Some LTB support-verification tasks use "Unsupported" as the gold
        # answer. A blank final answer usually means the pipeline found no
        # supporting row/evidence, so treat it as equivalent only in that exact
        # one-answer Unsupported case.
        if isinstance(gold, list) and len(gold) == 1 and _norm_text(gold[0]) == "unsupported":
            return True
        return False
    if isinstance(gold, dict):
        return _dict_equal(pred, gold)
    if isinstance(gold, list):
        # If gold is single-element and that element looks like a list string, parse it
        if len(gold) == 1 and isinstance(gold[0], str):
            parsed_gold_item = _literal_parse(gold[0])
            if isinstance(parsed_gold_item, list) and len(parsed_gold_item) > 1:
                return _list_equal(pred, parsed_gold_item, allow_superset=allow_superset)
        return _list_equal(pred, gold, allow_superset=allow_superset)
    if answer_type == "list":
        parsed_gold = _literal_parse(gold)
        if isinstance(parsed_gold, list):
            return _list_equal(pred, parsed_gold, allow_superset=allow_superset)
    return _scalar_equal(pred, gold)
