import json


CONTRACT = {
    "reasoning": {"type": "one_sentence_str", "required": True},
    "customer_name": {"type": "nullable_str", "required": True},
    "product": {"type": "nullable_str", "required": True},
    "issue_type": {
        "type": "str",
        "required": True,
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "str",
        "required": True,
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "bool", "required": True},
    "amount_inr": {"type": "nullable_number", "required": True},
}


def clean_for_prompt(text):
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    parts = [
        "Write only valid JSON following this contract",
        json.dumps(CONTRACT, indent=2),
    ]
    if feedback:
        fb = (
            feedback
            if feedback.startswith("Your previous response was invalid:")
            else f"Your previous response was invalid: {feedback}"
        )
        parts.append(fb)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw):
    if not isinstance(raw, str):
        raise ValueError("Response must be a string")
    string_value = raw.strip()
    if string_value.startswith("```"):
        raise ValueError("Code fences are not allowed")
    obj = json.loads(string_value)
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON must be an object")
    return obj


def _is_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def check(result):
    problems = []
    if not isinstance(result, dict):
        return ["result:not_dict"]
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"{key}:missing")
            continue
        val = result[key]
        ctype = spec["type"]
        if ctype == "one_sentence_str":
            if not isinstance(val, str) or not val.strip():
                problems.append(f"{key}:bad_type")
        elif ctype == "nullable_str":
            if val is not None and not isinstance(val, str):
                problems.append(f"{key}:bad_type")
        elif ctype == "bool":
            if not isinstance(val, bool):
                problems.append(f"{key}:bad_type")
        elif ctype == "nullable_number":
            if val is not None and not _is_number(val):
                problems.append(f"{key}:bad_type")
        elif ctype == "str":
            if not isinstance(val, str):
                problems.append(f"{key}:bad_type")
            elif "allowed" in spec and val not in spec["allowed"]:
                problems.append(f"{key}:not_allowed")
    return problems
