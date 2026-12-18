import csv
import os

import pandas as pd


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000,
    },
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing_value(val):
    if val is None:
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    return str(val).strip() in MISSING_TOKENS


def safe_int(val):
    if isinstance(val, bool):
        raise ValueError("bool is not a valid integer")
    if isinstance(val, int):
        return val
    string_value = str(val).strip()
    if string_value == "":
        raise ValueError("empty string")
    number = float(string_value)
    if not number.is_integer():
        raise ValueError("non-integer float string")
    return int(number)


def safe_float(val):
    if isinstance(val, bool):
        raise ValueError("bool is not a valid float")
    if isinstance(val, (int, float)):
        float_value = float(val)
        if pd.isna(float_value):
            raise ValueError("NaN float")
        return float_value
    string_value = str(val).strip()
    if string_value == "":
        raise ValueError("empty string")
    float_value = float(string_value)
    if pd.isna(float_value):
        raise ValueError("NaN string")
    return float_value


def validate_record(record, schema=SCHEMA):
    violations = []
    for field, rules in schema.items():
        value = record.get(field)
        required = rules.get("required", False)

        if is_missing_value(value):
            if required:
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        parsed_number = None
        if expected_type == "str":
            if not isinstance(value, str):
                violations.append((field, "type"))
                continue
            string_value = value
        elif expected_type == "int":
            try:
                parsed_number = safe_int(value)
            except (ValueError, TypeError):
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            try:
                parsed_number = safe_float(value)
            except (ValueError, TypeError):
                violations.append((field, "type"))
                continue
        else:
            string_value = value

        if parsed_number is not None:
            if "min" in rules and parsed_number < rules["min"]:
                violations.append((field, "min"))
            if "max" in rules and parsed_number > rules["max"]:
                violations.append((field, "max"))
            if "allowed" in rules and parsed_number not in rules["allowed"]:
                violations.append((field, "allowed"))
        elif "allowed" in rules and string_value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def write_validation_report(
    raw_df, clean_df, output_path="outputs/validation_report.csv"
):
    output_directory = os.path.dirname(output_path)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    rows_out = []
    for stage, dataframe in (("raw", raw_df), ("clean", clean_df)):
        counts = {}
        rows_with_violation = 0
        for _, record in dataframe.iterrows():
            violations = validate_record(record.to_dict(), SCHEMA)
            if violations:
                rows_with_violation += 1
            for field, rule in violations:
                key = (field, rule)
                counts[key] = counts.get(key, 0) + 1

        for (field, rule), count in sorted(counts.items()):
            rows_out.append(
                {
                    "stage": stage,
                    "field": field,
                    "rule": rule,
                    "violations": count,
                }
            )
        rows_out.append(
            {
                "stage": stage,
                "field": "ALL",
                "rule": "rows_with_any_violation",
                "violations": rows_with_violation,
            }
        )

    with open(output_path, "w", newline="", encoding="utf-8") as report_file:
        writer = csv.DictWriter(
            report_file, fieldnames=["stage", "field", "rule", "violations"]
        )
        writer.writeheader()
        writer.writerows(rows_out)
