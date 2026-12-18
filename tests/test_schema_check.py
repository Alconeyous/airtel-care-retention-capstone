import csv

import pandas as pd

from schema_check import SCHEMA, validate_record, write_validation_report


def valid_record():
    return {
        "subscriber_id": "S001",
        "plan_id": "P01",
        "contract": "one-year",
        "tenure_months": 12,
        "monthly_charges_inr": 499.5,
        "support_calls_30d": 2,
        "autopay": "Yes",
    }


def test_validate_record_accepts_integer_and_float_strings_without_mutating():
    record = valid_record()
    record["tenure_months"] = "12.0"
    record["monthly_charges_inr"] = "499.50"
    original = record.copy()

    assert validate_record(record) == []
    assert record == original


def test_validate_record_reports_missing_type_bounds_and_allowed_violations():
    record = valid_record()
    record.update(
        subscriber_id=" NA ",
        plan_id="P99",
        contract="One-Year",
        tenure_months="1.5",
        monthly_charges_inr=3001,
        support_calls_30d=-1,
        autopay="Yes",
    )

    assert validate_record(record) == [
        ("subscriber_id", "required"),
        ("plan_id", "allowed"),
        ("contract", "allowed"),
        ("tenure_months", "type"),
        ("monthly_charges_inr", "max"),
        ("support_calls_30d", "min"),
    ]


def test_validate_record_checks_required_fields_before_other_rules():
    record = valid_record()
    record["tenure_months"] = ""

    assert validate_record(record) == [("tenure_months", "required")]


def test_validation_report_summarizes_raw_and_clean_data(tmp_path):
    invalid_record = valid_record()
    invalid_record["plan_id"] = "P99"
    clean_record = valid_record()
    raw_df = pd.DataFrame([invalid_record, valid_record()])
    clean_df = pd.DataFrame([clean_record])
    output_path = tmp_path / "validation_report.csv"

    write_validation_report(raw_df, clean_df, output_path)

    with output_path.open(newline="", encoding="utf-8") as report_file:
        rows = list(csv.DictReader(report_file))

    assert rows == [
        {"stage": "raw", "field": "plan_id", "rule": "allowed", "violations": "1"},
        {
            "stage": "raw",
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": "1",
        },
        {
            "stage": "clean",
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": "0",
        },
    ]


def test_validate_record_uses_supplied_schema():
    record = {"value": "ok"}
    schema = {"value": SCHEMA["subscriber_id"]}

    assert validate_record(record, schema) == []
