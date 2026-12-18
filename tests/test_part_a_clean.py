import csv

import pandas as pd

from part_a_clean import (
    audit_subscribers,
    clean_subscribers_df,
    run_imputation_experiment,
)


def subscriber(row=None):
    record = {
        "subscriber_id": "S001",
        "name": "  jane   doe ",
        "phone": "(555) 123-4567",
        "city": " new   york ",
        "plan_id": "P01",
        "contract": "mnth to month",
        "tenure_months": "12",
        "monthly_charges_inr": "499",
        "support_calls_30d": "2",
        "autopay": "Yes",
        "signup_date": "2024-01-15",
        "cancellation_reason": "",
        "retention_offer_declined": "0",
        "churned": "0",
        "last_updated": "2024-01-01",
        "total_billed_inr": "5988",
    }
    if row:
        record.update(row)
    return record


def test_clean_subscribers_normalizes_deduplicates_and_imputes():
    plans = pd.DataFrame({"plan_id": ["P01", "P02"]})
    raw = pd.DataFrame(
        [
            subscriber(),
            subscriber(
                {
                    "subscriber_id": "S001",
                    "last_updated": "2024-02-01",
                    "name": "Jane Doe",
                    "tenure_months": "NA",
                    "monthly_charges_inr": "0",
                    "support_calls_30d": "99",
                }
            ),
            subscriber({"subscriber_id": "S002", "plan_id": "P99"}),
        ]
    )

    clean, rejected, log = clean_subscribers_df(raw, plans)

    assert clean["subscriber_id"].tolist() == ["S001"]
    assert clean.loc[0, "name"] == "Jane Doe"
    assert clean.loc[0, "phone"] == "5551234567"
    assert clean.loc[0, "city"] == "New York"
    assert clean.loc[0, "contract"] == "month-to-month"
    assert bool(clean.loc[0, "tenure_months_imputed"])
    assert bool(clean.loc[0, "monthly_charges_inr_imputed"])
    assert bool(clean.loc[0, "support_calls_30d_imputed"])
    assert rejected == [
        {"entity": "subscriber", "record_id": "S002", "reason": "unknown_plan_id"}
    ]
    assert log["stale_key_duplicates_dropped"] == 1
    assert log["rejected_subscribers"] == 1


def test_audit_subscribers_writes_expected_checks(tmp_path):
    plans = pd.DataFrame({"plan_id": ["P01"]})
    raw = pd.DataFrame([subscriber({"total_billed_inr": "1"})])
    output = tmp_path / "audit.csv"

    checks = audit_subscribers(raw, plans, output)

    assert checks["billing_total_mismatch"] == 1
    with output.open(newline="", encoding="utf-8") as report:
        rows = list(csv.DictReader(report))
    assert rows[0] == {"check": "rows", "value": "1"}


def test_imputation_experiment_returns_three_strategies(tmp_path):
    records = []
    for index in range(220):
        record = subscriber(
            {
                "subscriber_id": f"S{index:03d}",
                "plan_id": "P01" if index % 2 == 0 else "P02",
                "monthly_charges_inr": 300 + (index % 10),
            }
        )
        records.append(record)
    raw = pd.DataFrame(records)
    clean = pd.DataFrame(
        [
            {
                "subscriber_id": record["subscriber_id"],
                "plan_id": record["plan_id"],
                "monthly_charges_inr": float(record["monthly_charges_inr"]),
            }
            for record in records
        ]
    )

    results = run_imputation_experiment(
        raw, clean, tmp_path / "imputation.csv"
    )

    assert [row["strategy"] for row in results] == [
        "global_mean",
        "global_median",
        "plan_median",
    ]
