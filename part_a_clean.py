import csv
import hashlib
import json
import os
import random
import re

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import write_validation_report


MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing_str(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return True
    return str(val).strip() in MISSING_TOKENS


def clean_whitespace(text):
    return re.sub(r"\s+", " ", str(text).strip())


def audit_subscribers(raw_df, plans_df, output_path="outputs/audit_report.csv"):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    n_rows = len(raw_df)
    exact_dup_rows = int(raw_df.duplicated(keep="first").sum())
    dedup_exact = raw_df.drop_duplicates(keep="first")
    key_dup_after_exact = int(
        dedup_exact.duplicated(subset=["subscriber_id"], keep="first").sum()
    )

    missing_tenure = int(raw_df["tenure_months"].apply(is_missing_str).sum())
    missing_charges = int(raw_df["monthly_charges_inr"].apply(is_missing_str).sum())
    missing_calls = int(raw_df["support_calls_30d"].apply(is_missing_str).sum())
    missing_plan = int(raw_df["plan_id"].apply(is_missing_str).sum())
    contract_distinct_raw = int(raw_df["contract"].nunique(dropna=False))
    city_distinct_raw = int(raw_df["city"].nunique(dropna=False))

    tenure_num = pd.to_numeric(
        raw_df["tenure_months"].where(
            ~raw_df["tenure_months"].apply(is_missing_str), None
        ),
        errors="coerce",
    )
    charges_num = pd.to_numeric(
        raw_df["monthly_charges_inr"].where(
            ~raw_df["monthly_charges_inr"].apply(is_missing_str), None
        ),
        errors="coerce",
    )
    billed_num = pd.to_numeric(
        raw_df["total_billed_inr"].where(
            ~raw_df["total_billed_inr"].apply(is_missing_str), None
        ),
        errors="coerce",
    )

    tenure_out_of_range = int(
        ((tenure_num.notna()) & ((tenure_num < 1) | (tenure_num > 72))).sum()
    )
    charges_not_positive = int(
        ((charges_num.notna()) & (charges_num <= 0)).sum()
    )
    valid_for_billing = (
        tenure_num.notna()
        & (tenure_num >= 1)
        & (tenure_num <= 72)
        & charges_num.notna()
        & (charges_num > 0)
        & billed_num.notna()
    )
    billing_total_mismatch = int(
        (valid_for_billing & (billed_num != (tenure_num * charges_num))).sum()
    )

    signup_non_missing = ~raw_df["signup_date"].apply(is_missing_str)
    parsed_dates = pd.to_datetime(
        raw_df["signup_date"].where(signup_non_missing, None), errors="coerce"
    )
    unparseable_signup_date = int(
        (signup_non_missing & parsed_dates.isna()).sum()
    )

    valid_plans = set(plans_df["plan_id"].astype(str).str.strip())
    unknown_plan_id = int(
        raw_df["plan_id"]
        .apply(
            lambda val: (
                not is_missing_str(val)
                and str(val).strip() not in valid_plans
            )
        )
        .sum()
    )

    checks = [
        ("rows", n_rows),
        ("exact_duplicate_rows", exact_dup_rows),
        ("key_duplicate_rows_after_exact", key_dup_after_exact),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct_raw),
        ("city_distinct_raw", city_distinct_raw),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_total_mismatch),
        ("unparseable_signup_date", unparseable_signup_date),
        ("unknown_plan_id", unknown_plan_id),
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as report_file:
        writer = csv.writer(report_file)
        writer.writerow(["check", "value"])
        writer.writerows(checks)
    return dict(checks)


def _normalize_contract(val):
    contract = clean_whitespace(val).lower().replace(" ", "-")
    contract = re.sub(r"-+", "-", contract)
    if contract == "mnth-to-month":
        contract = "month-to-month"
    return contract


def _normalize_phone(val):
    digits = re.sub(r"\D+", "", str(val))
    return digits[-10:]


def clean_subscribers_df(raw_df, plans_df):
    df = raw_df.copy()
    rejected = []

    for col in df.columns:
        df[col] = df[col].apply(
            lambda val: "" if val is None else clean_whitespace(val)
        )
        if col != "cancellation_reason":
            df[col] = df[col].apply(
                lambda val: None if val in MISSING_TOKENS else val
            )

    df["_orig_order"] = range(len(df))
    df["name"] = df["name"].apply(
        lambda val: val.title() if isinstance(val, str) and val != "" else val
    )
    df["phone"] = df["phone"].apply(
        lambda val: _normalize_phone(val)
        if isinstance(val, str) and val != ""
        else val
    )
    df["contract"] = df["contract"].apply(
        lambda val: _normalize_contract(val)
        if isinstance(val, str) and val != ""
        else val
    )
    df["city"] = df["city"].apply(
        lambda val: val.title() if isinstance(val, str) and val != "" else val
    )

    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = before_exact - len(df)

    before_key = len(df)
    df = df.sort_values(
        by=["last_updated", "_orig_order"],
        ascending=[True, True],
        na_position="first",
    )
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_duplicates_dropped = before_key - len(df)

    valid_plans = set(plans_df["plan_id"].astype(str).str.strip())
    keep_mask = []
    for _, row in df.iterrows():
        plan_id = row["plan_id"]
        subscriber_id = row.get("subscriber_id") or ""
        if plan_id is None or str(plan_id).strip() == "":
            rejected.append(
                {
                    "entity": "subscriber",
                    "record_id": subscriber_id,
                    "reason": "missing_plan_id",
                }
            )
            keep_mask.append(False)
        elif str(plan_id).strip() not in valid_plans:
            rejected.append(
                {
                    "entity": "subscriber",
                    "record_id": subscriber_id,
                    "reason": "unknown_plan_id",
                }
            )
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[pd.Series(keep_mask, index=df.index)].copy()

    tenure_num = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges_num = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    calls_num = pd.to_numeric(df["support_calls_30d"], errors="coerce")

    df["tenure_months_imputed"] = (
        tenure_num.isna() | (tenure_num < 1) | (tenure_num > 72)
    )
    df["monthly_charges_inr_imputed"] = (
        charges_num.isna() | (charges_num <= 0)
    )
    df["support_calls_30d_imputed"] = (
        calls_num.isna() | (calls_num < 0) | (calls_num > 20)
    )

    tenure_valid = tenure_num.where(~df["tenure_months_imputed"], None)
    charges_valid = charges_num.where(~df["monthly_charges_inr_imputed"], None)
    calls_valid = calls_num.where(~df["support_calls_30d_imputed"], None)

    tenure_median = tenure_valid.dropna().median()
    calls_median = calls_valid.dropna().median()
    if pd.isna(tenure_median):
        tenure_median = 1
    if pd.isna(calls_median):
        calls_median = 0
    df["tenure_months"] = (
        tenure_valid.fillna(tenure_median).round().astype(int)
    )
    df["support_calls_30d"] = (
        calls_valid.fillna(calls_median).round().astype(int)
    )

    plan_medians = charges_valid.groupby(df["plan_id"]).transform("median")
    global_charge_median = charges_valid.dropna().median()
    df["monthly_charges_inr"] = (
        charges_valid.fillna(plan_medians).fillna(global_charge_median).fillna(1)
    )

    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    billed_num = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    neither_imputed = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
    )
    df["billing_mismatch"] = (
        neither_imputed
        & billed_num.notna()
        & (
            billed_num
            != (
                df["tenure_months"]
                * df["monthly_charges_inr"]
            )
        )
    )

    df["retention_offer_declined"] = (
        pd.to_numeric(df["retention_offer_declined"], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    df["churned"] = (
        pd.to_numeric(df["churned"], errors="coerce").fillna(0).astype(int)
    )
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    final_cols = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid",
    ]
    clean_df = df[final_cols].copy()
    log_counts = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(len(rejected)),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(
            df["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            df["support_calls_30d_imputed"].sum()
        ),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(
            df["signup_date_invalid"].sum()
        ),
    }
    return clean_df, rejected, log_counts


def run_imputation_experiment(
    raw_df, clean_df, output_path="outputs/imputation_experiment.csv"
):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    raw_by_id = (
        raw_df.drop_duplicates(subset=["subscriber_id"], keep="first")
        .set_index("subscriber_id")
    )
    eligible_ids = []
    for subscriber_id in clean_df["subscriber_id"]:
        if subscriber_id not in raw_by_id.index:
            continue
        raw_val = raw_by_id.loc[subscriber_id, "monthly_charges_inr"]
        if is_missing_str(raw_val):
            continue
        numeric_val = pd.to_numeric(raw_val, errors="coerce")
        if pd.notna(numeric_val) and numeric_val > 0:
            eligible_ids.append(subscriber_id)

    sub = (
        clean_df[clean_df["subscriber_id"].isin(eligible_ids)]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )
    n = len(sub)
    if n < 200:
        raise ValueError("Imputation experiment requires at least 200 eligible rows")

    rng = random.Random(7)
    sample_idx = set(rng.sample(range(n), 200))
    charges = sub["monthly_charges_inr"].astype(float)
    kept_df = sub[[i not in sample_idx for i in range(n)]]

    global_mean_val = float(kept_df["monthly_charges_inr"].mean())
    global_median_val = float(kept_df["monthly_charges_inr"].median())
    plan_medians = kept_df.groupby("plan_id")["monthly_charges_inr"].median()

    errors_mean = []
    errors_median = []
    errors_plan = []
    for i in sorted(sample_idx):
        true_val = float(charges.iloc[i])
        plan_id = sub.loc[i, "plan_id"]
        plan_prediction = float(
            plan_medians.get(plan_id, global_median_val)
        )
        errors_mean.append(abs(true_val - global_mean_val))
        errors_median.append(abs(true_val - global_median_val))
        errors_plan.append(abs(true_val - plan_prediction))

    denominator = len(errors_mean)
    results = [
        {"strategy": "global_mean", "mae_inr": round(sum(errors_mean) / denominator, 4)},
        {"strategy": "global_median", "mae_inr": round(sum(errors_median) / denominator, 4)},
        {"strategy": "plan_median", "mae_inr": round(sum(errors_plan) / denominator, 4)},
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=["strategy", "mae_inr"])
        writer.writeheader()
        writer.writerows(results)
    return results


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def run_pipeline(
    raw_subscribers_path="data/raw_subscribers.csv",
    plans_path="data/plans.csv",
    usage_path="data/monthly_usage.csv",
):
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_subs = pd.read_csv(
        raw_subscribers_path, dtype=str, keep_default_na=False
    )
    plans_df = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    usage_df = pd.read_csv(usage_path, dtype=str, keep_default_na=False)

    audit_subscribers(raw_subs, plans_df, "outputs/audit_report.csv")

    clean_df, rejected, log_counts = clean_subscribers_df(raw_subs, plans_df)
    clean_df.to_csv("data/clean/subscribers.csv", index=False)
    sha256_run1 = _file_sha256("data/clean/subscribers.csv")

    clean_df_2, _, _ = clean_subscribers_df(raw_subs, plans_df)
    clean_df_2.to_csv("data/clean/subscribers.csv", index=False)
    sha256_run2 = _file_sha256("data/clean/subscribers.csv")

    valid_sub_ids = set(clean_df["subscriber_id"])

    api = MockTicketAPI()
    fetched_tickets, _ = fetch_all(
        api, per_page=50, sleep=lambda _: None
    )
    clean_tickets = []
    rejected_tickets = 0
    for ticket in sorted(fetched_tickets, key=lambda val: val["ticket_id"]):
        subscriber_id = ticket.get("subscriber_id", "")
        if subscriber_id not in valid_sub_ids:
            rejected.append(
                {
                    "entity": "ticket",
                    "record_id": ticket["ticket_id"],
                    "reason": "orphan_subscriber",
                }
            )
            rejected_tickets += 1
            continue
        parsed_date = pd.to_datetime(ticket["created_at"], errors="coerce")
        created_at = (
            parsed_date.isoformat()
            if pd.notna(parsed_date)
            else str(ticket["created_at"])
        )
        clean_tickets.append(
            {
                "ticket_id": ticket["ticket_id"],
                "subscriber_id": subscriber_id,
                "created_at": created_at,
                "category": ticket["category"],
                "channel": ticket["channel"],
                "priority": ticket["priority"],
                "city": ticket["city"],
                "agent_id": ticket["agent_id"],
                "resolution_hours": (
                    ""
                    if ticket.get("resolution_hours") is None
                    else ticket.get("resolution_hours")
                ),
                "text": ticket["text"],
            }
        )

    ticket_cols = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text",
    ]
    with open(
        "data/clean/tickets.csv", "w", newline="", encoding="utf-8"
    ) as tickets_file:
        writer = csv.DictWriter(tickets_file, fieldnames=ticket_cols)
        writer.writeheader()
        writer.writerows(clean_tickets)

    kept_usage_rows = []
    rejected_usage_rows = 0
    for _, usage_row in usage_df.iterrows():
        subscriber_id = clean_whitespace(usage_row["subscriber_id"])
        month = clean_whitespace(usage_row["month"])
        if subscriber_id not in valid_sub_ids:
            rejected.append(
                {
                    "entity": "monthly_usage",
                    "record_id": f"{subscriber_id}|{month}",
                    "reason": "orphan_subscriber",
                }
            )
            rejected_usage_rows += 1
        else:
            kept_usage_rows.append(
                {
                    "subscriber_id": subscriber_id,
                    "month": month,
                    "data_gb": clean_whitespace(usage_row["data_gb"]),
                }
            )

    with open(
        "data/clean/monthly_usage.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as usage_file:
        writer = csv.DictWriter(
            usage_file, fieldnames=["subscriber_id", "month", "data_gb"]
        )
        writer.writeheader()
        writer.writerows(kept_usage_rows)

    with open(
        "outputs/rejected_rows.csv", "w", newline="", encoding="utf-8"
    ) as rejected_file:
        writer = csv.DictWriter(
            rejected_file,
            fieldnames=["entity", "record_id", "reason"],
        )
        writer.writeheader()
        writer.writerows(rejected)

    clean_log = {
        **log_counts,
        "subscribers_out": int(len(clean_df)),
        "tickets_out": int(len(clean_tickets)),
        "usage_rows_out": int(len(kept_usage_rows)),
        "rejected_tickets": int(rejected_tickets),
        "rejected_usage_rows": int(rejected_usage_rows),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as log_file:
        json.dump(clean_log, log_file, indent=2)

    write_validation_report(
        raw_subs, clean_df, "outputs/validation_report.csv"
    )
    run_imputation_experiment(
        raw_subs, clean_df, "outputs/imputation_experiment.csv"
    )


if __name__ == "__main__":
    run_pipeline()
