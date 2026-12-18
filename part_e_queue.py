import csv
import json
import os

import pandas as pd


URG_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    extraction = pd.read_csv(
        "outputs/extraction_results.csv",
        dtype=str,
        keep_default_na=False,
    )
    accepted = extraction[
        extraction["status"] == "accepted"
    ].copy()
    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        dtype=str,
        keep_default_na=False,
    )[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv(
        "outputs/churn_scores.csv",
        dtype=str,
        keep_default_na=False,
    )
    scores["churn_probability"] = pd.to_numeric(
        scores["churn_probability"],
        errors="coerce",
    )
    features = pd.read_csv(
        "outputs/subscriber_features.csv",
        dtype=str,
        keep_default_na=False,
    )[["subscriber_id", "churned"]]
    features["churned"] = (
        pd.to_numeric(features["churned"], errors="coerce")
        .fillna(0)
        .astype(int)
    )

    merged = (
        accepted.merge(tickets, on="ticket_id", how="inner")
        .merge(scores, on="subscriber_id", how="inner")
    )
    urgency_queue = (
        merged.sort_values(
            by=["urgency", "created_at", "ticket_id"],
            key=lambda series: (
                series.map(URG_ORDER)
                if series.name == "urgency"
                else series
            ),
            ascending=[True, True, True],
        )
        .head(25)
        .reset_index(drop=True)
    )
    risk_queue = (
        merged.sort_values(
            by=[
                "urgency",
                "risk_band",
                "created_at",
                "ticket_id",
            ],
            key=lambda series: (
                series.map(URG_ORDER)
                if series.name == "urgency"
                else (
                    series.map(BAND_ORDER)
                    if series.name == "risk_band"
                    else series
                )
            ),
            ascending=[True, True, True, True],
        )
        .head(25)
        .reset_index(drop=True)
    )

    columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]
    risk_queue[columns].to_csv(
        "outputs/priority_queue.csv",
        index=False,
    )

    churn_map = dict(
        zip(features["subscriber_id"], features["churned"])
    )
    base_rate = float(features["churned"].mean())
    urgency_subscribers = set(urgency_queue["subscriber_id"])
    risk_subscribers = set(risk_queue["subscriber_id"])
    urgency_rate = (
        float(
            sum(
                churn_map.get(subscriber_id, 0)
                for subscriber_id in urgency_subscribers
            )
            / len(urgency_subscribers)
        )
        if urgency_subscribers
        else 0.0
    )
    risk_rate = (
        float(
            sum(
                churn_map.get(subscriber_id, 0)
                for subscriber_id in risk_subscribers
            )
            / len(risk_subscribers)
        )
        if risk_subscribers
        else 0.0
    )
    lift = (
        float(risk_rate / base_rate)
        if base_rate > 0
        else 0.0
    )
    low_count = int(
        (urgency_queue["risk_band"] == "Low").sum()
    )

    with open(
        "outputs/churn_scores_summary.json",
        encoding="utf-8",
    ) as summary_file:
        summary = json.load(summary_file)
    with open(
        "outputs/queue_evaluation.json",
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            {
                "threshold": summary.get("threshold", 0.30),
                "base_churn_rate": round(base_rate, 4),
                "urgency_only_distinct_subscribers": len(
                    urgency_subscribers
                ),
                "urgency_only_churn_rate": round(
                    urgency_rate,
                    4,
                ),
                "risk_aware_distinct_subscribers": len(
                    risk_subscribers
                ),
                "risk_aware_churn_rate": round(
                    risk_rate,
                    4,
                ),
                "risk_aware_lift": round(lift, 2),
                "urgency_only_low_band_tickets": low_count,
            },
            output_file,
            indent=2,
        )


if __name__ == "__main__":
    main()
