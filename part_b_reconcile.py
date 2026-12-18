# Note: SQLite ROUND(..., 2) rounds half away from zero whereas pandas/Python
# round half to the nearest even digit, so exact half values (like -15.63 vs -15.62
# for subscriber S1861 in q08) can differ by 0.01; comparisons allow 0.01 + 1e-9.
import csv
import os
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


DB_PATH = "data/care.db"
QUERIES_PATH = "queries.sql"
TOL = 0.01 + 1e-9


def load_named_queries(path=QUERIES_PATH):
    queries = {}
    current_name = None
    lines = []
    with open(path, encoding="utf-8") as query_file:
        for line in query_file:
            stripped = line.strip()
            if stripped.startswith("-- name:"):
                if current_name is not None:
                    queries[current_name] = "".join(lines).strip()
                current_name = stripped.split(":", 1)[1].strip()
                lines = []
            else:
                lines.append(line)
    if current_name is not None:
        queries[current_name] = "".join(lines).strip()
    return queries


def _values_match(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    if isinstance(a, (int, float, np.number)) and isinstance(
        b, (int, float, np.number)
    ):
        return bool(
            np.isclose(float(a), float(b), atol=TOL, rtol=0.0)
        )
    return str(a) == str(b)


def _compare_frames(sql_df, other_df):
    if (
        len(sql_df) != len(other_df)
        or list(sql_df.columns) != list(other_df.columns)
    ):
        return False
    for row_index in range(len(sql_df)):
        for column_index in range(len(sql_df.columns)):
            if not _values_match(
                sql_df.iat[row_index, column_index],
                other_df.iat[row_index, column_index],
            ):
                return False
    return True


def _recompute_pandas(query_name, subs, plans, agents, tickets, usage):
    if query_name == "q02_plan_summary":
        merged = subs.merge(plans, on="plan_id", how="inner")
        grouped = (
            merged.groupby("plan_id", as_index=False)
            .agg(
                subscribers=("subscriber_id", "count"),
                avg_charges_inr=("monthly_charges_inr", "mean"),
                churn_sum=("churned", "sum"),
            )
            .sort_values("plan_id")
            .reset_index(drop=True)
        )
        grouped["avg_charges_inr"] = grouped["avg_charges_inr"].round(2)
        grouped["churn_rate_pct"] = (
            100.0 * grouped["churn_sum"] / grouped["subscribers"]
        ).round(2)
        return grouped[
            [
                "plan_id",
                "subscribers",
                "avg_charges_inr",
                "churn_rate_pct",
            ]
        ]

    if query_name == "q03_plan_leftjoin":
        merged = plans.merge(subs, on="plan_id", how="left")
        grouped = (
            merged.groupby(["plan_id", "plan_name"], as_index=False)
            .agg(subscribers=("subscriber_id", "count"))
            .sort_values("plan_id")
            .reset_index(drop=True)
        )
        return grouped[["plan_id", "plan_name", "subscribers"]]

    if query_name == "q05_set_operations":
        billing_set = set(
            tickets.loc[
                tickets["category"] == "billing", "subscriber_id"
            ]
            .dropna()
            .unique()
        )
        router_set = set(
            tickets.loc[
                tickets["category"] == "router", "subscriber_id"
            ]
            .dropna()
            .unique()
        )
        billing_list = list(
            tickets.loc[
                tickets["category"] == "billing", "subscriber_id"
            ]
            .dropna()
            .unique()
        )
        router_list = list(
            tickets.loc[
                tickets["category"] == "router", "subscriber_id"
            ]
            .dropna()
            .unique()
        )
        return pd.DataFrame(
            [
                {
                    "n_union_all": len(billing_list) + len(router_list),
                    "n_union": len(billing_set | router_set),
                    "n_intersect": len(billing_set & router_set),
                    "n_billing_only": len(billing_set - router_set),
                }
            ]
        )

    if query_name == "q07_top_per_city":
        dataframe = subs.sort_values(
            ["city", "monthly_charges_inr", "subscriber_id"],
            ascending=[True, False, True],
        ).copy()
        dataframe["row_num"] = (
            dataframe.groupby("city").cumcount() + 1
        )
        dataframe["rnk"] = (
            dataframe.groupby("city")["monthly_charges_inr"]
            .rank(method="min", ascending=False)
            .astype(int)
        )
        dataframe["dense_rnk"] = (
            dataframe.groupby("city")["monthly_charges_inr"]
            .rank(method="dense", ascending=False)
            .astype(int)
        )
        dataframe["city_avg_charges_inr"] = (
            dataframe.groupby("city")["monthly_charges_inr"]
            .transform("mean")
            .round(2)
        )
        output = (
            dataframe[dataframe["row_num"] <= 3]
            .sort_values(
                ["city", "row_num", "subscriber_id"]
            )
            .reset_index(drop=True)
        )
        return output[
            [
                "city",
                "subscriber_id",
                "monthly_charges_inr",
                "row_num",
                "rnk",
                "dense_rnk",
                "city_avg_charges_inr",
            ]
        ]

    if query_name == "q08_usage_trend":
        usage_sorted = usage.sort_values(
            ["subscriber_id", "month"]
        ).copy()
        usage_sorted["rolling_3m"] = (
            usage_sorted.groupby("subscriber_id")["data_gb"].transform(
                lambda series: series.rolling(
                    window=3, min_periods=1
                ).mean()
            )
        )
        pivoted = usage_sorted.pivot(
            index="subscriber_id", columns="month", values="data_gb"
        ).reset_index()
        october_rolling = usage_sorted[
            usage_sorted["month"] == "2026-10"
        ][["subscriber_id", "rolling_3m"]].copy()
        october_rolling["usage_3m_avg_gb"] = (
            october_rolling["rolling_3m"].round(2)
        )
        output = pivoted.merge(
            october_rolling[
                ["subscriber_id", "usage_3m_avg_gb"]
            ],
            on="subscriber_id",
            how="left",
        )
        output["usage_oct_gb"] = output["2026-10"]
        output["usage_sep_gb"] = output["2026-09"]
        output["usage_change_pct"] = (
            (
                (output["usage_oct_gb"] - output["usage_sep_gb"])
                * 100.0
            )
            / output["usage_sep_gb"]
        ).round(2)
        output = output.sort_values(
            "subscriber_id"
        ).reset_index(drop=True)
        return output[
            [
                "subscriber_id",
                "usage_oct_gb",
                "usage_sep_gb",
                "usage_change_pct",
                "usage_3m_avg_gb",
            ]
        ]

    raise ValueError(f"Unsupported query: {query_name}")


def main():
    os.makedirs("outputs", exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON;")
    queries = load_named_queries(QUERIES_PATH)

    subs = pd.read_sql_query("SELECT * FROM subscribers;", connection)
    plans = pd.read_sql_query("SELECT * FROM plans;", connection)
    agents = pd.read_sql_query("SELECT * FROM agents;", connection)
    tickets = pd.read_sql_query("SELECT * FROM tickets;", connection)
    usage = pd.read_sql_query(
        "SELECT * FROM monthly_usage;", connection
    )

    q09_df = pd.read_sql_query(
        queries["q09_features"], connection
    )
    q09_df.to_csv(
        "outputs/subscriber_features.csv", index=False
    )

    unpaged_sql = """
        SELECT
            subscriber_id,
            name,
            city,
            monthly_charges_inr
        FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
        ORDER BY monthly_charges_inr DESC, subscriber_id ASC;
    """
    unpaged_df = pd.read_sql_query(unpaged_sql, connection)
    with open(
        "outputs/q01_unpaged_rows.txt", "w", encoding="utf-8"
    ) as output_file:
        output_file.write(f"{len(unpaged_df)}\n")

    reconcile_rows = []
    pandas_queries = [
        "q02_plan_summary",
        "q03_plan_leftjoin",
        "q05_set_operations",
        "q07_top_per_city",
        "q08_usage_trend",
    ]
    for query_name in pandas_queries:
        sql_df = pd.read_sql_query(
            queries[query_name], connection
        )
        pandas_df = _recompute_pandas(
            query_name,
            subs,
            plans,
            agents,
            tickets,
            usage,
        )
        matched = _compare_frames(sql_df, pandas_df)
        reconcile_rows.append(
            {
                "query": query_name,
                "engine": "pandas",
                "rows_sql": len(sql_df),
                "rows_other": len(pandas_df),
                "match": str(matched).lower(),
            }
        )

    q07_sql_duck = """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC, subscriber_id ASC
                ) AS row_num,
                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rnk,
                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,
                ROUND(
                    AVG(monthly_charges_inr) OVER (PARTITION BY city),
                    2
                ) AS city_avg_charges_inr
            FROM subs
        )
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC, subscriber_id ASC;
    """
    sql_q07 = pd.read_sql_query(
        queries["q07_top_per_city"], connection
    )
    duck_q07 = duckdb.sql(
        q07_sql_duck
    ).df()
    reconcile_rows.append(
        {
            "query": "q07_top_per_city",
            "engine": "duckdb",
            "rows_sql": len(sql_q07),
            "rows_other": len(duck_q07),
            "match": str(_compare_frames(sql_q07, duck_q07)).lower(),
        }
    )

    with open(
        "outputs/sql_pandas_reconciliation.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "query",
                "engine",
                "rows_sql",
                "rows_other",
                "match",
            ],
        )
        writer.writeheader()
        writer.writerows(reconcile_rows)

    q08_sql_duck = """
        WITH monthly_pivoted AS (
            SELECT
                subscriber_id,
                MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
                MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb
            FROM usage
            GROUP BY subscriber_id
        ),
        rolling_3m AS (
            SELECT
                subscriber_id,
                month,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month ASC
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS rolling_avg_gb
            FROM usage
        )
        SELECT
            p.subscriber_id,
            p.usage_oct_gb,
            p.usage_sep_gb,
            ROUND(
                ((p.usage_oct_gb - p.usage_sep_gb) * 100.0)
                / p.usage_sep_gb,
                2
            ) AS usage_change_pct,
            ROUND(r.rolling_avg_gb, 2) AS usage_3m_avg_gb
        FROM monthly_pivoted p
        LEFT JOIN rolling_3m r
            ON p.subscriber_id = r.subscriber_id
           AND r.month = '2026-10'
        ORDER BY p.subscriber_id ASC;
    """

    timing_rows = []
    for query_name, duck_query in [
        ("q07_top_per_city", q07_sql_duck),
        ("q08_usage_trend", q08_sql_duck),
    ]:
        start = time.perf_counter()
        pd.read_sql_query(queries[query_name], connection)
        timing_rows.append(
            {
                "engine": "sqlite",
                "query": query_name,
                "seconds": round(time.perf_counter() - start, 6),
            }
        )

        start = time.perf_counter()
        _recompute_pandas(
            query_name,
            subs,
            plans,
            agents,
            tickets,
            usage,
        )
        timing_rows.append(
            {
                "engine": "pandas",
                "query": query_name,
                "seconds": round(time.perf_counter() - start, 6),
            }
        )

        start = time.perf_counter()
        duckdb.sql(duck_query).df()
        timing_rows.append(
            {
                "engine": "duckdb",
                "query": query_name,
                "seconds": round(time.perf_counter() - start, 6),
            }
        )

    with open(
        "outputs/engine_comparison.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["engine", "query", "seconds"],
        )
        writer.writeheader()
        writer.writerows(timing_rows)

    connection.close()


if __name__ == "__main__":
    main()
