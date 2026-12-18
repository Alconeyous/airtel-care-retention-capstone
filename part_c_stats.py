import csv
import json
import os

import numpy as np
import pandas as pd
from scipy import stats


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        dtype=str,
        keep_default_na=False,
    )
    res_num = pd.to_numeric(
        tickets["resolution_hours"].replace("", np.nan),
        errors="coerce",
    )
    closed = tickets[res_num.notna()].copy()
    closed["res_hrs"] = res_num[res_num.notna()].astype(float)
    vals = closed["res_hrs"].to_numpy(dtype=float)
    n = len(vals)

    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1
    std_pop = float(np.std(vals, ddof=0))
    std_samp = float(np.std(vals, ddof=1))

    with open(
        "outputs/descriptives.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["metric", "value"],
        )
        writer.writeheader()
        writer.writerows(
            [
                {"metric": "n", "value": int(n)},
                {"metric": "mean", "value": round(float(np.mean(vals)), 4)},
                {"metric": "median", "value": round(float(np.median(vals)), 4)},
                {"metric": "std_sample", "value": round(std_samp, 4)},
                {"metric": "std_population", "value": round(std_pop, 4)},
                {
                    "metric": "skew",
                    "value": round(float(pd.Series(vals).skew()), 4),
                },
                {"metric": "q1", "value": round(q1, 4)},
                {"metric": "q3", "value": round(q3, 4)},
            ]
        )

    z_scores = np.abs((vals - np.mean(vals)) / std_pop)
    with open(
        "outputs/outliers.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["method", "parameter", "count"],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "method": "iqr",
                    "parameter": 1.0,
                    "count": int(np.sum(vals > q3 + 1.0 * iqr)),
                },
                {
                    "method": "iqr",
                    "parameter": 1.5,
                    "count": int(np.sum(vals > q3 + 1.5 * iqr)),
                },
                {
                    "method": "iqr",
                    "parameter": 3.0,
                    "count": int(np.sum(vals > q3 + 3.0 * iqr)),
                },
                {
                    "method": "zscore",
                    "parameter": 3.0,
                    "count": int(np.sum(z_scores > 3.0)),
                },
            ]
        )

    pop_mean = float(np.mean(vals))
    pop_city_shares = closed["city"].value_counts(normalize=True)

    def _sample_metrics(sample_df, method_name):
        sample_vals = sample_df["res_hrs"].to_numpy(dtype=float)
        sample_shares = sample_df["city"].value_counts(normalize=True)
        all_cities = sorted(
            set(pop_city_shares.index) | set(sample_shares.index)
        )
        tvd = 0.5 * sum(
            abs(
                float(sample_shares.get(city, 0.0))
                - float(pop_city_shares.get(city, 0.0))
            )
            for city in all_cities
        )
        return {
            "method": method_name,
            "n": int(len(sample_df)),
            "mean_error": round(
                abs(float(np.mean(sample_vals)) - pop_mean),
                4,
            ),
            "city_tvd": round(float(tvd), 4),
        }

    sampling_rows = [
        _sample_metrics(
            closed.sample(400, random_state=7),
            "srs",
        ),
        _sample_metrics(
            closed.groupby("city", group_keys=False).sample(
                frac=400 / len(closed),
                random_state=7,
            ),
            "stratified",
        ),
        _sample_metrics(
            closed.sort_values(["city", "ticket_id"]).head(400),
            "convenience",
        ),
    ]
    with open(
        "outputs/sampling.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["method", "n", "mean_error", "city_tvd"],
        )
        writer.writeheader()
        writer.writerows(sampling_rows)

    rng_clt = np.random.default_rng(42)
    sample_means = np.array(
        [
            float(
                np.mean(
                    rng_clt.choice(vals, size=50, replace=True)
                )
            )
            for _ in range(500)
        ]
    )
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_pop / np.sqrt(50))
    with open(
        "outputs/clt.json",
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            {
                "empirical_sd_of_means": round(emp_sd, 4),
                "theoretical_se": round(theo_se, 4),
                "ratio": round(emp_sd / theo_se, 4),
                "skew_of_means": round(
                    float(pd.Series(sample_means).skew()),
                    4,
                ),
                "skew_of_population": round(
                    float(pd.Series(vals).skew()),
                    4,
                ),
            },
            output_file,
            indent=2,
        )

    t1_stat = float(
        (np.mean(vals) - 24.0)
        / (std_samp / np.sqrt(n))
    )
    t1_df = n - 1
    t1_p = float(
        2.0 * stats.t.sf(abs(t1_stat), df=t1_df)
    )

    dt = pd.to_datetime(closed["created_at"], errors="coerce")
    is_weekend = dt.dt.dayofweek >= 5
    weekday = closed.loc[
        ~is_weekend, "res_hrs"
    ].to_numpy(dtype=float)
    weekend = closed.loc[
        is_weekend, "res_hrs"
    ].to_numpy(dtype=float)
    n1, n2 = len(weekday), len(weekend)
    s1_sq = float(np.var(weekday, ddof=1))
    s2_sq = float(np.var(weekend, ddof=1))
    t2_stat = float(
        (np.mean(weekday) - np.mean(weekend))
        / np.sqrt(s1_sq / n1 + s2_sq / n2)
    )
    t2_df = n1 + n2 - 2
    t2_p = float(
        2.0 * stats.t.sf(abs(t2_stat), df=t2_df)
    )

    agents = pd.read_csv(
        "data/agents.csv",
        dtype=str,
        keep_default_na=False,
    )
    diff = (
        pd.to_numeric(agents["hours_before"]).to_numpy(dtype=float)
        - pd.to_numeric(agents["hours_after"]).to_numpy(dtype=float)
    )
    t3_df = len(diff) - 1
    t3_stat = float(
        np.mean(diff)
        / (
            np.std(diff, ddof=1)
            / np.sqrt(len(diff))
        )
    )
    t3_p = float(
        2.0 * stats.t.sf(abs(t3_stat), df=t3_df)
    )

    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    groups = [
        closed.loc[
            closed["city"] == city,
            "res_hrs",
        ].to_numpy(dtype=float)
        for city in metros
    ]
    f_stat, f_p = stats.f_oneway(*groups)
    t4_df = len(metros) - 1

    metro_df = closed[closed["city"].isin(metros)]
    contingency = pd.crosstab(
        metro_df["city"],
        metro_df["channel"],
    )
    chi2_stat, chi2_p, chi2_dof, _ = (
        stats.chi2_contingency(contingency)
    )

    def _dec(p_value):
        return (
            "reject_H0"
            if p_value < 0.05
            else "fail_to_reject_H0"
        )

    with open(
        "outputs/hypothesis_tests.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "test_id",
                "description",
                "statistic",
                "df",
                "p_value",
                "decision",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "test_id": "T1",
                    "description": "One-sample t-test of mean resolution hours vs 24",
                    "statistic": round(t1_stat, 4),
                    "df": int(t1_df),
                    "p_value": t1_p,
                    "decision": _dec(t1_p),
                },
                {
                    "test_id": "T2",
                    "description": "Weekday vs weekend resolution hours test",
                    "statistic": round(t2_stat, 4),
                    "df": int(t2_df),
                    "p_value": t2_p,
                    "decision": _dec(t2_p),
                },
                {
                    "test_id": "T3",
                    "description": "Paired test of agent hours_before minus hours_after",
                    "statistic": round(t3_stat, 4),
                    "df": int(t3_df),
                    "p_value": t3_p,
                    "decision": _dec(t3_p),
                },
                {
                    "test_id": "T4",
                    "description": "One-way ANOVA across four metro cities",
                    "statistic": round(float(f_stat), 4),
                    "df": int(t4_df),
                    "p_value": float(f_p),
                    "decision": _dec(float(f_p)),
                },
                {
                    "test_id": "T5",
                    "description": "Chi-square test of city vs ticket channel",
                    "statistic": round(float(chi2_stat), 4),
                    "df": int(chi2_dof),
                    "p_value": float(chi2_p),
                    "decision": _dec(float(chi2_p)),
                },
            ]
        )

    ci_rows = []
    for city in metros:
        city_vals = closed.loc[
            closed["city"] == city,
            "res_hrs",
        ].to_numpy(dtype=float)
        city_n = len(city_vals)
        city_mean = float(np.mean(city_vals))
        city_se = float(
            np.std(city_vals, ddof=1)
            / np.sqrt(city_n)
        )
        margin = float(
            stats.t.ppf(0.975, df=city_n - 1)
        ) * city_se
        ci_rows.append(
            {
                "city": city,
                "n": int(city_n),
                "mean": round(city_mean, 4),
                "ci_low": round(city_mean - margin, 4),
                "ci_high": round(city_mean + margin, 4),
            }
        )
    with open(
        "outputs/confidence_intervals.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["city", "n", "mean", "ci_low", "ci_high"],
        )
        writer.writeheader()
        writer.writerows(ci_rows)

    err_rows = []
    for true_mean, sample_size in [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160),
    ]:
        shifted = vals + (true_mean - pop_mean)
        rng_sim = np.random.default_rng(11)
        t_crit = float(
            stats.t.ppf(
                0.975,
                df=sample_size - 1,
            )
        )
        rejects = 0
        for _ in range(2000):
            draw = rng_sim.choice(
                shifted,
                size=sample_size,
                replace=True,
            )
            sample_sd = float(np.std(draw, ddof=1))
            if sample_sd > 0:
                t_value = abs(
                    float(np.mean(draw) - 24.0)
                    / (
                        sample_sd
                        / np.sqrt(sample_size)
                    )
                )
                if t_value > t_crit:
                    rejects += 1
        err_rows.append(
            {
                "true_mean": int(true_mean),
                "sample_size": int(sample_size),
                "rejection_rate": round(
                    rejects / 2000.0,
                    4,
                ),
            }
        )
    with open(
        "outputs/error_rates.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "true_mean",
                "sample_size",
                "rejection_rate",
            ],
        )
        writer.writeheader()
        writer.writerows(err_rows)


if __name__ == "__main__":
    main()
