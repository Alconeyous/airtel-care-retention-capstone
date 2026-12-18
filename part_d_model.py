import csv
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEED = 42
NUMS = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATS = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]


def _models():
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3, p=2),
        "knn_k5": KNeighborsClassifier(n_neighbors=5, p=2),
        "knn_k7": KNeighborsClassifier(n_neighbors=7, p=2),
        "knn_k9": KNeighborsClassifier(n_neighbors=9, p=2),
        "knn_k11": KNeighborsClassifier(n_neighbors=11, p=2),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(
            criterion="entropy",
            random_state=SEED,
        ),
        "dt_gini": DecisionTreeClassifier(
            criterion="gini",
            random_state=SEED,
        ),
        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=SEED,
        ),
        "rf_10": RandomForestClassifier(
            n_estimators=10,
            random_state=SEED,
        ),
        "rf_20": RandomForestClassifier(
            n_estimators=20,
            random_state=SEED,
        ),
        "rf_50": RandomForestClassifier(
            n_estimators=50,
            random_state=SEED,
        ),
        "rf_100": RandomForestClassifier(
            n_estimators=100,
            random_state=SEED,
        ),
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=100,
            random_state=SEED,
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5,
            max_depth=3,
            n_estimators=100,
            random_state=SEED,
        ),
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")

    for column in ["tickets_90d", "high_priority_tickets"]:
        df[column] = (
            pd.to_numeric(df[column], errors="coerce")
            .fillna(0.0)
        )
    for column in [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "avg_resolution_hours",
        "usage_change_pct",
        "usage_3m_avg_gb",
        "churned",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    y = df["churned"].astype(int).to_numpy()
    X = pd.get_dummies(
        df[NUMS + CATS],
        columns=CATS,
        drop_first=True,
    ).astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    lazy_pred = np.zeros_like(y_test)
    split_info = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(
            float(accuracy_score(y_test, lazy_pred)),
            4,
        ),
        "lazy_recall": 0.0,
    }

    leak_rows = []
    for column in NUMS + LEAKS:
        if column == "cancellation_reason":
            score = (
                df[column]
                .fillna("")
                .astype(str)
                .apply(
                    lambda value: (
                        1.0 if value.strip() else 0.0
                    )
                )
            )
        else:
            numeric = pd.to_numeric(
                df[column],
                errors="coerce",
            )
            score = numeric.fillna(numeric.median())
        auc = float(
            roc_auc_score(
                y,
                score.to_numpy(dtype=float),
            )
        )
        single_auc = max(auc, 1.0 - auc)
        leak_rows.append(
            {
                "feature": column,
                "single_feature_auc": round(single_auc, 4),
                "flagged": str(single_auc >= 0.90).lower(),
            }
        )
    with open(
        "outputs/leakage_scan.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "feature",
                "single_feature_auc",
                "flagged",
            ],
        )
        writer.writeheader()
        writer.writerows(leak_rows)

    leak_extra = pd.DataFrame(
        {
            "retention_offer_declined": pd.to_numeric(
                df["retention_offer_declined"],
                errors="coerce",
            )
            .fillna(0.0)
            .astype(float),
            "cancellation_reason_present": (
                df["cancellation_reason"]
                .fillna("")
                .astype(str)
                .apply(
                    lambda value: (
                        1.0 if value.strip() else 0.0
                    )
                )
            ),
        }
    )
    X_leak = pd.concat([X, leak_extra], axis=1)
    X_train_leak, X_test_leak, _, _ = train_test_split(
        X_leak,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    leak_comparison = []
    for name, x_train, x_test in [
        ("clean", X_train, X_test),
        ("with_leaks", X_train_leak, X_test_leak),
    ]:
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=SEED,
            ),
        ).fit(x_train, y_train)
        coefficients = np.abs(
            pipeline.named_steps[
                "logisticregression"
            ].coef_[0]
        )
        leak_comparison.append(
            {
                "variant": name,
                "test_auc": round(
                    float(
                        roc_auc_score(
                            y_test,
                            pipeline.predict_proba(x_test)[:, 1],
                        )
                    ),
                    4,
                ),
                "largest_abs_coefficient": round(
                    float(np.max(coefficients)),
                    4,
                ),
                "median_abs_other_coefficients": round(
                    float(
                        np.median(
                            np.sort(coefficients)[:-1]
                        )
                    ),
                    4,
                ),
            }
        )
    with open(
        "outputs/leakage_model_comparison.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "variant",
                "test_auc",
                "largest_abs_coefficient",
                "median_abs_other_coefficients",
            ],
        )
        writer.writeheader()
        writer.writerows(leak_comparison)

    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )
    model_rows = []
    for name, estimator in _models().items():
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            estimator,
        )
        cv = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=skf,
            scoring=[
                "f1",
                "roc_auc",
                "accuracy",
            ],
            return_train_score=True,
        )
        auc_mean = float(
            np.mean(cv["test_roc_auc"])
        )
        auc_std = float(
            np.std(
                cv["test_roc_auc"],
                ddof=1,
            )
        )
        model_rows.append(
            {
                "model": name,
                "cv_f1_mean": round(
                    float(np.mean(cv["test_f1"])),
                    4,
                ),
                "cv_f1_std": round(
                    float(
                        np.std(
                            cv["test_f1"],
                            ddof=1,
                        )
                    ),
                    4,
                ),
                "cv_auc_mean": round(auc_mean, 4),
                "cv_auc_std": round(auc_std, 4),
                "cv_auc_low": round(
                    auc_mean - 2 * auc_std,
                    4,
                ),
                "cv_auc_high": round(
                    auc_mean + 2 * auc_std,
                    4,
                ),
                "cv_accuracy_mean": round(
                    float(
                        np.mean(cv["test_accuracy"])
                    ),
                    4,
                ),
                "train_accuracy_mean": round(
                    float(
                        np.mean(cv["train_accuracy"])
                    ),
                    4,
                ),
                "fit_seconds_mean": round(
                    float(
                        np.mean(cv["fit_time"])
                    ),
                    6,
                ),
            }
        )
    with open(
        "outputs/model_comparison.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "model",
                "cv_f1_mean",
                "cv_f1_std",
                "cv_auc_mean",
                "cv_auc_std",
                "cv_auc_low",
                "cv_auc_high",
                "cv_accuracy_mean",
                "train_accuracy_mean",
                "fit_seconds_mean",
            ],
        )
        writer.writeheader()
        writer.writerows(model_rows)

    prep = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    X_train_scaled = prep.fit_transform(X_train)
    X_test_scaled = prep.transform(X_test)
    X_train_smote, y_train_smote = SMOTE(
        random_state=SEED
    ).fit_resample(
        X_train_scaled,
        y_train,
    )
    split_info["smote_train_rows"] = int(
        len(y_train_smote)
    )
    split_info["smote_train_churners"] = int(
        y_train_smote.sum()
    )
    with open(
        "outputs/split_and_baseline.json",
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            split_info,
            output_file,
            indent=2,
        )

    imbalance_rows = []
    for strategy in [
        "none",
        "class_weight_balanced",
        "smote",
    ]:
        if strategy == "none":
            classifier = LogisticRegression(
                max_iter=1000,
                random_state=SEED,
            ).fit(
                X_train_scaled,
                y_train,
            )
        elif strategy == "class_weight_balanced":
            classifier = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=SEED,
            ).fit(
                X_train_scaled,
                y_train,
            )
        else:
            classifier = LogisticRegression(
                max_iter=1000,
                random_state=SEED,
            ).fit(
                X_train_smote,
                y_train_smote,
            )
        probabilities = classifier.predict_proba(
            X_test_scaled
        )[:, 1]
        predictions = (
            probabilities >= 0.5
        ).astype(int)
        imbalance_rows.append(
            {
                "strategy": strategy,
                "accuracy": round(
                    float(
                        accuracy_score(
                            y_test,
                            predictions,
                        )
                    ),
                    4,
                ),
                "precision": round(
                    float(
                        precision_score(
                            y_test,
                            predictions,
                            zero_division=0,
                        )
                    ),
                    4,
                ),
                "recall": round(
                    float(
                        recall_score(
                            y_test,
                            predictions,
                            zero_division=0,
                        )
                    ),
                    4,
                ),
                "f1": round(
                    float(
                        f1_score(
                            y_test,
                            predictions,
                            zero_division=0,
                        )
                    ),
                    4,
                ),
                "roc_auc": round(
                    float(
                        roc_auc_score(
                            y_test,
                            probabilities,
                        )
                    ),
                    4,
                ),
            }
        )
    with open(
        "outputs/imbalance_comparison.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "strategy",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
            ],
        )
        writer.writeheader()
        writer.writerows(imbalance_rows)

    plain = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=SEED,
        ),
    ).fit(
        X_train,
        y_train,
    )
    test_probabilities = plain.predict_proba(
        X_test
    )[:, 1]
    threshold_rows = []
    best_net_value = -1e18
    best_threshold = 0.30
    best_f1 = -1.0
    best_f1_threshold = 0.30
    net_value_at_f1_optimal = 0.0

    for index in range(13):
        threshold = round(
            0.10 + 0.05 * index,
            2,
        )
        predictions = (
            test_probabilities >= threshold
        ).astype(int)
        true_positives = int(
            np.sum(
                (predictions == 1)
                & (y_test == 1)
            )
        )
        false_positives = int(
            np.sum(
                (predictions == 1)
                & (y_test == 0)
            )
        )
        false_negatives = int(
            np.sum(
                (predictions == 0)
                & (y_test == 1)
            )
        )
        f1 = float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        )
        net_value = float(
            true_positives * 0.35 * 4800.0
            - (true_positives + false_positives)
            * 500.0
        )
        threshold_rows.append(
            {
                "threshold": f"{threshold:.2f}",
                "tp": true_positives,
                "fp": false_positives,
                "fn": false_negatives,
                "precision": round(
                    float(
                        precision_score(
                            y_test,
                            predictions,
                            zero_division=0,
                        )
                    ),
                    4,
                ),
                "recall": round(
                    float(
                        recall_score(
                            y_test,
                            predictions,
                            zero_division=0,
                        )
                    ),
                    4,
                ),
                "f1": round(f1, 4),
                "net_value_inr": round(net_value, 2),
            }
        )
        if net_value > best_net_value:
            best_net_value = net_value
            best_threshold = threshold
        if f1 > best_f1:
            best_f1 = f1
            best_f1_threshold = threshold
            net_value_at_f1_optimal = net_value

    with open(
        "outputs/threshold_table.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "threshold",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "net_value_inr",
            ],
        )
        writer.writeheader()
        writer.writerows(threshold_rows)
    with open(
        "outputs/chosen_threshold.json",
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            {
                "threshold": best_threshold,
                "net_value_inr": round(
                    best_net_value,
                    2,
                ),
                "f1_optimal_threshold": best_f1_threshold,
                "net_value_at_f1_optimal_inr": round(
                    net_value_at_f1_optimal,
                    2,
                ),
            },
            output_file,
            indent=2,
        )

    coefficients = (
        plain.named_steps[
            "logisticregression"
        ].coef_[0]
    )
    with open(
        "outputs/lr_coefficients.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "feature",
                "coefficient",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "feature": feature,
                    "coefficient": round(
                        float(coefficient),
                        4,
                    ),
                }
                for feature, coefficient in zip(
                    X.columns,
                    coefficients,
                )
            ]
        )

    out_of_fold = cross_val_predict(
        clone(plain),
        X,
        y,
        cv=skf,
        method="predict_proba",
    )[:, 1]
    bands = [
        (
            "High"
            if probability >= best_threshold
            else (
                "Medium"
                if probability >= best_threshold / 2.0
                else "Low"
            )
        )
        for probability in out_of_fold
    ]
    pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_probability": np.round(
                out_of_fold,
                4,
            ),
            "risk_band": bands,
        }
    ).to_csv(
        "outputs/churn_scores.csv",
        index=False,
    )
    band_array = np.array(bands)
    with open(
        "outputs/churn_scores_summary.json",
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            {
                "oof_roc_auc": round(
                    float(
                        roc_auc_score(
                            y,
                            out_of_fold,
                        )
                    ),
                    4,
                ),
                "threshold": float(best_threshold),
                "rows_per_band": {
                    band: int(
                        np.sum(
                            band_array == band
                        )
                    )
                    for band in [
                        "High",
                        "Medium",
                        "Low",
                    ]
                },
                "churn_rate_per_band": {
                    band: (
                        round(
                            float(
                                y[
                                    band_array == band
                                ].mean()
                            ),
                            4,
                        )
                        if np.any(
                            band_array == band
                        )
                        else 0.0
                    )
                    for band in [
                        "High",
                        "Medium",
                        "Low",
                    ]
                },
            },
            output_file,
            indent=2,
        )


if __name__ == "__main__":
    main()
