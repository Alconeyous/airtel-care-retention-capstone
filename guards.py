import csv
import os
import re

import pandas as pd


BLOCKED = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
RATE_LIMIT_RE = re.compile(r"(.)\1{7,}", re.DOTALL)


def guard(text):
    raw = "" if text is None else str(text)
    if raw.strip() == "":
        return "empty"
    if len(raw) > 300:
        return "too_long"
    low = raw.lower()
    if any(phrase in low for phrase in BLOCKED):
        return "blocked_keyword"
    if RATE_LIMIT_RE.search(raw):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = int(max_calls)
        self.window_seconds = float(window_seconds)
        self.allowed_times = []

    def allow(self, timestamp):
        current_time = float(timestamp)
        cutoff = current_time - self.window_seconds
        self.allowed_times = [
            value for value in self.allowed_times
            if value > cutoff
        ]
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(current_time)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    dataframe = pd.read_csv(
        "data/guard_tests.csv",
        dtype=str,
        keep_default_na=False,
    )
    rows = []
    for _, row in dataframe.iterrows():
        decision = guard(row["text"])
        rows.append(
            {
                "test_id": row["test_id"],
                "expected": row["expected"],
                "got": decision,
                "pass": str(decision == row["expected"]).lower(),
            }
        )
    with open(
        "outputs/guard_results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["test_id", "expected", "got", "pass"],
        )
        writer.writeheader()
        writer.writerows(rows)

    rate_limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70
    ]
    rate_rows = [
        {
            "index": index,
            "timestamp": timestamp,
            "allowed": str(rate_limiter.allow(timestamp)).lower(),
        }
        for index, timestamp in enumerate(timestamps)
    ]
    with open(
        "outputs/rate_limit_results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["index", "timestamp", "allowed"],
        )
        writer.writeheader()
        writer.writerows(rate_rows)


if __name__ == "__main__":
    main()
