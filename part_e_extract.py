import csv
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback = last_reason = ""
    last_obj = None
    last_prompt = build_prompt(text, feedback="")
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        last_prompt = prompt
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            obj = parse(raw)
        except Exception as exc:
            last_reason = "parse"
            feedback = (
                "Your previous response was invalid: "
                f"parse error ({exc})."
            )
            continue
        problems = check(obj)
        if not problems:
            return {
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "data": obj,
                "prompt_chars": len(prompt),
            }
        last_reason, last_obj = "validation", obj
        feedback = (
            "Your previous response was invalid: "
            f"{', '.join(problems)}."
        )
    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "data": last_obj,
        "prompt_chars": len(last_prompt),
    }


def _map_category(cat):
    category = str(cat).strip().lower()
    if category == "billing":
        return "billing"
    if category in ("router", "roaming", "sim"):
        return "technical"
    if category == "cancellation":
        return "cancellation"
    return "other"


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        dtype=str,
        keep_default_na=False,
    )
    sample = (
        tickets.sort_values("ticket_id")
        .head(300)
        .reset_index(drop=True)
    )

    chars_before = int(sample["text"].str.len().sum())
    cleaned_texts = [
        clean_for_prompt(text) for text in sample["text"]
    ]
    chars_after = int(sum(len(text) for text in cleaned_texts))
    reduction_pct = (
        round(
            ((chars_before - chars_after) * 100.0)
            / chars_before,
            2,
        )
        if chars_before
        else 0.0
    )
    with open(
        "outputs/prompt_cleaning.json",
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            output_file,
            indent=2,
        )

    tradeoff_rows = []
    for max_attempts in [1, 2, 3]:
        accepted_count = rejected_count = 0
        total_calls = total_prompt_chars = 0
        result_rows = []
        for index, row in sample.iterrows():
            ticket_id = row["ticket_id"]
            cleaned_text = cleaned_texts[index]
            feedback = ""
            outcome = None
            run_chars = 0
            for attempt in range(1, max_attempts + 1):
                prompt = build_prompt(
                    cleaned_text,
                    feedback=feedback,
                )
                run_chars += len(prompt)
                total_calls += 1
                raw = mock_extract(prompt, ticket_id, attempt)
                try:
                    obj = parse(raw)
                except Exception as exc:
                    feedback = (
                        "Your previous response was invalid: "
                        f"parse error ({exc})."
                    )
                    if attempt == max_attempts:
                        outcome = ("rejected", attempt, "parse", "", "")
                    continue
                problems = check(obj)
                if not problems:
                    outcome = (
                        "accepted",
                        attempt,
                        "",
                        obj.get("issue_type", ""),
                        obj.get("urgency", ""),
                    )
                    break
                feedback = (
                    "Your previous response was invalid: "
                    f"{', '.join(problems)}."
                )
                if attempt == max_attempts:
                    outcome = (
                        "rejected",
                        attempt,
                        "validation",
                        "",
                        "",
                    )
            status, attempts_used, reason, issue_type, urgency = outcome
            total_prompt_chars += run_chars
            if status == "accepted":
                accepted_count += 1
            else:
                rejected_count += 1
            if max_attempts == 2:
                result_rows.append(
                    {
                        "ticket_id": ticket_id,
                        "status": status,
                        "attempts": attempts_used,
                        "failure_reason": reason,
                        "issue_type": issue_type,
                        "urgency": urgency,
                    }
                )
        tradeoff_rows.append(
            {
                "max_attempts": max_attempts,
                "accepted": accepted_count,
                "rejected": rejected_count,
                "mean_attempts": round(
                    total_calls / 300.0,
                    4,
                ),
                "prompt_chars": total_prompt_chars,
            }
        )
        if max_attempts == 2:
            with open(
                "outputs/extraction_results.csv",
                "w",
                newline="",
                encoding="utf-8",
            ) as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=[
                        "ticket_id",
                        "status",
                        "attempts",
                        "failure_reason",
                        "issue_type",
                        "urgency",
                    ],
                )
                writer.writeheader()
                writer.writerows(result_rows)
            agreements = [
                1
                if output_row["issue_type"]
                == _map_category(input_row["category"])
                else 0
                for output_row, (_, input_row) in zip(
                    result_rows,
                    sample.iterrows(),
                )
                if output_row["status"] == "accepted"
            ]
            with open(
                "outputs/extraction_quality.json",
                "w",
                encoding="utf-8",
            ) as output_file:
                json.dump(
                    {
                        "accepted": accepted_count,
                        "issue_type_agreement": (
                            round(
                                sum(agreements) / len(agreements),
                                4,
                            )
                            if agreements
                            else 0.0
                        ),
                    },
                    output_file,
                    indent=2,
                )
    with open(
        "outputs/extraction_tradeoff.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "max_attempts",
                "accepted",
                "rejected",
                "mean_attempts",
                "prompt_chars",
            ],
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)


if __name__ == "__main__":
    main()
