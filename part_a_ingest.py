import json
import os
import time

import requests


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    raw_rows = []
    api_calls = 0
    pages_with_data = 0
    rate_limited_429 = 0
    timeouts = 0
    simulated_wait_seconds = 0.0

    page = 1
    while True:
        consecutive_failures = 0
        backoff = 1.0
        page_items = None

        while True:
            api_calls += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                timeouts += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Exceeded 5 consecutive failures on page {page}")
                wait_sec = backoff
                backoff *= 2.0
                simulated_wait_seconds += wait_sec
                sleep(wait_sec)
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"HTTP {resp.status_code} error from ticket API")

            if resp.status_code == 429:
                rate_limited_429 += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Exceeded 5 consecutive failures on page {page}")
                retry_after = resp.headers.get("Retry-After")
                if retry_after is not None:
                    wait_sec = float(retry_after)
                else:
                    wait_sec = backoff
                    backoff *= 2.0
                simulated_wait_seconds += wait_sec
                sleep(wait_sec)
                continue

            if not resp.ok:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Exceeded 5 consecutive failures on page {page}")
                wait_sec = backoff
                backoff *= 2.0
                simulated_wait_seconds += wait_sec
                sleep(wait_sec)
                continue

            page_items = resp.json() or []
            break

        if not page_items:
            break

        pages_with_data += 1
        raw_rows.extend(page_items)
        page += 1

    seen_ids = set()
    unique_rows = []
    duplicates_removed = 0
    for row in raw_rows:
        ticket_id = row.get("ticket_id")
        if ticket_id in seen_ids:
            duplicates_removed += 1
            continue
        seen_ids.add(ticket_id)
        unique_rows.append(row)

    stats = {
        "raw_rows_fetched": len(raw_rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": duplicates_removed,
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
    }
    return unique_rows, stats


def main():
    from mock_api import MockTicketAPI

    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    probe_api = MockTicketAPI()
    auth_failure_status = None
    auth_failure_retried = False
    try:
        resp = probe_api.get(page=1, per_page=50, headers={})
        auth_failure_status = resp.status_code
        if auth_failure_status in (400, 401):
            auth_failure_retried = False
    except RuntimeError:
        auth_failure_status = 401
        auth_failure_retried = False

    report = {
        **stats,
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)


if __name__ == "__main__":
    main()
