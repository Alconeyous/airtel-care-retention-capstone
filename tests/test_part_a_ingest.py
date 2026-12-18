import json

import pytest
import requests

from part_a_ingest import fetch_all, main


class FakeResponse:
    def __init__(self, status_code, data=None, headers=None):
        self.status_code = status_code
        self.data = data
        self.headers = headers or {}
        self.ok = 200 <= status_code < 400

    def json(self):
        return self.data


class FakeTicketAPI:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def get(self, page, per_page, headers):
        self.calls.append((page, per_page, headers))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_fetch_all_deduplicates_and_uses_environment_token(monkeypatch):
    monkeypatch.setenv("CARE_API_TOKEN", "test-token")
    api = FakeTicketAPI(
        [
            FakeResponse(200, [{"ticket_id": "a"}, {"ticket_id": "b"}]),
            FakeResponse(200, [{"ticket_id": "b"}, {"ticket_id": "c"}]),
            FakeResponse(200, []),
        ]
    )

    rows, stats = fetch_all(api, per_page=2, sleep=lambda _: None)

    assert [row["ticket_id"] for row in rows] == ["a", "b", "c"]
    assert stats == {
        "raw_rows_fetched": 4,
        "unique_tickets": 3,
        "duplicates_removed": 1,
        "api_calls": 3,
        "pages_with_data": 2,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0.0,
    }
    assert [call[:2] for call in api.calls] == [(1, 2), (2, 2), (3, 2)]
    assert all(call[2] == {"Authorization": "Bearer test-token"} for call in api.calls)


def test_fetch_all_retries_429_and_timeout_with_recorded_waits():
    api = FakeTicketAPI(
        [
            FakeResponse(429, headers={"Retry-After": "2.5"}),
            FakeResponse(200, [{"ticket_id": 1}]),
            requests.Timeout("timed out"),
            FakeResponse(200, []),
        ]
    )
    waits = []

    rows, stats = fetch_all(api, sleep=waits.append)

    assert rows == [{"ticket_id": 1}]
    assert waits == [2.5, 1.0]
    assert stats["api_calls"] == 4
    assert stats["rate_limited_429"] == 1
    assert stats["timeouts"] == 1
    assert stats["simulated_wait_seconds"] == 3.5
    assert [call[0] for call in api.calls] == [1, 1, 2, 2]


@pytest.mark.parametrize("status_code", [400, 401])
def test_fetch_all_does_not_retry_auth_or_client_errors(status_code):
    api = FakeTicketAPI([FakeResponse(status_code)])

    with pytest.raises(RuntimeError, match=f"HTTP {status_code}"):
        fetch_all(api, sleep=lambda _: None)

    assert len(api.calls) == 1


def test_fetch_all_stops_after_five_consecutive_failures():
    api = FakeTicketAPI([requests.Timeout("timed out") for _ in range(5)])
    waits = []

    with pytest.raises(RuntimeError, match="Exceeded 5 consecutive failures on page 1"):
        fetch_all(api, sleep=waits.append)

    assert len(api.calls) == 5
    assert waits == [1.0, 2.0, 4.0, 8.0]


def test_main_writes_ingest_report_and_probes_auth_once(tmp_path, monkeypatch):
    instances = []

    class MockTicketAPI:
        def __init__(self):
            self.calls = []
            instances.append(self)

        def get(self, page, per_page, headers):
            self.calls.append((page, per_page, headers))
            if not headers:
                return FakeResponse(401)
            return FakeResponse(200, [])

    import sys
    import types

    mock_api_module = types.ModuleType("mock_api")
    mock_api_module.MockTicketAPI = MockTicketAPI
    monkeypatch.setitem(sys.modules, "mock_api", mock_api_module)
    monkeypatch.chdir(tmp_path)

    main()

    report = json.loads((tmp_path / "outputs" / "ingest_report.json").read_text())
    assert report["auth_failure_status"] == 401
    assert report["auth_failure_retried"] is False
    assert len(instances[1].calls) == 1
    assert instances[1].calls[0][2] == {}
