class MockTicketAPI:
    """Import-safe fallback mock API used until a challenge fixture is supplied."""

    def __init__(self, pages=None):
        self.pages = pages or []

    def get(self, page, per_page, headers):
        index = page - 1
        if index >= len(self.pages):
            return MockResponse([], 200)
        return MockResponse(self.pages[index], 200)


class MockResponse:
    def __init__(self, data, status_code=200, headers=None):
        self._data = data
        self.status_code = status_code
        self.headers = headers or {}
        self.ok = 200 <= status_code < 400

    def json(self):
        return self._data
