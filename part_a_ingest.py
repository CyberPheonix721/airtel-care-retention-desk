"""Part A, Task 2: fetch every ticket from the paginated, rate-limited ticket service.

Run from the repository root:  python part_a_ingest.py
Writes outputs/ingest_report.json.
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5   # give up on a page after this many failures in a row
REPORT_PATH = "outputs/ingest_report.json"


class APIError(RuntimeError):
    """A RuntimeError that also remembers the HTTP status code (400 or 401)."""

    def __init__(self, status_code):
        super().__init__("ticket API returned HTTP %d" % status_code)
        self.status_code = status_code


def auth_headers():
    """Build the Authorization header. The token is read from the environment and never printed."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def get_page(api, page, per_page, headers):
    """Make ONE call. Return the response for 200 or 429; raise APIError for 400/401 (never retried)."""
    response = api.get(page=page, per_page=per_page, headers=headers)
    if response.status_code in (400, 401):
        raise APIError(response.status_code)
    if response.status_code not in (200, 429):
        raise RuntimeError("unexpected HTTP status %d" % response.status_code)
    return response


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch pages 1, 2, 3, ... until the first empty page. Returns (rows, stats).

    Retry rules: on 429 wait Retry-After seconds if the header is present, otherwise 1, 2, 4, ...;
    on a Timeout wait 1, 2, 4, ...; after 5 consecutive failures on one page raise an error.
    Every wait goes through `sleep`, so a batch run can pass `lambda s: None`.
    """
    headers = auth_headers()
    rows = []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "simulated_wait_seconds": 0, "waits": []}
    page = 1
    failures = 0                      # consecutive failures on the current page

    while True:
        stats["api_calls"] += 1
        try:
            response = get_page(api, page, per_page, headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            wait = 2 ** (failures - 1)                     # 1, 2, 4, ...
        else:
            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                retry_after = response.headers.get("Retry-After")   # exact key: the mock uses a plain dict
                wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
            else:                                          # 200: a page of tickets (maybe empty)
                failures = 0
                batch = response.json()
                if not batch:                              # first empty page: we are done
                    break
                rows.extend(batch)
                stats["pages_with_data"] += 1
                page += 1
                continue

        if failures >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError("page %d failed %d times in a row" % (page, failures))
        stats["waits"].append(wait)
        stats["simulated_wait_seconds"] += wait
        sleep(wait)

    return rows, stats


def drop_duplicate_tickets(rows):
    """Keep the first row for every ticket_id (pages 8+ repeat 12 tickets)."""
    seen, unique = set(), []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)
    return unique


def check_auth_failure():
    """Call a fresh API once WITHOUT the header and report what our error handling saw."""
    api = MockTicketAPI()
    try:
        get_page(api, page=1, per_page=50, headers={})
    except APIError as err:
        return err.status_code, api.calls > 1         # retried only if more than one call was made
    return None, api.calls > 1


def main():
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    unique = drop_duplicate_tickets(rows)
    status, retried = check_auth_failure()
    wait = stats["simulated_wait_seconds"]
    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": int(wait) if wait == int(wait) else wait,
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()