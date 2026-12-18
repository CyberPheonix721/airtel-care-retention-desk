"""Part E3: an input guard and a sliding-window rate limiter.

Run from the repository root:  python guards.py
Writes outputs/guard_results.csv and outputs/rate_limit_results.csv.
"""
import os
import re

import pandas as pd

MAX_CHARS = 300
BLOCKED_PHRASES = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEAT_LIMIT = 8                          # the same character 8 or more times in a row
RATE_TIMESTAMPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]


def guard(text):
    """Return the first matching decision: empty, too_long, blocked_keyword, repeated_chars, else allow."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:             # length as typed, before any trimming
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):   # whole phrases, so "ignore" alone is fine
        return "blocked_keyword"
    if re.search(r"(.)\1{%d,}" % (REPEAT_LIMIT - 1), text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow a call at time t when fewer than max_calls ALLOWED calls fall in (t - window_seconds, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []           # denied calls are never stored, so they never count

    def allow(self, timestamp):
        recent = [t for t in self.allowed_times if timestamp - self.window_seconds < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = tests["got"] == tests["expected"]
    tests[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rates = pd.DataFrame([{"index": i, "timestamp": t, "allowed": limiter.allow(t)}
                          for i, t in enumerate(RATE_TIMESTAMPS)])
    rates.to_csv("outputs/rate_limit_results.csv", index=False)
    print(tests[["test_id", "expected", "got", "pass"]].to_string(index=False))
    print(rates.to_string(index=False))


if __name__ == "__main__":
    main()
