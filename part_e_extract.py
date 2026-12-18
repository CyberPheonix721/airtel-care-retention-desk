"""Part E1, Tasks 2 and 3: extract ticket fields with the stand-in model, retry with feedback, and measure.

Run from the repository root (after part_a_clean.py):  python part_e_extract.py
Writes, under outputs/: extraction_tradeoff.csv, extraction_results.csv, prompt_cleaning.json,
extraction_quality.json.
"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

TICKETS_PATH = "data/clean/tickets.csv"
OUT_DIR = "outputs"
SAMPLE_ROWS = 300
ATTEMPT_OPTIONS = [1, 2, 3]
RESULTS_MAX_ATTEMPTS = 2
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Call the model up to max_attempts times. Returns a dict with the outcome and what it cost."""
    feedback, prompt_chars, reason = "", 0, None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError:
            reason = "parse"
            feedback = "Your previous response was invalid: it was not a single plain JSON object (no code fence, no prose)."
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                "prompt_chars": prompt_chars}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": prompt_chars}


def load_sample():
    tickets = pd.read_csv(TICKETS_PATH, dtype=str, keep_default_na=False).sort_values("ticket_id")
    return tickets.head(SAMPLE_ROWS).reset_index(drop=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sample = load_sample()
    texts = [clean_for_prompt(t) for t in sample["text"]]

    before = int(sample["text"].str.len().sum())
    after = sum(len(t) for t in texts)
    with open(os.path.join(OUT_DIR, "prompt_cleaning.json"), "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    tradeoff, results_at_2 = [], None
    for max_attempts in ATTEMPT_OPTIONS:
        runs = [extract(tid, text, max_attempts) for tid, text in zip(sample["ticket_id"], texts)]
        accepted = sum(r["status"] == "accepted" for r in runs)
        tradeoff.append({"max_attempts": max_attempts, "accepted": accepted, "rejected": len(runs) - accepted,
                         "mean_attempts": round(sum(r["attempts"] for r in runs) / SAMPLE_ROWS, 4),
                         "prompt_chars": sum(r["prompt_chars"] for r in runs)})
        if max_attempts == RESULTS_MAX_ATTEMPTS:
            results_at_2 = runs
    pd.DataFrame(tradeoff).to_csv(os.path.join(OUT_DIR, "extraction_tradeoff.csv"), index=False)

    rows = []
    for tid, run in zip(sample["ticket_id"], results_at_2):
        res = run["result"] or {}
        rows.append({"ticket_id": tid, "status": run["status"], "attempts": run["attempts"],
                     "failure_reason": run["failure_reason"], "issue_type": res.get("issue_type", ""),
                     "urgency": res.get("urgency", "")})
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(OUT_DIR, "extraction_results.csv"), index=False)

    accepted = results[results["status"] == "accepted"].merge(sample[["ticket_id", "category"]], on="ticket_id")
    agreement = (accepted["issue_type"] == accepted["category"].map(CATEGORY_TO_ISSUE)).mean()
    with open(os.path.join(OUT_DIR, "extraction_quality.json"), "w", encoding="utf-8") as f:
        json.dump({"accepted": len(accepted), "issue_type_agreement": float(agreement)}, f, indent=2)

    print(pd.DataFrame(tradeoff).to_string(index=False))


if __name__ == "__main__":
    main()
