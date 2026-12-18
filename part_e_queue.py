"""Part E5: who should the care team call first? Compare an urgency-only queue with a risk-aware queue.

Run from the repository root (after part_e_extract.py and part_d_model.py):  python part_e_queue.py
Writes outputs/priority_queue.csv and outputs/queue_evaluation.json.
"""
import json
import os

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def load():
    extractions = pd.read_csv("outputs/extraction_results.csv")
    accepted = extractions[extractions["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])
    queue = accepted.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    queue["urgency_rank"] = queue["urgency"].map(URGENCY_ORDER)
    queue["band_rank"] = queue["risk_band"].map(BAND_ORDER)
    return queue, features


def churn_rate(queue, features):
    """Share of the queue's DISTINCT subscribers who churned."""
    subs = features[features["subscriber_id"].isin(queue["subscriber_id"].unique())]
    return float(subs["churned"].mean()), int(len(subs))


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets, features = load()
    urgency_only = tickets.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = tickets.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    base = float(features["churned"].mean())
    u_rate, u_subs = churn_rate(urgency_only, features)
    r_rate, r_subs = churn_rate(risk_aware, features)
    evaluation = {"base_churn_rate": base,
                  "urgency_only_distinct_subscribers": u_subs, "urgency_only_churn_rate": u_rate,
                  "risk_aware_distinct_subscribers": r_subs, "risk_aware_churn_rate": r_rate,
                  "risk_aware_lift": r_rate / base,
                  "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
