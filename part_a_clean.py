"""Part A, Tasks 3, 4 (report), 5 and 6: audit, validate, clean and measure the imputation choice.

Run from the repository root (after generate_data.py):  python part_a_clean.py
Reads data/raw_subscribers.csv, data/plans.csv, data/monthly_usage.csv and the ticket API.
Writes data/clean/{subscribers,tickets,monthly_usage}.csv and, under outputs/:
audit_report.csv, validation_report.csv, rejected_rows.csv, clean_log.json, imputation_experiment.csv.
"""
import hashlib
import json
import os
import random
import re

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import drop_duplicate_tickets, fetch_all
from schema_check import MISSING, SCHEMA, validate_record

RAW_PATH = "data/raw_subscribers.csv"
PLANS_PATH = "data/plans.csv"
USAGE_PATH = "data/monthly_usage.csv"
CLEAN_DIR = "data/clean"
OUT_DIR = "outputs"

TENURE_MIN, TENURE_MAX = 1, 72
IMPUTATION_SEED = 7
IMPUTATION_SAMPLE = 200

NUMERIC_COLUMNS = ["tenure_months", "monthly_charges_inr", "support_calls_30d"]
INT_COLUMNS = ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]
CLEAN_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                 "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                 "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
                 "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]


def read_raw(path):
    """Read every column as text so that placeholders such as NA stay visible."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def valid_plan_ids():
    return set(read_raw(PLANS_PATH)["plan_id"])


# ---------------------------------------------------------------- Task 3: audit
def is_missing_text(series):
    return series.str.strip().isin(MISSING)


def audit(raw, plan_ids):
    """Count what is wrong with the raw export. Returns a list of (check, value) in the brief's order."""
    no_exact = raw.drop_duplicates()
    tenure = pd.to_numeric(raw["tenure_months"].str.strip(), errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"].str.strip(), errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"].str.strip(), errors="coerce")
    in_range = tenure.between(TENURE_MIN, TENURE_MAX)
    positive = charges > 0
    comparable = in_range & positive
    plan = raw["plan_id"].str.strip()
    dates = pd.to_datetime(raw["signup_date"], errors="coerce")
    return [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(no_exact["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(is_missing_text(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing_text(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing_text(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing_text(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~in_range).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & ~positive).sum())),
        ("billing_total_mismatch", int((comparable & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(dates.isna().sum())),
        ("unknown_plan_id", int(((plan != "") & ~is_missing_text(plan) & ~plan.isin(plan_ids)).sum())),
    ]


# ---------------------------------------------------------------- Task 4: validation report
def validation_rows(stage, records):
    """Run validate_record on every record and count each (field, rule) pair that occurred."""
    counts, bad_rows = {}, 0
    for record in records:
        problems = validate_record(record, SCHEMA)
        if problems:
            bad_rows += 1
        for pair in problems:
            counts[pair] = counts.get(pair, 0) + 1
    rows = [{"stage": stage, "field": f, "rule": r, "violations": n} for (f, r), n in sorted(counts.items())]
    rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": bad_rows})
    return rows


# ---------------------------------------------------------------- Task 5: cleaning steps
def step1_trim(df):
    """i. Trim every column and collapse repeated inner spaces."""
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].map(lambda v: re.sub(r"\s+", " ", v).strip())
    return df


def step2_missing(df):
    """ii. Turn "", NA, null and None into missing, except in cancellation_reason (empty = did not cancel)."""
    df = df.copy()
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].where(~df[col].isin(MISSING), pd.NA)
    return df


def step3_standardise(df):
    """iii. Title-case names and cities, keep the last 10 phone digits, normalise contract spelling."""
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def step4_deduplicate(df):
    """iv. Drop exact duplicates, then keep the latest last_updated for each subscriber_id (tie: later row)."""
    before = len(df)
    df = df.drop_duplicates(keep="first")
    exact = before - len(df)
    df = df.reset_index(drop=True)
    df["_row"] = range(len(df))
    df = df.sort_values(["last_updated", "_row"], kind="stable")
    before = len(df)
    df = df.drop_duplicates("subscriber_id", keep="last").sort_values("_row").drop(columns="_row")
    stale = before - len(df)
    return df.reset_index(drop=True), exact, stale


def step5_reject_plans(df, plan_ids):
    """v. Reject rows whose plan_id is missing or not in plans.csv. Returns (kept, rejected_rows)."""
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plan_ids)
    rejected = ([{"entity": "subscriber", "record_id": s, "reason": "missing_plan_id"} for s in df.loc[missing, "subscriber_id"]]
                + [{"entity": "subscriber", "record_id": s, "reason": "unknown_plan_id"} for s in df.loc[unknown, "subscriber_id"]])
    return df[~missing & ~unknown].reset_index(drop=True), rejected


def step6_numeric(df):
    """vi. Convert numeric columns; impossible tenure (outside 1-72) or charges (0 or below) become missing."""
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[~df["tenure_months"].between(TENURE_MIN, TENURE_MAX), "tenure_months"] = float("nan")
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = float("nan")
    return df


def step7_impute(df):
    """vii. Median for tenure and support calls; median of the same plan_id for charges. Flag what was filled."""
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        df[col + "_imputed"] = df[col].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def step8_dates(df):
    """viii. Parse signup_date; an unreadable date becomes an empty string and is flagged."""
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step9_billing(df):
    """ix. Flag totals that differ from tenure x charges, only where neither value was imputed. Totals stay as they are."""
    df = df.copy()
    total = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    checked = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = checked & (total != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def step10_finish(df):
    """x. Sort by subscriber_id, write whole numbers as integers and keep the 19 required columns."""
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in INT_COLUMNS:
        df[col] = df[col].astype(float).astype(int)
    return df[CLEAN_COLUMNS]


def clean_subscribers(raw, plan_ids):
    """Run steps i to x in order on a copy of the raw data."""
    df = step1_trim(raw)
    df = step2_missing(df)
    df = step3_standardise(df)
    df, exact, stale = step4_deduplicate(df)
    df, rejected = step5_reject_plans(df, plan_ids)
    df = step6_numeric(df)
    df = step7_impute(df)
    df = step8_dates(df)
    df = step9_billing(df)
    df = step10_finish(df)
    return df, rejected, {"exact": exact, "stale": stale}


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_subscriber_cleaning(plan_ids):
    """One full, repeatable cleaning run that writes data/clean/subscribers.csv."""
    clean, rejected, dups = clean_subscribers(read_raw(RAW_PATH), plan_ids)
    path = os.path.join(CLEAN_DIR, "subscribers.csv")
    clean.to_csv(path, index=False)
    return clean, rejected, dups, sha256_of(path)


# ---------------------------------------------------------------- tickets and usage
def clean_tickets(subscriber_ids):
    """Fetch tickets through the API, drop tickets of subscribers who are not in the clean table."""
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    tickets = pd.DataFrame(drop_duplicate_tickets(rows))
    orphan = ~tickets["subscriber_id"].isin(subscriber_ids)
    rejected = [{"entity": "ticket", "record_id": t, "reason": "orphan_subscriber"}
                for t in tickets.loc[orphan, "ticket_id"]]
    tickets = tickets[~orphan].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    return tickets, rejected


def clean_usage(subscriber_ids):
    usage = read_raw(USAGE_PATH)
    orphan = ~usage["subscriber_id"].isin(subscriber_ids)
    rejected = [{"entity": "monthly_usage", "record_id": "%s|%s" % (s, m), "reason": "orphan_subscriber"}
                for s, m in zip(usage.loc[orphan, "subscriber_id"], usage.loc[orphan, "month"])]
    return usage[~orphan].reset_index(drop=True), rejected


# ---------------------------------------------------------------- Task 6: imputation experiment
def imputation_experiment(clean):
    """Hide 200 known charges and refill them three ways; report the mean absolute error of each."""
    known = clean[~clean["monthly_charges_inr_imputed"]].reset_index(drop=True)   # already in subscriber_id order
    rng = random.Random(IMPUTATION_SEED)
    hidden = rng.sample(range(len(known)), IMPUTATION_SAMPLE)
    is_hidden = known.index.isin(hidden)
    truth = known.loc[is_hidden, "monthly_charges_inr"]
    rest = known.loc[~is_hidden]
    plan_medians = rest.groupby("plan_id")["monthly_charges_inr"].median()
    guesses = {
        "global_mean": pd.Series(rest["monthly_charges_inr"].mean(), index=truth.index),
        "global_median": pd.Series(rest["monthly_charges_inr"].median(), index=truth.index),
        "plan_median": known.loc[is_hidden, "plan_id"].map(plan_medians),
    }
    return [{"strategy": name, "mae_inr": round(float((guess - truth).abs().mean()), 2)}
            for name, guess in guesses.items()]


# ---------------------------------------------------------------- main
def main():
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    plan_ids = valid_plan_ids()
    raw = read_raw(RAW_PATH)

    pd.DataFrame(audit(raw, plan_ids), columns=["check", "value"]).to_csv(
        os.path.join(OUT_DIR, "audit_report.csv"), index=False)

    clean, rejected_subs, dups, sha1 = run_subscriber_cleaning(plan_ids)
    _, _, _, sha2 = run_subscriber_cleaning(plan_ids)           # second full run proves it is repeatable

    clean_as_text = read_raw(os.path.join(CLEAN_DIR, "subscribers.csv")).to_dict("records")
    pd.DataFrame(validation_rows("raw", raw.to_dict("records")) + validation_rows("clean", clean_as_text)).to_csv(
        os.path.join(OUT_DIR, "validation_report.csv"), index=False)

    ids = set(clean["subscriber_id"])
    tickets, rejected_tickets = clean_tickets(ids)
    tickets.to_csv(os.path.join(CLEAN_DIR, "tickets.csv"), index=False)
    usage, rejected_usage = clean_usage(ids)
    usage.to_csv(os.path.join(CLEAN_DIR, "monthly_usage.csv"), index=False)

    pd.DataFrame(rejected_subs + rejected_tickets + rejected_usage, columns=["entity", "record_id", "reason"]).to_csv(
        os.path.join(OUT_DIR, "rejected_rows.csv"), index=False)

    log = {
        "exact_duplicates_dropped": dups["exact"],
        "stale_key_duplicates_dropped": dups["stale"],
        "rejected_subscribers": len(rejected_subs),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
        "subscribers_out": len(clean),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": sha1,
        "sha256_run2": sha2,
    }
    with open(os.path.join(OUT_DIR, "clean_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    pd.DataFrame(imputation_experiment(clean)).to_csv(os.path.join(OUT_DIR, "imputation_experiment.csv"), index=False)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
