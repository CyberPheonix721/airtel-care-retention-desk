"""Part B, Tasks 1 and 2: build data/care.db from Part A's clean files and prove the constraints work.

Run from the repository root (after part_a_clean.py):  python build_db.py
Writes data/care.db (not committed), outputs/db_counts.csv and outputs/constraint_tests.csv.
"""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"
OUT_DIR = "outputs"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]

# Columns that go into the database. The *_imputed, billing_mismatch and signup_date_invalid
# bookkeeping columns stay in the clean CSV only.
SUBSCRIBER_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                      "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
                      "cancellation_reason", "retention_offer_declined", "churned"]


def connect(path=DB_PATH):
    """Open a connection with foreign keys switched on (SQLite leaves them off by default)."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def blank_to_none(df):
    """Empty strings become NULL in the database."""
    return df.astype(object).where(df.notna() & (df.astype(str) != ""), None)


def load_table(con, table, df):
    cols = list(df.columns)
    sql = "INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(cols), ", ".join("?" * len(cols)))
    con.executemany(sql, blank_to_none(df).itertuples(index=False, name=None))


def read_sources():
    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)[SUBSCRIBER_COLUMNS]
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0})
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        subs[col] = subs[col].astype(int)
    subs["monthly_charges_inr"] = subs["monthly_charges_inr"].astype(float)
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    return {
        "plans": pd.read_csv("data/plans.csv"),
        "subscribers": subs,
        "agents": pd.read_csv("data/agents.csv"),
        "tickets": tickets,
        "monthly_usage": pd.read_csv("data/clean/monthly_usage.csv", dtype={"subscriber_id": str, "month": str}),
    }


def build():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)                      # start fresh every run so the build is repeatable
    con = connect()
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")     # executescript commits; make sure the setting is on
    sources = read_sources()
    for table in TABLES:                        # parents before children, so foreign keys are satisfied
        load_table(con, table, sources[table])
    con.commit()
    return con


def count_rows(con):
    return [{"table": t, "rows": con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]} for t in TABLES]


def attempt(con, name, sql, params):
    """Try one insert that should fail, record the error, and roll back so nothing changes."""
    try:
        con.execute(sql, params)
        raised, message = False, "no error"
    except sqlite3.IntegrityError as err:
        raised, message = True, str(err)
    con.rollback()
    return {"test": name, "raised": raised, "message": message}


def constraint_tests(con):
    insert_sub = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                  "monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) "
                  "VALUES (?, ?, ?, 'Delhi', ?, 'one-year', 12, 499, 0, 1, 0, 0)")
    existing_phone = con.execute("SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1").fetchone()[0]
    results = [
        attempt(con, "fk_unknown_plan", insert_sub, ("S9001", "Test User", "1000000001", "P99")),
        attempt(con, "pk_duplicate", insert_sub, ("S0001", "Test User", "1000000002", "P01")),
        attempt(con, "unique_phone", insert_sub, ("S9002", "Test User", existing_phone, "P01")),
        attempt(con, "not_null_name", insert_sub, ("S9003", None, "1000000003", "P01")),
        attempt(con, "fk_unknown_subscriber",
                "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, "
                "agent_id, resolution_hours, text) VALUES ('T9999', 'S9999', '2026-10-01T09:00:00', 'billing', "
                "'app', 'Low', 'Delhi', 'A01', NULL, 'test')", ()),
    ]
    # Sixth row: leave out country and support_calls_30d and read back the defaults the database filled in.
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                "monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9004', 'Test User', '1000000004', 'Delhi', 'P01', 'one-year', 12, 499, 1, 0, 0)")
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9004'").fetchone()
    con.rollback()
    results.append({"test": "defaults", "raised": False,
                    "message": "country=%s;support_calls_30d=%s" % (country, calls)})
    return results


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    con = build()
    pd.DataFrame(constraint_tests(con)).to_csv(os.path.join(OUT_DIR, "constraint_tests.csv"), index=False)
    counts = pd.DataFrame(count_rows(con))       # counted after the tests: the rollbacks left them unchanged
    counts.to_csv(os.path.join(OUT_DIR, "db_counts.csv"), index=False)
    con.close()
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
