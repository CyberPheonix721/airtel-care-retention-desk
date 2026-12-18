"""Part B, Task 4: prove the SQL answers agree with pandas and DuckDB, and copy the feature table for Part D.

Why numbers are compared within 0.01 (plus 1e-9) and not exactly: SQLite's ROUND rounds a half away from
zero, while pandas' round() rounds a half to the even digit ("banker's rounding"). So on an exact half the
two engines can differ by 0.01 - for example q08 for S1861 is -15.63 in SQLite and -15.62 in pandas.
A plain abs(a - b) <= 0.01 fails on that row because of floating-point error
(abs(-15.63 - -15.62) is 0.010000000000001563), so the comparison adds 1e-9.

Run from the repository root (after build_db.py and run_queries.py):  python part_b_reconcile.py
Writes outputs/sql_pandas_reconciliation.csv, outputs/q01_unpaged_rows.txt,
outputs/engine_comparison.csv and outputs/subscriber_features.csv.
"""
import os
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/care.db"
OUT_DIR = "outputs"
TOLERANCE = 0.01 + 1e-9


def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def named_queries(path="queries.sql"):
    """Read queries.sql into {name: sql}, splitting on the '-- name:' lines exactly as run_queries.py does."""
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def load_tables(con):
    return {t: pd.read_sql_query("SELECT * FROM %s" % t, con)
            for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]}


# ---------------------------------------------------------------- pandas versions of five queries
def pandas_q02(t):
    merged = t["subscribers"].merge(t["plans"], on="plan_id", how="inner")
    out = merged.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                        avg_charges_inr=("monthly_charges_inr", "mean"),
                                        churned=("churned", "sum")).reset_index()
    out["churn_rate_pct"] = 100 * out["churned"] / out["subscribers"]
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = out["churn_rate_pct"].round(2)
    return out[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id")


def pandas_q03(t):
    merged = t["plans"].merge(t["subscribers"], on="plan_id", how="left")
    out = merged.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index(name="subscribers")
    return out.sort_values("plan_id")


def pandas_q05(t):
    tickets = t["tickets"]
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pandas_q07(t):
    s = t["subscribers"].sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                                     ascending=[True, False, True]).copy()
    by_city = s.groupby("city")["monthly_charges_inr"]
    s["row_num"] = s.groupby("city").cumcount() + 1
    s["rnk"] = by_city.rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = by_city.rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = by_city.transform("mean").round(2)
    top = s[s["row_num"] <= 3]
    return top[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk",
                "city_avg_charges_inr"]].sort_values(["city", "row_num"])


def pandas_q08(t):
    u = t["monthly_usage"].sort_values(["subscriber_id", "month"]).copy()
    grouped = u.groupby("subscriber_id")["data_gb"]
    u["usage_sep_gb"] = grouped.shift(1)
    u["usage_3m_avg_gb"] = grouped.transform(lambda x: x.rolling(3, min_periods=1).mean()).round(2)
    u["usage_change_pct"] = (100 * (u["data_gb"] - u["usage_sep_gb"]) / u["usage_sep_gb"]).round(2)
    oct_ = u[u["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    return oct_[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct",
                 "usage_3m_avg_gb"]].sort_values("subscriber_id")


def duckdb_query(sql, tables):
    """Run SQL with DuckDB directly on the pandas DataFrames."""
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    result = con.sql(sql).df()
    con.close()
    return result


# ---------------------------------------------------------------- comparison
def frames_match(a, b):
    """Same shape, same columns, every value equal (numbers within TOLERANCE)."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.isclose(x.astype(float), y.astype(float), atol=TOLERANCE, rtol=0, equal_nan=True).all():
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    con = connect()
    tables = load_tables(con)
    queries = named_queries()

    checks = [("q02_plan_summary", "pandas", pandas_q02), ("q03_plan_leftjoin", "pandas", pandas_q03),
              ("q05_set_operations", "pandas", pandas_q05), ("q07_top_per_city", "pandas", pandas_q07),
              ("q08_usage_trend", "pandas", pandas_q08),
              ("q07_top_per_city", "duckdb", lambda t: duckdb_query(queries["q07_top_per_city"], t))]
    rows = []
    for name, engine, fn in checks:
        sql_result = pd.read_csv(os.path.join(OUT_DIR, "sql_%s.csv" % name))
        other = fn(tables)
        rows.append({"query": name, "engine": engine, "rows_sql": len(sql_result),
                     "rows_other": len(other), "match": frames_match(sql_result, other)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "sql_pandas_reconciliation.csv"), index=False)

    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"])
    n_unpaged = len(con.execute(unpaged).fetchall())
    with open(os.path.join(OUT_DIR, "q01_unpaged_rows.txt"), "w", encoding="utf-8") as f:
        f.write("%d\n" % n_unpaged)

    timings = []
    for name, pandas_fn in [("q07_top_per_city", pandas_q07), ("q08_usage_trend", pandas_q08)]:
        _, sqlite_s = timed(lambda: con.execute(queries[name]).fetchall())
        _, pandas_s = timed(lambda: pandas_fn(tables))
        _, duck_s = timed(lambda: duckdb_query(queries[name], tables))
        timings += [{"engine": "sqlite", "query": name, "seconds": round(sqlite_s, 4)},
                    {"engine": "pandas", "query": name, "seconds": round(pandas_s, 4)},
                    {"engine": "duckdb", "query": name, "seconds": round(duck_s, 4)}]
    pd.DataFrame(timings).to_csv(os.path.join(OUT_DIR, "engine_comparison.csv"), index=False)
    con.close()

    shutil.copyfile(os.path.join(OUT_DIR, "sql_q09_features.csv"), os.path.join(OUT_DIR, "subscriber_features.csv"))

    print(pd.DataFrame(rows).to_string(index=False))
    print("q01 without LIMIT/OFFSET:", n_unpaged, "rows")
    print(pd.DataFrame(timings).to_string(index=False))


if __name__ == "__main__":
    main()
