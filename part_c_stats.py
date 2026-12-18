"""Part C, Tasks 1-4: describe the closed tickets, sample them, test five hypotheses and simulate error rates.

Run from the repository root (after part_a_clean.py):  python part_c_stats.py
A closed ticket is a row of data/clean/tickets.csv with a non-empty resolution_hours (3,492 rows).
Writes, under outputs/: descriptives.csv, outliers.csv, sampling.csv, clt.json, hypothesis_tests.csv,
confidence_intervals.csv, error_rates.csv.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

TICKETS_PATH = "data/clean/tickets.csv"
AGENTS_PATH = "data/agents.csv"
OUT_DIR = "outputs"

ALPHA = 0.05
H0_MEAN_HOURS = 24
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
IQR_MULTIPLIERS = [1.0, 1.5, 3.0]
Z_LIMIT = 3
SAMPLE_SIZE = 400
SAMPLE_SEED = 7
CLT_SEED, CLT_SAMPLES, CLT_N = 42, 500, 50
SIM_SEED, SIM_STUDIES = 11, 2000
SIM_SCENARIOS = [(24, 40), (28, 40), (24, 160), (28, 160)]   # (true_mean, sample_size)


def load_closed_tickets():
    tickets = pd.read_csv(TICKETS_PATH)
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


def out(name):
    return os.path.join(OUT_DIR, name)


def decision(p_value):
    return "reject_H0" if p_value < ALPHA else "fail_to_reject_H0"


# ---------------------------------------------------------------- Task 1
def descriptives(hours):
    return pd.DataFrame([
        ("n", int(len(hours))),
        ("mean", hours.mean()),
        ("median", hours.median()),
        ("std_sample", hours.std(ddof=1)),        # divides by n - 1
        ("std_population", hours.std(ddof=0)),    # divides by n
        ("skew", hours.skew()),
        ("q1", hours.quantile(0.25)),
        ("q3", hours.quantile(0.75)),
    ], columns=["metric", "value"], dtype=object)


def outliers(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((hours > q3 + k * iqr).sum())) for k in IQR_MULTIPLIERS]   # upper fence only
    z = (hours - hours.mean()) / hours.std(ddof=0)
    rows.append(("zscore", Z_LIMIT, int((z.abs() > Z_LIMIT).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


# ---------------------------------------------------------------- Task 2
def city_tvd(sample, population):
    """Total variation distance: half the sum of absolute differences between the city shares."""
    shares = pd.concat([sample["city"].value_counts(normalize=True),
                        population["city"].value_counts(normalize=True)], axis=1).fillna(0)
    return 0.5 * (shares.iloc[:, 0] - shares.iloc[:, 1]).abs().sum()


def sampling(closed):
    population_mean = closed["resolution_hours"].mean()
    samples = {
        "srs": closed.sample(SAMPLE_SIZE, random_state=SAMPLE_SEED),
        "stratified": closed.groupby("city", group_keys=False).sample(frac=SAMPLE_SIZE / len(closed),
                                                                       random_state=SAMPLE_SEED),
        "convenience": closed.sort_values(["city", "ticket_id"]).head(SAMPLE_SIZE),
    }
    return pd.DataFrame([{"method": name, "n": len(s),
                          "mean_error": abs(s["resolution_hours"].mean() - population_mean),
                          "city_tvd": city_tvd(s, closed)} for name, s in samples.items()])


def clt(values):
    rng = np.random.default_rng(CLT_SEED)
    means = np.array([rng.choice(values, size=CLT_N, replace=True).mean() for _ in range(CLT_SAMPLES)])
    empirical = means.std(ddof=1)
    theoretical = values.std(ddof=0) / np.sqrt(CLT_N)
    return {"empirical_sd_of_means": float(empirical), "theoretical_se": float(theoretical),
            "ratio": float(empirical / theoretical), "skew_of_means": float(pd.Series(means).skew()),
            "skew_of_population": float(pd.Series(values).skew())}


# ---------------------------------------------------------------- Task 3
def one_sample_t(x, mu):
    """t = (mean - mu) / (s / sqrt(n)), with n - 1 degrees of freedom."""
    n = len(x)
    t = (x.mean() - mu) / (x.std(ddof=1) / np.sqrt(n))
    return t, n - 1, 2 * stats.t.sf(abs(t), n - 1)


def hypothesis_tests(closed, agents):
    hours = closed["resolution_hours"].to_numpy()
    rows = []

    t, df, p = one_sample_t(hours, H0_MEAN_HOURS)
    rows.append(("T1", "one-sample t: mean resolution time = 24 hours", t, df, p))

    weekday = pd.to_datetime(closed["created_at"]).dt.day_of_week < 5         # Monday = 0 ... Friday = 4
    a, b = closed.loc[weekday, "resolution_hours"], closed.loc[~weekday, "resolution_hours"]
    t = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df = len(a) + len(b) - 2                       # deliberate simplification stated in the brief
    rows.append(("T2", "two-sample t: weekday vs weekend mean resolution time", t, df, 2 * stats.t.sf(abs(t), df)))

    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t, df, p = one_sample_t(diff, 0)
    rows.append(("T3", "paired t: agent hours before vs after training", t, df, p))

    metro = closed[closed["city"].isin(METRO_CITIES)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METRO_CITIES]
    f, p = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: mean resolution time in four metro cities", f, len(groups) - 1, p))

    chi2, p, df, _ = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
    rows.append(("T5", "chi-square: channel mix independent of city (four metros)", chi2, df, p))

    return pd.DataFrame([{"test_id": i, "description": d, "statistic": s, "df": int(df), "p_value": p,
                          "decision": decision(p)} for i, d, s, df, p in rows])


# ---------------------------------------------------------------- Task 4
def confidence_intervals(closed):
    rows = []
    for city in METRO_CITIES:
        x = closed.loc[closed["city"] == city, "resolution_hours"]
        n, mean, se = len(x), x.mean(), x.std(ddof=1) / np.sqrt(len(x))
        margin = stats.t.ppf(0.975, n - 1) * se
        rows.append({"city": city, "n": n, "mean": mean, "ci_low": mean - margin, "ci_high": mean + margin})
    return pd.DataFrame(rows)


def error_rates(values):
    rows = []
    for true_mean, size in SIM_SCENARIOS:
        population = values - values.mean() + true_mean          # same shape, shifted to the true mean
        rng = np.random.default_rng(SIM_SEED)                     # fresh generator for every scenario
        critical = stats.t.ppf(0.975, size - 1)
        rejections = 0
        for _ in range(SIM_STUDIES):
            sample = rng.choice(population, size=size, replace=True)
            t = (sample.mean() - H0_MEAN_HOURS) / (sample.std(ddof=1) / np.sqrt(size))
            rejections += abs(t) > critical
        rows.append({"true_mean": true_mean, "sample_size": size, "rejection_rate": rejections / SIM_STUDIES})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    closed = load_closed_tickets()
    hours = closed["resolution_hours"]
    agents = pd.read_csv(AGENTS_PATH)

    descriptives(hours).to_csv(out("descriptives.csv"), index=False)
    outliers(hours).to_csv(out("outliers.csv"), index=False)
    sampling(closed).to_csv(out("sampling.csv"), index=False)
    with open(out("clt.json"), "w", encoding="utf-8") as f:
        json.dump(clt(hours.to_numpy()), f, indent=2)
    tests = hypothesis_tests(closed, agents)
    tests.to_csv(out("hypothesis_tests.csv"), index=False)
    confidence_intervals(closed).to_csv(out("confidence_intervals.csv"), index=False)
    error_rates(hours.to_numpy()).to_csv(out("error_rates.csv"), index=False)
    print(tests[["test_id", "statistic", "df", "p_value", "decision"]].to_string(index=False))


if __name__ == "__main__":
    main()
