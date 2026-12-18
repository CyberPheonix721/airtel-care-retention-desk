"""Part D: churn model, leakage check, model comparison, imbalance handling, money-based threshold, scores.

Run from the repository root (after part_b_reconcile.py):  python part_d_model.py
Reads outputs/subscriber_features.csv (file order, never sorted or shuffled).
Writes, under outputs/: split_and_baseline.json, leakage_scan.csv, leakage_model_comparison.csv,
model_comparison.csv, imbalance_comparison.csv, threshold_table.csv, chosen_threshold.json,
threshold_cost_sensitivity.csv, lr_coefficients.csv, churn_scores.csv, churn_scores_summary.json.
"""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES_PATH = "outputs/subscriber_features.csv"
OUT_DIR = "outputs"
SEED = 42                                   # every random choice in Part D uses this

NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
COUNT_COLUMNS = ["tickets_90d", "high_priority_tickets"]   # empty = no ticket, so 0
LEAK_COLUMNS = ["retention_offer_declined", "cancellation_reason"]
TARGET = "churned"
LEAK_FLAG_AUC = 0.90

TEST_SIZE = 0.2
CUTOFF = 0.5
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]   # 0.10, 0.15, ..., 0.70
CONTACT_COST_INR = 500
RETENTION_RATE = 0.35
RETAINED_VALUE_INR = 4800
DOUBLED_CONTACT_COST_INR = 1000


def out(name):
    return os.path.join(OUT_DIR, name)


def write_json(name, data):
    with open(out(name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipeline(model):
    """Median imputation and scaling are fitted inside the pipeline, so only on the rows it is trained on."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def plain_lr(**kwargs):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kwargs)


# ---------------------------------------------------------------- set-up
def load():
    df = pd.read_csv(FEATURES_PATH)
    df[COUNT_COLUMNS] = df[COUNT_COLUMNS].fillna(0)            # before anything else
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    y = df[TARGET].astype(int)
    leaks = pd.DataFrame({"retention_offer_declined": df["retention_offer_declined"].astype(float),
                          "cancellation_reason": df["cancellation_reason"].notna().astype(float)})
    return df, X, y, leaks


def split(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)


# ---------------------------------------------------------------- Task 2: leakage
def direction_free_auc(y, x):
    auc = roc_auc_score(y, x)
    return max(auc, 1 - auc)


def leakage_scan(df, y, leaks):
    rows = []
    for col in NUMERIC:
        x = df[col].fillna(df[col].median())
        rows.append((col, direction_free_auc(y, x)))
    for col in LEAK_COLUMNS:
        rows.append((col, direction_free_auc(y, leaks[col])))
    scan = pd.DataFrame(rows, columns=["feature", "single_feature_auc"])
    scan["flagged"] = scan["single_feature_auc"] >= LEAK_FLAG_AUC
    return scan


def coefficient_summary(model):
    coefs = np.abs(model[-1].coef_[0])
    largest = coefs.argmax()
    return float(coefs[largest]), float(np.median(np.delete(coefs, largest)))


def leakage_model_comparison(X, y, leaks):
    rows = []
    for variant, features in [("clean", X), ("with_leaks", pd.concat([X, leaks], axis=1))]:
        X_tr, X_te, y_tr, y_te = split(features, y)
        model = pipeline(plain_lr()).fit(X_tr, y_tr)
        largest, median_other = coefficient_summary(model)
        rows.append({"variant": variant, "test_auc": roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]),
                     "largest_abs_coefficient": largest, "median_abs_other_coefficients": median_other})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Task 3: sixteen models
def candidate_models():
    models = {"lr": plain_lr()}
    for k in [3, 5, 7, 9, 11]:
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in [10, 20, 50, 100]:
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for lr in [0.1, 0.5]:
        models["gb_lr%s" % lr] = GradientBoostingClassifier(learning_rate=lr, max_depth=3, n_estimators=100,
                                                            random_state=SEED)
    return models


def model_comparison(X_tr, y_tr):
    rows = []
    for name, model in candidate_models().items():
        res = cross_validate(pipeline(model), X_tr, y_tr, cv=cv(), scoring=["f1", "roc_auc", "accuracy"],
                             return_train_score=True)
        auc_mean, auc_std = res["test_roc_auc"].mean(), res["test_roc_auc"].std(ddof=1)
        rows.append({"model": name,
                     "cv_f1_mean": res["test_f1"].mean(), "cv_f1_std": res["test_f1"].std(ddof=1),
                     "cv_auc_mean": auc_mean, "cv_auc_std": auc_std,
                     "cv_auc_low": auc_mean - 2 * auc_std, "cv_auc_high": auc_mean + 2 * auc_std,
                     "cv_accuracy_mean": res["test_accuracy"].mean(),
                     "train_accuracy_mean": res["train_accuracy"].mean(),
                     "fit_seconds_mean": res["fit_time"].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Task 4: imbalance
def scores(y_true, proba, cutoff=CUTOFF):
    pred = (proba >= cutoff).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, proba)}


def imbalance_comparison(X_tr, X_te, y_tr, y_te):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_tr)   # training rows only
    Xs_tr, Xs_te = prep.transform(X_tr), prep.transform(X_te)
    X_sm, y_sm = SMOTE(random_state=SEED).fit_resample(Xs_tr, y_tr)                   # never on test rows
    fitted = {"none": plain_lr().fit(Xs_tr, y_tr),
              "class_weight_balanced": plain_lr(class_weight="balanced").fit(Xs_tr, y_tr),
              "smote": plain_lr().fit(X_sm, y_sm)}
    rows = [{"strategy": name, **scores(y_te, m.predict_proba(Xs_te)[:, 1])} for name, m in fitted.items()]
    return pd.DataFrame(rows), len(y_sm), int(y_sm.sum())


# ---------------------------------------------------------------- Task 5: threshold by money
def net_value(tp, fp, contact_cost=CONTACT_COST_INR):
    return round(tp * RETENTION_RATE * RETAINED_VALUE_INR - (tp + fp) * contact_cost, 2)


def threshold_table(y_te, proba):
    rows = []
    for t in THRESHOLDS:
        pred = proba >= t
        tp = int((pred & (y_te == 1)).sum())
        fp = int((pred & (y_te == 0)).sum())
        fn = int((~pred & (y_te == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
                     "f1": f1, "net_value_inr": net_value(tp, fp)})
    return pd.DataFrame(rows)


def best_row(table, column):
    """Row with the highest value; on a tie the lower threshold wins (the table is sorted by threshold)."""
    return table.loc[table[column].idxmax()]


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df, X, y, leaks = load()
    X_tr, X_te, y_tr, y_te = split(X, y)

    # Task 1: split and the "lazy" model that predicts no churn for everyone
    baseline = {"train_rows": len(X_tr), "test_rows": len(X_te), "train_churners": int(y_tr.sum()),
                "test_churners": int(y_te.sum()), "lazy_accuracy": float((y_te == 0).mean()), "lazy_recall": 0.0}

    # Task 2: leakage
    leakage_scan(df, y, leaks).to_csv(out("leakage_scan.csv"), index=False)
    leakage_model_comparison(X, y, leaks).to_csv(out("leakage_model_comparison.csv"), index=False)

    # Task 3: sixteen model families with cross-validation on the training rows
    model_comparison(X_tr, y_tr).to_csv(out("model_comparison.csv"), index=False)

    # Task 4: three ways to handle the 13.9% churn rate
    imbalance, smote_rows, smote_churners = imbalance_comparison(X_tr, X_te, y_tr, y_te)
    imbalance.to_csv(out("imbalance_comparison.csv"), index=False)
    baseline.update({"smote_train_rows": smote_rows, "smote_train_churners": smote_churners})
    write_json("split_and_baseline.json", baseline)

    # Task 5: choose the outreach threshold by rupees
    lr = pipeline(plain_lr()).fit(X_tr, y_tr)
    proba = lr.predict_proba(X_te)[:, 1]
    table = threshold_table(y_te.to_numpy(), proba)
    table.to_csv(out("threshold_table.csv"), index=False)
    money, f1_best = best_row(table, "net_value_inr"), best_row(table, "f1")
    chosen = float(money["threshold"])
    write_json("chosen_threshold.json", {"threshold": chosen, "net_value_inr": float(money["net_value_inr"]),
                                         "f1_optimal_threshold": float(f1_best["threshold"]),
                                         "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"])})
    # Extra file for README answer D-4: the same 13 thresholds with the contact cost doubled to INR 1,000.
    pd.DataFrame({"threshold": table["threshold"], "net_value_inr_cost_500": table["net_value_inr"],
                  "net_value_inr_cost_1000": [net_value(tp, fp, DOUBLED_CONTACT_COST_INR)
                                              for tp, fp in zip(table["tp"], table["fp"])]}).to_csv(
        out("threshold_cost_sensitivity.csv"), index=False)

    # Task 6: read the model and score every subscriber with out-of-fold probabilities
    pd.DataFrame({"feature": X.columns, "coefficient": lr[-1].coef_[0]}).to_csv(out("lr_coefficients.csv"),
                                                                                 index=False)
    oof = cross_val_predict(pipeline(plain_lr()), X, y, cv=cv(), method="predict_proba")[:, 1].round(4)
    band = np.where(oof >= chosen, "High", np.where(oof >= chosen / 2, "Medium", "Low"))
    scores_df = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band})
    scores_df.to_csv(out("churn_scores.csv"), index=False)
    bands = ["High", "Medium", "Low"]
    write_json("churn_scores_summary.json", {
        "oof_roc_auc": float(roc_auc_score(y, oof)), "threshold": chosen,
        "rows_per_band": {b: int((band == b).sum()) for b in bands},
        "churn_rate_per_band": {b: float(y[band == b].mean()) for b in bands}})

    print(json.dumps(baseline, indent=2))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
