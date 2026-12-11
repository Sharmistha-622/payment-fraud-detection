"""
train_model.py
Digital Payment Fraud Detection | Author: Sharmistha Mazumdar

PURPOSE
    Step 5 of the pipeline: build, compare and save machine learning models
    that detect fraudulent transactions.

WHAT THIS SCRIPT DOES
    1. Keeps only TRANSFER and CASH_OUT (EDA showed fraud happens only there).
    2. Builds TWO feature sets to study data leakage:
         - LEAK-FREE : information known when a payment is initiated
                       (amount, type, hour). Honest, deployable.
         - FULL      : adds the balance columns and balance-error features.
                       The dataset authors warn these leak the answer.
    3. Trains 3 algorithms on each feature set:
         Logistic Regression (simple baseline), Random Forest, XGBoost.
    4. Handles class imbalance with class weights (not by deleting data).
    5. Tunes the decision threshold on a VALIDATION set (never on the test set).
    6. Evaluates on an untouched TEST set with metrics that suit imbalance:
       precision, recall, F1, PR-AUC, ROC-AUC. Compares with the old rule system.
    7. Saves charts, a comparison table and the two best XGBoost models.

HOW TO RUN (from the project folder, venv active):
    python src/train_model.py
    (takes roughly 5-15 minutes on the full 2.7M-row subset; set FAST_MODE = True
     below for a 2-minute test run on a 20% sample)
"""

import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
FAST_MODE = False          # True = train on a 20% sample for quick testing
RANDOM_SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "paysim_clean.parquet"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
for d in (MODEL_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

LEAK_FREE_FEATURES = ["amount", "log_amount", "hour_of_day", "is_night", "is_transfer",
                      "amount_is_round"]
BALANCE_FEATURES = ["sender_balance_before", "sender_balance_after",
                    "receiver_balance_before", "receiver_balance_after",
                    "sender_balance_error", "receiver_balance_error",
                    "sender_account_emptied"]
FEATURE_SETS = {
    "leak_free": LEAK_FREE_FEATURES,
    "full": LEAK_FREE_FEATURES + BALANCE_FEATURES,
}


# ---------------------------------------------------------------------------
# 1. Data preparation and feature engineering
# ---------------------------------------------------------------------------
def load_and_engineer() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    df = df[df["transaction_type"].isin(["TRANSFER", "CASH_OUT"])].copy()
    if FAST_MODE:
        df = df.sample(frac=0.2, random_state=RANDOM_SEED)

    # New features (feature engineering): each one encodes a pattern from EDA
    df["log_amount"] = np.log1p(df["amount"])                    # tames the huge skew
    df["is_night"] = (df["hour_of_day"] <= 5).astype(int)         # fraudsters act while victims sleep
    df["is_transfer"] = (df["transaction_type"] == "TRANSFER").astype(int)  # one-hot of a 2-level category
    df["amount_is_round"] = (df["amount"] % 1000 == 0).astype(int)  # round sums can be suspicious
    df["is_fraud"] = df["is_fraud"].astype(int)
    return df


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
def build_models(pos_weight: float) -> dict:
    """pos_weight = (#genuine / #fraud): tells each model a missed fraud
    costs far more than a false alarm, instead of throwing data away."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),                      # LR needs features on the same scale
            LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=14, min_samples_leaf=5,
            max_samples=0.25,                      # each tree sees 25% of rows: much faster
            class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_SEED),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr", tree_method="hist",
            n_jobs=-1, random_state=RANDOM_SEED),
    }


def best_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 on the validation set.
    0.5 is only a default; for rare events the best cut-off is usually different."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "threshold": threshold,
        "frauds_caught": int(((pred == 1) & (y_true == 1)).sum()),
        "frauds_missed": int(((pred == 0) & (y_true == 1)).sum()),
        "false_alarms": int(((pred == 1) & (y_true == 0)).sum()),
    }


# ---------------------------------------------------------------------------
# 3. Main experiment
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    df = load_and_engineer()
    y = df["is_fraud"].values
    print(f"Modelling data: {len(df):,} rows (TRANSFER + CASH_OUT), "
          f"fraud rate {100 * y.mean():.3f}%")

    # 60% train / 20% validation / 20% test, all STRATIFIED so each part keeps
    # the same tiny fraud rate. The test set is touched only once, at the end.
    idx_trainval, idx_test = train_test_split(np.arange(len(df)), test_size=0.2,
                                              stratify=y, random_state=RANDOM_SEED)
    idx_train, idx_val = train_test_split(idx_trainval, test_size=0.25,
                                          stratify=y[idx_trainval], random_state=RANDOM_SEED)
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    print(f"Train {len(idx_train):,} | Validation {len(idx_val):,} | Test {len(idx_test):,}")
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    results, fitted = [], {}

    # Benchmark: the old rule-based system on the same test rows
    rule = df["is_flagged_fraud"].values[idx_test].astype(float)
    r = evaluate(y_test, rule, 0.5)
    r.update(model="Rule-based system (isFlaggedFraud)", feature_set="rules", train_seconds=0)
    r["pr_auc"] = r["roc_auc"] = np.nan          # a yes/no rule has no probability scores
    results.append(r)

    for fs_name, features in FEATURE_SETS.items():
        X = df[features].values
        X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
        for name, model in build_models(pos_weight).items():
            start = time.time()
            model.fit(X_train, y_train)
            secs = time.time() - start
            thr = best_threshold(y_val, model.predict_proba(X_val)[:, 1])
            proba_test = model.predict_proba(X_test)[:, 1]
            r = evaluate(y_test, proba_test, thr)
            r.update(model=name, feature_set=fs_name, train_seconds=round(secs, 1))
            results.append(r)
            fitted[(fs_name, name)] = (model, proba_test, thr)
            print(f"  [{fs_name:<9}] {name:<20} PR-AUC {r['pr_auc']:.3f}  "
                  f"recall {r['recall']:.3f}  precision {r['precision']:.3f}  ({secs:.0f}s)")

    # ------------------------------------------------------------------
    # 4. Results table
    # ------------------------------------------------------------------
    res = pd.DataFrame(results)[["feature_set", "model", "precision", "recall", "f1",
                                 "pr_auc", "roc_auc", "threshold", "frauds_caught",
                                 "frauds_missed", "false_alarms", "train_seconds"]]
    res.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print("\n" + "=" * 100)
    print("MODEL COMPARISON ON THE UNTOUCHED TEST SET")
    print("=" * 100)
    print(res.round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # 5. Detailed report for the recommended (leak-free XGBoost) model
    # ------------------------------------------------------------------
    for fs_name in FEATURE_SETS:
        model, proba, thr = fitted[(fs_name, "XGBoost")]
        pred = (proba >= thr).astype(int)
        print(f"\nClassification report: XGBoost [{fs_name}], threshold {thr:.3f}")
        print(classification_report(y_test, pred, target_names=["Genuine", "Fraud"], digits=4))

        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                               display_labels=["Genuine", "Fraud"]).plot(ax=ax, cmap="Blues",
                                                                         values_format=",", colorbar=False)
        ax.set_title(f"XGBoost ({fs_name}) confusion matrix")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"08_confusion_matrix_{fs_name}.png", dpi=150)
        plt.close(fig)

        joblib.dump({"model": model, "features": FEATURE_SETS[fs_name], "threshold": thr,
                     "feature_set": fs_name,
                     "test_metrics": res[(res.feature_set == fs_name) & (res.model == "XGBoost")]
                                     .iloc[0].to_dict()},
                    MODEL_DIR / f"fraud_model_xgb_{fs_name}.joblib")

    # Precision-recall curves: the right curve for rare-event problems
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colours = {"Logistic Regression": "#9AA5B1", "Random Forest": "#4C78A8", "XGBoost": "#E4572E"}
    for (fs_name, name), (_, proba, _) in fitted.items():
        p, r_, _ = precision_recall_curve(y_test, proba)
        ax.plot(r_, p, lw=2, color=colours[name], linestyle="-" if fs_name == "full" else "--",
                label=f"{name} [{fs_name}] AP={average_precision_score(y_test, proba):.3f}")
    ax.axhline(y_test.mean(), color="black", lw=1, linestyle=":", label="Random guess")
    ax.set_xlabel("Recall (share of frauds caught)")
    ax.set_ylabel("Precision (share of alerts that are real fraud)")
    ax.set_title("Precision-recall curves on the test set")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_precision_recall_curves.png", dpi=150)
    plt.close(fig)

    # Feature importance: what the model relies on (and proof of leakage)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, fs_name in zip(axes, FEATURE_SETS):
        model = fitted[(fs_name, "XGBoost")][0]
        imp = pd.Series(model.feature_importances_, index=FEATURE_SETS[fs_name]).sort_values()
        ax.barh(imp.index, imp.values,
                color=["#E4572E" if f in BALANCE_FEATURES else "#4C78A8" for f in imp.index])
        ax.set_title(f"XGBoost feature importance [{fs_name}]")
        ax.set_xlabel("Importance (gain share)")
    fig.suptitle("Orange = balance (leaky) features, blue = leak-free features", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_feature_importance.png", dpi=150)
    plt.close(fig)

    # Model comparison bar chart (handy for the README and Power BI)
    plot_res = res[res.feature_set != "rules"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = plot_res["model"] + "\n[" + plot_res["feature_set"] + "]"
    ax.bar(labels, plot_res["pr_auc"],
           color=["#4C78A8" if f == "leak_free" else "#E4572E" for f in plot_res["feature_set"]])
    ax.set_ylabel("PR-AUC (higher is better)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison: leak-free (blue) vs full features (orange)")
    ax.tick_params(axis="x", labelsize=8)
    for i, v in enumerate(plot_res["pr_auc"]):
        ax.annotate(f"{v:.3f}", (i, v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_model_comparison.png", dpi=150)
    plt.close(fig)

    # Test-set predictions for the Power BI "Model performance" page
    model, proba, thr = fitted[("leak_free", "XGBoost")]
    out = df.iloc[idx_test][["transaction_id", "transaction_type", "amount", "hour_of_day", "is_fraud"]].copy()
    out["fraud_probability"] = proba.round(5)
    out["predicted_fraud"] = (proba >= thr).astype(int)
    out.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    print(f"\nSaved models to models/, charts to reports/figures/, "
          f"tables to reports/. Total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
