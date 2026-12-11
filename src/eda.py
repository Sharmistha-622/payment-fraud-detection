"""
eda.py
Digital Payment Fraud Detection | Author: Sharmistha Mazumdar

PURPOSE
    Step 3 of the pipeline: Exploratory Data Analysis (EDA).
    Answers "what does fraud look like?" with charts, before any model is built.
    Every chart is saved to reports/figures/ and the key numbers to
    reports/eda_summary.txt.

HOW TO RUN (from the project folder, venv active):
    python src/eda.py

KEY IDEA
    EDA decides the modelling strategy. For example, if fraud only ever happens
    in TRANSFER and CASH_OUT, the model should only be trained on those types.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # draw to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "paysim_clean.parquet"
FIG_DIR = ROOT / "reports" / "figures"
SUMMARY = ROOT / "reports" / "eda_summary.txt"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# One consistent, colour-blind-friendly scheme for the whole project:
GENUINE = "#4C78A8"   # blue  = genuine
FRAUD = "#E4572E"     # orange-red = fraud
NEUTRAL = "#9AA5B1"   # grey  = context / everything else
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
})

lines: list[str] = []


def note(text: str = "") -> None:
    print(text)
    lines.append(text)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"   saved figures/{name}")


def main() -> None:
    df = pd.read_parquet(DATA)
    note(f"Loaded {len(df):,} transactions, {df.shape[1]} columns")

    # ------------------------------------------------------------------
    # 1. Class imbalance: the core difficulty of this problem
    # ------------------------------------------------------------------
    counts = df["is_fraud"].value_counts().sort_index()
    fraud_rate = df["is_fraud"].mean()
    note(f"\n[1] Class imbalance: {counts[1]:,} fraud vs {counts[0]:,} genuine "
         f"-> fraud rate {100 * fraud_rate:.4f}%")
    note(f"    A model that ALWAYS says 'genuine' would be {100 * (1 - fraud_rate):.2f}% accurate "
         "and catch zero fraud. So accuracy is the wrong metric; we use precision, recall and PR-AUC.")

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Genuine", "Fraud"], counts.values, color=[GENUINE, FRAUD], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Number of transactions (log scale)")
    ax.set_title("Transactions by class")
    for b, v in zip(bars, counts.values):
        ax.annotate(f"{v:,}\n({100 * v / len(df):.3f}%)", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=9)
    save(fig, "01_class_imbalance.png")

    # ------------------------------------------------------------------
    # 2. Fraud by transaction type
    # ------------------------------------------------------------------
    by_type = (df.groupby("transaction_type", observed=True)
                 .agg(transactions=("is_fraud", "size"), frauds=("is_fraud", "sum"))
                 .sort_values("transactions", ascending=False))
    by_type["fraud_rate_pct"] = 100 * by_type["frauds"] / by_type["transactions"]
    note("\n[2] Fraud by transaction type:")
    note(by_type.to_string())
    fraud_types = by_type.index[by_type["frauds"] > 0].tolist()
    note(f"    -> Fraud occurs ONLY in: {fraud_types}. The model will be trained on these types.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(by_type.index.astype(str), by_type["transactions"], color=NEUTRAL)
    axes[0].set_title("All transactions by type")
    axes[0].set_ylabel("Transactions")
    colours = [FRAUD if f > 0 else NEUTRAL for f in by_type["frauds"]]
    axes[1].bar(by_type.index.astype(str), by_type["frauds"], color=colours)
    axes[1].set_title("Fraudulent transactions by type")
    axes[1].set_ylabel("Fraud count")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    save(fig, "02_fraud_by_type.png")

    # From here on, focus on the types where fraud actually happens
    risk = df[df["transaction_type"].isin(fraud_types)]

    # ------------------------------------------------------------------
    # 3. Amount distribution: fraud vs genuine
    # ------------------------------------------------------------------
    med = risk.groupby("is_fraud")["amount"].median()
    note(f"\n[3] Median amount (TRANSFER + CASH_OUT): genuine {med[0]:,.0f} vs fraud {med[1]:,.0f} "
         f"({med[1] / med[0]:.1f}x larger)")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.linspace(0, 8, 60)
    for label, colour, name in [(0, GENUINE, "Genuine"), (1, FRAUD, "Fraud")]:
        vals = np.log10(risk.loc[risk["is_fraud"] == label, "amount"] + 1)
        ax.hist(vals, bins=bins, density=True, alpha=0.6, color=colour, label=name)
    ax.set_xlabel("Transaction amount (log10 scale: 3 = 1K, 6 = 1M)")
    ax.set_ylabel("Density")
    ax.set_title("Amount distribution, TRANSFER + CASH_OUT")
    ax.legend(frameon=False)
    save(fig, "03_amount_distribution.png")

    # ------------------------------------------------------------------
    # 4. Fraud rate by hour of day
    # ------------------------------------------------------------------
    hourly = df.groupby("hour_of_day").agg(transactions=("is_fraud", "size"),
                                           frauds=("is_fraud", "sum"))
    hourly["fraud_rate_pct"] = 100 * hourly["frauds"] / hourly["transactions"]
    worst = hourly["fraud_rate_pct"].idxmax()
    note(f"\n[4] Highest fraud rate at hour {worst}: {hourly.loc[worst, 'fraud_rate_pct']:.2f}% "
         f"(overall {100 * fraud_rate:.3f}%)")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].bar(hourly.index, hourly["transactions"], color=GENUINE)
    axes[0].set_ylabel("All transactions")
    axes[0].set_title("Transaction volume and fraud rate by hour of day")
    axes[1].bar(hourly.index, hourly["fraud_rate_pct"], color=FRAUD)
    axes[1].set_ylabel("Fraud rate (%)")
    axes[1].set_xlabel("Hour of day (0 = midnight)")
    axes[1].set_xticks(range(0, 24))
    save(fig, "04_fraud_by_hour.png")

    # ------------------------------------------------------------------
    # 5. Old rule-based system vs reality
    # ------------------------------------------------------------------
    tp = int(((df["is_flagged_fraud"] == 1) & (df["is_fraud"] == 1)).sum())
    total_fraud = int(df["is_fraud"].sum())
    note(f"\n[5] Rule-based system flagged {tp:,} of {total_fraud:,} frauds "
         f"-> recall {100 * tp / total_fraud:.2f}%. It misses almost everything.")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(["Caught by rule", "Missed by rule"], [tp, total_fraud - tp], color=[GENUINE, FRAUD])
    ax.set_xlabel("Fraudulent transactions")
    ax.set_title("Old rule-based system: frauds caught vs missed")
    for i, v in enumerate([tp, total_fraud - tp]):
        ax.annotate(f" {v:,}", (v, i), va="center")
    save(fig, "05_rule_based_system.png")

    # ------------------------------------------------------------------
    # 6. Account-emptied pattern and balance errors (leakage evidence)
    # ------------------------------------------------------------------
    emptied = 100 * risk.groupby("is_fraud")["sender_account_emptied"].mean()
    err_zero = 100 * risk.groupby("is_fraud")["receiver_balance_error"].apply(lambda s: (s.abs() > 0.01).mean())
    note(f"\n[6] Sender account emptied: genuine {emptied[0]:.1f}% vs fraud {emptied[1]:.1f}%")
    note(f"    Receiver balance does not add up: genuine {err_zero[0]:.1f}% vs fraud {err_zero[1]:.1f}%")
    note("    -> Balance columns separate the classes almost perfectly. The dataset authors warn this is "
         "an artefact (fraudulent transactions were cancelled), i.e. DATA LEAKAGE. "
         "train_model.py measures models with and without these columns.")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(2)
    ax.bar(x - 0.18, [emptied[0], err_zero[0]], 0.36, color=GENUINE, label="Genuine")
    ax.bar(x + 0.18, [emptied[1], err_zero[1]], 0.36, color=FRAUD, label="Fraud")
    ax.set_xticks(x, ["Sender account emptied", "Receiver balance mismatch"])
    ax.set_ylabel("% of transactions")
    ax.set_title("Balance-based patterns, TRANSFER + CASH_OUT")
    ax.legend(frameon=False)
    save(fig, "06_balance_patterns.png")

    # ------------------------------------------------------------------
    # 7. Correlation heatmap of numeric features
    # ------------------------------------------------------------------
    num_cols = ["amount", "hour_of_day", "sender_balance_before", "sender_balance_after",
                "receiver_balance_before", "receiver_balance_after",
                "sender_balance_error", "receiver_balance_error", "is_fraud"]
    corr = risk[num_cols].corr()
    note("\n[7] Correlation of each feature with is_fraud:")
    note(corr["is_fraud"].drop("is_fraud").sort_values(key=abs, ascending=False).round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num_cols)), num_cols, rotation=45, ha="right")
    ax.set_yticks(range(len(num_cols)), num_cols)
    ax.grid(False)
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson correlation")
    ax.set_title("Correlation matrix, TRANSFER + CASH_OUT")
    save(fig, "07_correlation_heatmap.png")

    SUMMARY.write_text("\n".join(lines))
    print(f"\nSummary written to {SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
