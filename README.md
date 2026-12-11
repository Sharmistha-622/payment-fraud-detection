# Digital Payment Fraud Detection using Machine Learning

**Author:** Sharmistha Mazumdar
**Capstone Project | December 2026**

An end-to-end data science project that detects fraudulent mobile-money transactions in a 6.3-million-row dataset, using SQL (MySQL) for data engineering, Python for analysis and machine learning, R for statistical testing, Streamlit for deployment and Power BI for business reporting.

## Problem Statement
India processes billions of digital payments every month, and fraud grows alongside this boom. Fraudulent transactions are rare (about 0.13% in this dataset), which makes them hard to catch: a model that simply predicts "not fraud" every time would be 99.87% accurate yet completely useless. The goal is a machine learning system that detects fraudulent transactions while keeping false alarms on genuine customers low, and that beats the existing rule-based system.

## Dataset
- **Source:** Kaggle, [Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1) (PaySim, by Edgar Lopez-Rojas), licence CC BY-SA 4.0
- **Size:** 6,362,620 transactions, 11 columns, 30 days of hourly data (744 steps)
- **Not stored in this repo** (471 MB, above GitHub's 100 MB limit). Download it from Kaggle and save it as `data/paysim.csv`.
- **Data leakage warning:** the dataset authors state that the balance columns should not be used for fraud detection, because fraudulent transactions were cancelled. This project trains models **with and without** those columns and reports both.

## Pipeline

```
data/paysim.csv
   │
   ▼  sql/01_load_and_clean.sql      MySQL Workbench: load, quality checks, clean
fraud_db.transactions_clean
   │
   ▼  src/export_from_mysql.py       Python reads the MySQL table in chunks
data/paysim_clean.csv ───────────────────────────────► Power BI dashboard
   │                 └──────► r_analysis/fraud_statistics.R   (hypothesis tests)
   ▼  src/data_cleaning.py           Python: re-validate, cross-check SQL, Excel sample, Parquet
data/paysim_clean.parquet
   ├─► src/eda.py                    charts + insights
   └─► src/train_model.py            LR / Random Forest / XGBoost, leak-free vs full
            │
            ▼
       models/*.joblib ──► app/app.py   Streamlit web app
```

## Tools and why each was used
| Tool | Role | Why this tool |
|---|---|---|
| MySQL 8 + MySQL Workbench (SQL) | Loading, data-quality checks, cleaning, business queries | Production data lives in databases; SQL makes every cleaning rule explicit and auditable |
| Python (SQLAlchemy, PyMySQL) | Exports the clean MySQL table | Connects code to a database, like a real data pipeline |
| Python (pandas) | Independent validation, memory optimisation, EDA | Cross-checks the SQL cleaning; Parquet loads ~10x faster than CSV |
| Python (scikit-learn, XGBoost) | Feature engineering, modelling, evaluation | Industry-standard ML stack |
| R (data.table) | Chi-square, Wilcoxon, proportion tests, logistic regression | Built for statistical inference; proves EDA patterns are not chance |
| Streamlit | Web app to score transactions | Turns a model into a usable product |
| Power BI | Interactive business dashboard | Most-used BI tool for business stakeholders |
| Excel | 100,000-row sample of the original data | Quick inspection by non-technical users |
| Git / GitHub | Version control with daily commits | Reproducibility and visible progress |

## Key results
*(Fill in from your own run: `reports/model_comparison.csv`, `reports/eda_summary.txt`, `r_analysis/r_results.txt`.)*

| Model | Features | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| Rule-based system (`isFlaggedFraud`) | rules | | | n/a |
| Logistic Regression | leak-free | | | |
| Random Forest | leak-free | | | |
| **XGBoost (deployed)** | **leak-free** | | | |
| XGBoost | full (leaky) | | | |

Main findings:
1. Fraud occurs only in TRANSFER and CASH_OUT transactions.
2. Fraudulent amounts are much larger than genuine ones (Wilcoxon test, p < 0.05).
3. The rule-based system catches well under 1% of fraud.
4. Balance columns separate fraud almost perfectly, which is evidence of data leakage, so the deployed model is the leak-free one.

## How to reproduce
```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# put the Kaggle CSV at data/paysim.csv, then:
# run sql/01_load_and_clean.sql and sql/02_analysis.sql in MySQL Workbench, then:
python src/export_from_mysql.py
python src/data_cleaning.py
python src/eda.py
Rscript r_analysis/fraud_statistics.R
python src/train_model.py
streamlit run app/app.py
```
The Power BI dashboard is built by following [docs/POWER_BI_GUIDE.md](docs/POWER_BI_GUIDE.md).

## Project structure
| Path | Contents |
|---|---|
| `sql/` | MySQL scripts `01_load_and_clean.sql`, `02_analysis.sql`; `postgresql/` holds an equivalent PostgreSQL version |
| `src/` | `export_from_mysql.py`, `data_cleaning.py`, `eda.py`, `train_model.py` |
| `r_analysis/` | `fraud_statistics.R` and its results and plots |
| `app/` | Streamlit app |
| `models/` | Saved XGBoost models (`.joblib`) |
| `reports/` | Data-quality report, EDA summary, model comparison, figures |
| `dashboard/` | Power BI `.pbix` |
| `screenshots/` | Code output and dashboard screenshots |
| `docs/` | Power BI guide |
| `data/` | Raw and cleaned data (not tracked by git) |

## Project progress
- [x] Day 1 (Dec 1): environment setup, dataset, repository
- [ ] Day 2 (Dec 11): SQL cleaning and analysis, Python validation
- [ ] Day 3 (Dec 12): EDA in Python, statistical tests in R
- [ ] Day 4 (Dec 13): machine learning models and Streamlit app
- [ ] Day 5 (Dec 14): Power BI dashboard, screenshots, submission
