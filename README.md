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

**Data:** 6,362,620 transactions, 8,213 frauds (0.129%). Fraud occurs only in TRANSFER (4,097) and CASH_OUT (4,116).

| Model | Features | Precision | Recall | PR-AUC | Frauds caught (test set, of 1,643) |
|---|---|---|---|---|---|
| Rule-based system (`isFlaggedFraud`) | rules | 100% | 0.18% | n/a | 3 |
| Logistic Regression | leak-free | 12.9% | 25.3% | 0.045 | 415 |
| Random Forest | leak-free | 64.1% | 32.4% | 0.335 | 533 |
| **XGBoost (deployed)** | **leak-free** | **60.0%** | **34.3%** | **0.378** | **563** |
| XGBoost | full (leaky) | 100% | 99.6% | 0.998 | 1,637 |

**Main findings**
1. **SQL:** fraud is only in TRANSFER and CASH_OUT, worth 12.06 billion (1.05% of all value moved). The existing rule system caught only 16 of 8,213 frauds (recall 0.19%).
2. **SQL:** 4,272 fraudulent TRANSFER → CASH_OUT pairs with the same amount in the same hour reveal the "move to a mule account, then cash out" pattern.
3. **R statistics:** fraud amounts are significantly larger (Wilcoxon p < 2.2e-16; median 441K vs 171K). Night transactions (00-05) have 4.6% fraud vs 0.1% by day. Logistic regression odds ratios: night 95.9, TRANSFER 2.3, log(amount) 1.5.
4. **Data leakage:** models using balance columns reach 99.6% recall, but the dataset authors state fraudulent transactions were cancelled, so these columns reveal the label. The deployed model uses only information available when a payment is made.
5. **Result:** the leak-free XGBoost catches 563 frauds on the test set vs 3 for the rule system (about 190x more), with 60% of alerts being real fraud.
6. **Accuracy is misleading:** the leak-free model is 99.74% accurate yet misses 66% of fraud, which is why precision, recall and PR-AUC were used.

**Engineering notes**
- SQL cleaning was cross-checked against an independent pandas implementation (identical row and fraud counts).
- A `ROW_NUMBER()` de-duplication over 11 columns × 6.3M rows exhausted laptop memory, so duplicates were first proven to be zero with a `GROUP BY` check and the expensive step was dropped (`sql/01b_build_clean_table.sql`).
- The 6.3M-row bulk load ran from the `mysql` command line because MySQL Workbench blocks `LOAD DATA LOCAL INFILE` by default.
- An `int8` overflow bug in a fraud-count sum was caught and fixed by keeping flag columns as `int32`.

## How to reproduce
```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt pymysql
# put the Kaggle CSV at data/paysim.csv, then:
mysql -u root -e "CREATE DATABASE IF NOT EXISTS fraud_db; SET GLOBAL local_infile = 1;"
# run the table definition + LOAD DATA from sql/01_load_and_clean.sql via: mysql --local-infile=1 -u root fraud_db
mysql -u root < sql/01b_build_clean_table.sql
# run sql/02_analysis.sql in MySQL Workbench
MYSQL_USER=root python src/export_from_mysql.py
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
- [x] Day 2 (Dec 11): MySQL loading, cleaning, 12 business queries, Python validation
- [x] Day 2 (Dec 11): EDA charts, R hypothesis tests
- [x] Day 2 (Dec 11): machine learning models and Streamlit app
- [ ] Day 3: Power BI dashboard
- [ ] Day 4: Google Drive submission