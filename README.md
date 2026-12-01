# Digital Payment Fraud Detection using Machine Learning

**Author:** Sharmistha Mazumdar
**Capstone Project | December 2026**

## Problem Statement
India processes billions of digital payments every month, and fraud grows alongside
this boom. Fraudulent transactions are rare (about 0.13% in this dataset), which makes
them extremely hard to catch: a model that simply predicts "not fraud" every time would
be 99.87% accurate yet completely useless. The goal of this project is to build a
machine learning system that detects fraudulent mobile money transactions while
minimizing false alarms on genuine customers.

## Dataset
- **Source:** Kaggle, [Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1) (PaySim, by Edgar Lopez-Rojas)
- **Size:** ~6.3 million transactions, 11 columns, covering 30 days (744 hourly steps)
- **Note:** The raw CSV (471 MB) is not included in this repo due to GitHub's file size limit. Download it from Kaggle and place it in `data/paysim.csv`.
- **Data leakage warning:** The dataset documentation states that balance columns should not be used for fraud detection, since fraudulent transactions were cancelled. This project tests models with and without these columns to measure the effect.

## Tools Used
| Tool | Purpose |
|------|---------|
| PostgreSQL (SQL) | Data loading, cleaning and validation |
| Python (pandas, scikit-learn, XGBoost) | EDA, feature engineering, machine learning |
| R | Statistical hypothesis testing |
| Streamlit | Model deployment as a web app |
| Power BI | Interactive business dashboard |
| Git/GitHub | Version control |

## Project Structure
| Folder | Contents |
|--------|----------|
| `data/` | Raw and cleaned data (not tracked in git) |
| `notebooks/` | Jupyter notebooks for exploration |
| `src/` | Python scripts for cleaning and modelling |
| `sql/` | SQL cleaning and analysis queries |
| `r_analysis/` | R statistical analysis |
| `app/` | Streamlit web app |
| `dashboard/` | Power BI dashboard file |
| `screenshots/` | Output and dashboard screenshots |

## Project Progress
- [x] Day 1: Environment setup, dataset download, project structure