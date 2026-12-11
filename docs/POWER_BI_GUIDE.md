# Power BI Dashboard Guide (Windows)

Build time: about 2 to 3 hours. Save the file as `dashboard/fraud_detection_dashboard.pbix`.

## 1. Files to copy from the Mac to the Windows PC

Copy these through Google Drive or a pen drive:

| File | Used for |
|---|---|
| `data/paysim_clean.csv` (about 1 GB, 6.3M rows) | Main fact table |
| `reports/model_comparison.csv` | Model performance page |
| `reports/test_predictions.csv` | Model performance page |

Power BI Desktop handles 6.3 million rows comfortably. The first import takes a few minutes.

## 2. Import and prepare the data (Power Query)

1. **Home → Get Data → Text/CSV** → choose `paysim_clean.csv` → **Transform Data**.
2. Rename the query to `Transactions`.
3. Check the column types (click the icon left of each header):
   - Whole Number: `transaction_id`, `step`, `day_of_month`, `hour_of_day`, `is_zero_amount`, `sender_account_emptied`, `is_fraud`, `is_flagged_fraud`
   - Decimal Number: `amount` and every `*_balance_*` and `*_error` column
   - Text: `transaction_type`, `time_of_day`, `amount_band`, `sender_id`, `receiver_id`, `receiver_type`
4. **Remove columns you will not chart** to keep the file small and fast: `sender_id`, `receiver_id`, `sender_balance_error`, `receiver_balance_error`. (Right-click header → Remove.)
5. **Add Column → Conditional Column** named `Fraud Label`: if `is_fraud` equals 1 then `Fraud` else `Genuine`.
6. **Close & Apply.**
7. Repeat Get Data for `model_comparison.csv` (name it `ModelComparison`) and `test_predictions.csv` (name it `TestPredictions`).

## 3. DAX measures

Select the `Transactions` table → **New measure**, and create each of these one at a time.

```DAX
Total Transactions = COUNTROWS ( Transactions )

Fraud Transactions = SUM ( Transactions[is_fraud] )

Fraud Rate % = DIVIDE ( [Fraud Transactions], [Total Transactions] )

Total Amount = SUM ( Transactions[amount] )

Fraud Amount = CALCULATE ( [Total Amount], Transactions[is_fraud] = 1 )

Fraud Amount Share % = DIVIDE ( [Fraud Amount], [Total Amount] )

Avg Fraud Amount = CALCULATE ( AVERAGE ( Transactions[amount] ), Transactions[is_fraud] = 1 )

Avg Genuine Amount = CALCULATE ( AVERAGE ( Transactions[amount] ), Transactions[is_fraud] = 0 )

Rule Flagged Frauds =
    CALCULATE ( COUNTROWS ( Transactions ),
                Transactions[is_flagged_fraud] = 1, Transactions[is_fraud] = 1 )

Rule Recall % = DIVIDE ( [Rule Flagged Frauds], [Fraud Transactions] )

Cumulative Fraud Amount =
    CALCULATE ( [Fraud Amount],
                FILTER ( ALL ( Transactions[day_of_month] ),
                         Transactions[day_of_month] <= MAX ( Transactions[day_of_month] ) ) )
```

Format the `%` measures as Percentage (Measure tools → Format → %, 3 decimals for Fraud Rate). Format amounts as Decimal with thousands separator.

For the model page, select `TestPredictions` → New measure:

```DAX
Model Frauds Caught =
    CALCULATE ( COUNTROWS ( TestPredictions ),
                TestPredictions[is_fraud] = 1, TestPredictions[predicted_fraud] = 1 )

Model Recall % =
    DIVIDE ( [Model Frauds Caught],
             CALCULATE ( COUNTROWS ( TestPredictions ), TestPredictions[is_fraud] = 1 ) )

Model Precision % =
    DIVIDE ( [Model Frauds Caught],
             CALCULATE ( COUNTROWS ( TestPredictions ), TestPredictions[predicted_fraud] = 1 ) )
```

## 4. Design (do this first so every visual matches)

- **View → Themes → Customize current theme**: background white, accent colours **Genuine = #4C78A8 (blue)**, **Fraud = #E4572E (orange-red)**, neutral **#9AA5B1**. These match the Python and R charts, so the whole project looks like one system.
- Canvas 16:9. Leave a 20 px margin. Put a title bar at the top of every page: a text box with the page title in bold, 20 pt.
- Use the same three slicers in the same place on every page (top right): **transaction_type**, **day_of_month** (as a between slider) and **time_of_day**. Select a slicer → View → **Sync slicers** → tick all pages.

## 5. Pages and visuals

### Page 1: Executive Overview
| Visual | Fields |
|---|---|
| 5 Card visuals in a row | Total Transactions, Fraud Transactions, Fraud Rate %, Fraud Amount, Rule Recall % |
| Clustered column chart | X: `transaction_type`; Y: Fraud Transactions |
| Donut chart | Legend: `Fraud Label`; Values: Total Amount (shows fraud's share of money) |
| Line chart | X: `day_of_month`; Y: Fraud Amount and Cumulative Fraud Amount |
| Text box (insight) | "Fraud occurs only in TRANSFER and CASH_OUT. The rule-based system catches under 1% of it." |

### Page 2: Fraud Patterns
| Visual | Fields |
|---|---|
| Column chart | X: `hour_of_day`; Y: Fraud Rate % (when fraud happens) |
| Clustered bar chart | Y: `amount_band`; X: Fraud Rate % |
| Matrix (heatmap) | Rows: `time_of_day`; Columns: `transaction_type`; Values: Fraud Rate % → Format → Cell elements → Background colour → gradient white to #E4572E |
| Clustered column chart | X: `Fraud Label`; Y: Avg Fraud Amount and Avg Genuine Amount |
| 100% stacked column | X: `Fraud Label`; Legend: `sender_account_emptied`; Y: Total Transactions (the leakage pattern) |

### Page 3: Model Performance
| Visual | Fields |
|---|---|
| Table | `ModelComparison`: feature_set, model, precision, recall, f1, pr_auc |
| Clustered column chart | X: `ModelComparison[model]`; Legend: feature_set; Y: pr_auc |
| 3 Cards | Model Recall %, Model Precision %, Model Frauds Caught |
| Text box | "Leak-free XGBoost is the deployable model. Full-feature models score near 1.0 only because balance columns leak the label." |

Add the matching chart image `reports/figures/09_precision_recall_curves.png` with **Insert → Image** if you want the PR curve on this page.

## 6. Finish

1. **File → Save As** → `dashboard/fraud_detection_dashboard.pbix`.
2. Screenshot each page (Windows: **Win + Shift + S**) → save as `screenshots/dashboard_page1.png`, `_page2.png`, `_page3.png`.
3. Copy the `.pbix` and screenshots back into the project folder on the Mac and commit.

Note: if the `.pbix` is larger than 100 MB, GitHub will reject it. Then keep it out of git (add `dashboard/*.pbix` to `.gitignore`), upload it only to Google Drive, and commit the screenshots.
