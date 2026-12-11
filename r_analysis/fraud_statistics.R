# =============================================================================
# fraud_statistics.R
# Digital Payment Fraud Detection | Author: Sharmistha Mazumdar
#
# PURPOSE
#   Step 4 of the pipeline: statistical hypothesis testing in R.
#   EDA charts SHOW differences between fraud and genuine transactions;
#   hypothesis tests PROVE whether those differences are real or just chance.
#
# WHY R?
#   R was built by statisticians. Its test functions (chisq.test, wilcox.test,
#   prop.test, glm) print complete, publication-style results in one line,
#   and data.table reads millions of rows in seconds.
#
# HOW TO RUN
#   Option A (RStudio): open this file, set the working directory to the
#            project folder (Session > Set Working Directory > Choose Directory),
#            then click "Source".
#   Option B (Terminal, from the project folder):
#            Rscript r_analysis/fraud_statistics.R
#
# OUTPUTS
#   r_analysis/r_results.txt          full printed results
#   r_analysis/r_amount_boxplot.png   amount by class
#   r_analysis/r_odds_ratios.png      logistic regression odds ratios
# =============================================================================

# ---- 0. Packages ------------------------------------------------------------
# data.table: very fast CSV reading and grouping. Installed automatically once.
if (!requireNamespace("data.table", quietly = TRUE)) {
  install.packages("data.table", repos = "https://cloud.r-project.org")
}
library(data.table)

set.seed(42)   # reproducible random sampling

# Everything printed from here on goes both to the console and to a text file
dir.create("r_analysis", showWarnings = FALSE)
sink("r_analysis/r_results.txt", split = TRUE)

cat("=====================================================================\n")
cat(" STATISTICAL ANALYSIS OF PAYMENT FRAUD (R)\n")
cat("=====================================================================\n")

# ---- 1. Load the cleaned data (output of sql/01_load_and_clean.sql) ---------
dt <- fread("data/paysim_clean.csv",
            select = c("transaction_type", "amount", "hour_of_day",
                       "sender_account_emptied", "is_fraud"))
cat(sprintf("Rows loaded: %s\n", format(nrow(dt), big.mark = ",")))

# Significance level: we reject the null hypothesis when p < 0.05
alpha <- 0.05
verdict <- function(p) if (p < alpha) "REJECT H0 (significant)" else "FAIL TO REJECT H0"

# ---- TEST 1: Is fraud related to transaction type? (Chi-square test) --------
cat("\n---------------------------------------------------------------------\n")
cat("TEST 1: Chi-square test of independence\n")
cat("H0: transaction type and fraud are independent\n")
cat("H1: the fraud rate depends on the transaction type\n")
cat("---------------------------------------------------------------------\n")
tab_type <- table(dt$transaction_type, dt$is_fraud)
print(tab_type)
chi1 <- suppressWarnings(chisq.test(tab_type))
print(chi1)
# Cramer's V measures HOW STRONG the association is (0 = none, 1 = perfect).
# With millions of rows, almost everything is "significant", so effect size matters.
cramers_v <- sqrt(chi1$statistic / (sum(tab_type) * (min(dim(tab_type)) - 1)))
cat(sprintf("Cramer's V = %.3f  |  Verdict: %s\n", cramers_v, verdict(chi1$p.value)))

# From here on, analyse only the types where fraud occurs
risk <- dt[transaction_type %in% c("TRANSFER", "CASH_OUT")]

# ---- TEST 2: Are fraud amounts larger? (Mann-Whitney / Wilcoxon) -----------
cat("\n---------------------------------------------------------------------\n")
cat("TEST 2: Wilcoxon rank-sum (Mann-Whitney U) test, TRANSFER + CASH_OUT\n")
cat("H0: fraud and genuine amounts come from the same distribution\n")
cat("H1: fraud amounts tend to be LARGER\n")
cat("Why non-parametric? Amounts are heavily right-skewed, so a t-test's\n")
cat("normality assumption fails. Wilcoxon compares ranks instead of means.\n")
cat("---------------------------------------------------------------------\n")
print(risk[, .(n = .N, mean = round(mean(amount)), median = round(median(amount))),
           by = .(class = ifelse(is_fraud == 1, "Fraud", "Genuine"))])
# Wilcoxon on millions of rows is slow, so test a random sample of genuine
# transactions (100k) against ALL frauds: still enormous statistical power.
fraud_amt   <- risk[is_fraud == 1, amount]
genuine_amt <- risk[is_fraud == 0, amount]
genuine_amt <- sample(genuine_amt, min(100000, length(genuine_amt)))
w <- wilcox.test(fraud_amt, genuine_amt, alternative = "greater")
print(w)
# Effect size: probability that a random fraud is larger than a random genuine
auc_effect <- w$statistic / (length(fraud_amt) * length(genuine_amt))
cat(sprintf("P(fraud amount > genuine amount) = %.3f  |  Verdict: %s\n",
            auc_effect, verdict(w$p.value)))

cat("\nFor comparison, Welch t-test on log(amount) (log makes it closer to normal):\n")
print(t.test(log1p(fraud_amt), log1p(genuine_amt), alternative = "greater"))

# ---- TEST 3: Is fraud more common at night? (Two-proportion z-test) --------
cat("\n---------------------------------------------------------------------\n")
cat("TEST 3: Two-proportion test, night (00-05) vs day (06-23)\n")
cat("H0: the fraud rate at night equals the fraud rate during the day\n")
cat("H1: the fraud rates differ\n")
cat("---------------------------------------------------------------------\n")
dt[, period := ifelse(hour_of_day <= 5, "Night", "Day")]
night <- dt[, .(frauds = sum(is_fraud), n = .N), by = period][order(period)]
night[, fraud_rate_pct := round(100 * frauds / n, 4)]
print(night)
p3 <- prop.test(night$frauds, night$n)
print(p3)
cat(sprintf("Verdict: %s\n", verdict(p3$p.value)))

# ---- TEST 4: Logistic regression: effect of each factor --------------------
cat("\n---------------------------------------------------------------------\n")
cat("TEST 4: Logistic regression (glm) on TRANSFER + CASH_OUT\n")
cat("Model: is_fraud ~ log(amount) + night + type   (leak-free features only)\n")
cat("Sampling: ALL frauds + 200,000 random genuine rows (case-control design).\n")
cat("This changes the intercept but NOT the odds ratios, which is what we interpret.\n")
cat("---------------------------------------------------------------------\n")
model_data <- rbind(risk[is_fraud == 1],
                    risk[is_fraud == 0][sample(.N, min(.N, 200000))])
model_data[, `:=`(log_amount = log1p(amount),
                  night      = as.integer(hour_of_day <= 5),
                  is_transfer = as.integer(transaction_type == "TRANSFER"))]
logit <- glm(is_fraud ~ log_amount + night + is_transfer,
             data = model_data, family = binomial)
print(summary(logit))

# Odds ratio = exp(coefficient): how many times the odds of fraud multiply
odds <- data.frame(
  term = names(coef(logit)),
  odds_ratio = exp(coef(logit)),
  ci_low  = exp(confint.default(logit)[, 1]),
  ci_high = exp(confint.default(logit)[, 2]),
  p_value = coef(summary(logit))[, 4]
)
odds <- odds[odds$term != "(Intercept)", ]
cat("\nOdds ratios with 95% confidence intervals:\n")
print(format(odds, digits = 3), row.names = FALSE)
cat("\nReading example: an odds ratio of 2.0 for 'night' means a night transaction\n")
cat("has twice the odds of being fraud, holding the other factors constant.\n")

# ---- Leakage check: why balance columns are left out of the model ----------
cat("\nLeakage check: 'sender account emptied' (a balance-based feature) vs fraud:\n")
print(round(100 * prop.table(table(emptied = risk$sender_account_emptied,
                                   fraud = risk$is_fraud), margin = 2), 2))
cat("97.6% of frauds empty the sender's account vs 42.7% of genuine transactions:\n")
cat("a very strong signal, but one that exists only because fraudulent transactions\n")
cat("were cancelled (dataset authors' warning). It is therefore treated as possible\n")
cat("DATA LEAKAGE and tested in train_model.py by comparing models with and without it.\n")

sink()   # stop writing to the text file

# ---- Plots ---------------------------------------------------------------
png("r_analysis/r_amount_boxplot.png", width = 900, height = 600, res = 120)
boxplot(log10(amount + 1) ~ ifelse(is_fraud == 1, "Fraud", "Genuine"),
        data = rbind(risk[is_fraud == 1], risk[is_fraud == 0][sample(.N, min(.N, 100000))]),
        col = c("#E4572E", "#4C78A8"), outline = FALSE,
        xlab = "", ylab = "log10(amount)  (5 = 100K, 6 = 1M)",
        main = "Transaction amount by class (TRANSFER + CASH_OUT)")
dev.off()

png("r_analysis/r_odds_ratios.png", width = 900, height = 600, res = 120)
par(mar = c(5, 12, 4, 2))
ord <- order(odds$odds_ratio)
plot(odds$odds_ratio[ord], seq_along(ord), log = "x", pch = 19, col = "#E4572E",
     xlim = range(c(odds$ci_low, odds$ci_high)), yaxt = "n",
     xlab = "Odds ratio (log scale), 1 = no effect", ylab = "",
     main = "Logistic regression: odds ratios with 95% CI")
segments(odds$ci_low[ord], seq_along(ord), odds$ci_high[ord], seq_along(ord), lwd = 2)
axis(2, at = seq_along(ord), labels = odds$term[ord], las = 1)
abline(v = 1, lty = 2, col = "grey50")
dev.off()

cat("\nDone. Results in r_analysis/r_results.txt, plots in r_analysis/*.png\n")
