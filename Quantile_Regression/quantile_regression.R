# ============================================================
# Part B - Quantile Regression
# Dataset: WineQT.csv (same data as Part A - linear regression)
# ============================================================
library(fitdistrplus)  # loads MASS, which masks dplyr::select() - load before tidyverse
library(quantreg)
library(tidyverse)
library(ggplot2)
library(tidyr)

# ============================================================
# 1. Data preparation
#    Instruction: do NOT remove outliers in this part (unlike Part A).
#    Quantile regression minimizes an absolute-value (check-function) loss,
#    which is far less sensitive to outliers than OLS's squared-error loss,
#    so there is no need to trim extreme observations here - keeping them
#    is in fact part of what makes quantile regression informative.
#    Missing values are still checked and handled if present.
# ============================================================
mydata <- read.csv("projectA/Quantile_Regression/data/WineQT.csv")
mydata <- mydata %>% select(-Id)

missing_values <- mydata %>% summarise(across(everything(), ~ sum(is.na(.))))
print("Missing values per column:")
print(missing_values)

total_missing <- sum(missing_values)
cat("Total missing values:", total_missing, "\n")

if (total_missing > 0) {
  n_before_na <- nrow(mydata)
  share_missing <- total_missing / (nrow(mydata) * ncol(mydata))
  if (share_missing < 0.01) {
    mydata <- na.omit(mydata)
    cat("Rows removed due to missing values:", n_before_na - nrow(mydata), "\n")
  } else {
    stop("Missing values are not negligible (>1%) - choose an imputation strategy before continuing.")
  }
} else {
  cat("No missing values found.\n")
}

cat("Final number of observations (no outlier removal):", nrow(mydata), "\n")

# ============================================================
# 2. Correlation matrix and correlation-based variable removal
# ============================================================
cor_matrix <- cor(mydata %>% select(-quality))

cor_long <- as.data.frame(as.table(cor_matrix))
names(cor_long) <- c("var1", "var2", "correlation")

ggplot(cor_long, aes(x = var1, y = var2, fill = correlation)) +
  geom_tile(color = "white", linewidth = 0.35) +
  geom_text(aes(label = sprintf("%.2f", correlation)), size = 2.6) +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                        midpoint = 0, limits = c(-1, 1)) +
  labs(title = "Correlation Matrix of Explanatory Variables",
       subtitle = "Pearson correlations; focus on high correlation AMONG predictors",
       x = "", y = "", fill = "correlation") +
  coord_fixed() +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

cor_pairs <- cor_long %>%
  filter(as.character(var1) < as.character(var2)) %>%
  arrange(desc(abs(correlation)))

cor_threshold <- 0.6  # lower than the 0.8 used in the lecture demo (Boston data),
                       # because none of this dataset's predictor pairs reach 0.8;
                       # 0.6 is the cutoff that actually surfaces actionable redundancy here
high_cor_pairs <- cor_pairs %>% filter(abs(correlation) > cor_threshold)
cat("\nPredictor pairs with |correlation| >", cor_threshold, ":\n")
print(high_cor_pairs)

# fixed.acidity is simultaneously correlated with pH (-0.69), density (0.68) and
# citric.acid (0.67): it is the most redundant variable in the set, since those
# three variables already carry most of the same information individually.
# free.sulfur.dioxide and total.sulfur.dioxide are correlated (0.66); total SO2
# already includes free SO2 and was the more robust/significant SO2 predictor of
# quality in Part A's linear regression, so it is kept and free SO2 is dropped.
vars_to_drop_corr <- c("fixed.acidity", "free.sulfur.dioxide")
cat("\nDropping (correlation screening):", paste(vars_to_drop_corr, collapse = ", "), "\n")

mydata_reduced <- mydata %>% select(-all_of(vars_to_drop_corr))

# ============================================================
# 3. Predictors vs. quality (graphs) + transformations
# ============================================================
data_long <- mydata_reduced %>%
  pivot_longer(cols = -quality, names_to = "variable", values_to = "value")

ggplot(data_long, aes(x = value, y = quality)) +
  geom_point(alpha = 0.25) +
  geom_smooth(method = "lm", col = "red", se = FALSE) +
  facet_wrap(~variable, scales = "free_x") +
  labs(title = "Explanatory variables vs. quality (outliers retained)")

skewness_by_var <- sapply(mydata_reduced %>% select(-quality), function(x) {
  descdist(x, graph = FALSE)$skewness
})
cat("\nSkewness of predictors (no outlier removal - notably higher than in Part A):\n")
print(sort(skewness_by_var, decreasing = TRUE))

# Variables with skewness > 1 are log-transformed (no Box-Cox, consistent with Part A).
# Without outlier removal, more variables cross this threshold than in Part A.
skewed_vars <- names(skewness_by_var[skewness_by_var > 1])
cat("\nLog-transformed (skewness > 1):", paste(skewed_vars, collapse = ", "), "\n")

mydata_tr <- mydata_reduced %>%
  mutate(
    log_chlorides = log(chlorides),
    log_residual_sugar = log(residual.sugar + 1),
    log_sulphates = log(sulphates),
    log_total_sulfur_dioxide = log(total.sulfur.dioxide)
  ) %>%
  select(-chlorides, -residual.sugar, -sulphates, -total.sulfur.dioxide)

# ============================================================
# 4. Interactions (+ centering of the variables involved, so that main
#    effects remain interpretable at the sample mean once interaction /
#    quadratic terms are added - same approach as in the lecture demo)
# ============================================================
mydata_tr <- mydata_tr %>%
  mutate(
    alcohol_c = alcohol - mean(alcohol),
    log_sulphates_c = log_sulphates - mean(log_sulphates),
    volatile_acidity_c = volatile.acidity - mean(volatile.acidity),
    log_total_sulfur_dioxide_c = log_total_sulfur_dioxide - mean(log_total_sulfur_dioxide),
    pH_c = pH - mean(pH)
  )

cat("\nInteractions used, and why:\n")
cat("1. alcohol x sulphates: alcohol and sulphates both tend to raise quality; this\n")
cat("   tests whether alcohol's effect is stronger in better-preserved (higher-sulphate) wines.\n")
cat("2. volatile.acidity x alcohol: volatile acidity lowers quality (vinegar taste); this\n")
cat("   tests whether that penalty is more/less pronounced in higher-alcohol wines.\n")
cat("3. total.sulfur.dioxide x pH: the antimicrobial/preservative effectiveness of SO2\n")
cat("   depends on pH (only the molecular form of SO2, which depends on pH, is active),\n")
cat("   so the two are expected to interact.\n")

formula_baseline <- quality ~ citric.acid + density + log_residual_sugar + log_chlorides +
  log_total_sulfur_dioxide_c + pH_c + log_sulphates_c + volatile_acidity_c + alcohol_c

formula_interaction <- update(formula_baseline, . ~ . +
  alcohol_c:log_sulphates_c + volatile_acidity_c:alcohol_c + log_total_sulfur_dioxide_c:pH_c)

formula_flexible <- update(formula_interaction, . ~ . + I(alcohol_c^2) + I(volatile_acidity_c^2))

cat("\nBaseline formula:\n"); print(formula_baseline)
cat("\nInteraction formula:\n"); print(formula_interaction)
cat("\nFlexible formula:\n"); print(formula_flexible)

# ============================================================
# 5. OLS with all explanatory variables - benchmark for comparison
#    with the quantile-regression results (no stepwise elimination here;
#    this is a reference model, not the final model of Part A)
# ============================================================
ols_baseline <- lm(formula_baseline, data = mydata_tr)
ols_interaction <- lm(formula_interaction, data = mydata_tr)
ols_flexible <- lm(formula_flexible, data = mydata_tr)

cat("\nOLS baseline summary:\n"); print(summary(ols_baseline))
cat("\nOLS interaction summary:\n"); print(summary(ols_interaction))
cat("\nOLS flexible summary:\n"); print(summary(ols_flexible))

cat("\nNested F-tests (OLS, for reference):\n")
print(anova(ols_baseline, ols_interaction))
print(anova(ols_interaction, ols_flexible))

# ============================================================
# 6. Quantile regression: several alternatives (baseline / interaction /
#    flexible), each estimated at several quantiles
# ============================================================
tau_values <- c(0.10, 0.25, 0.50, 0.75, 0.90)

qr_baseline <- rq(formula_baseline, data = mydata_tr, tau = tau_values)
qr_interaction <- rq(formula_interaction, data = mydata_tr, tau = tau_values)
qr_flexible <- rq(formula_flexible, data = mydata_tr, tau = tau_values)

cat("\nQuantile regression - flexible model, bootstrap SE:\n")
print(summary(qr_flexible, se = "boot", R = 300))

# ============================================================
# Illustrative bivariate quantile lines (as in the lecture): alcohol is the
# strongest single driver of quality (Part A) - do its OLS-vs-quantile
# slopes actually differ across the quality distribution?
# ============================================================
ggplot(mydata_tr, aes(x = alcohol, y = quality)) +
  geom_jitter(alpha = 0.25, height = 0.15, width = 0) +
  geom_smooth(aes(color = "OLS mean"), method = "lm", se = FALSE, linewidth = 1.2) +
  geom_quantile(aes(color = after_stat(as.factor(quantile))),
                quantiles = c(0.1, 0.5, 0.9), linewidth = 1.2) +
  scale_color_manual(
    name = "Fit",
    values = c("OLS mean" = "black", "0.1" = "#D55E00", "0.5" = "#009E73", "0.9" = "#0072B2"),
    breaks = c("OLS mean", "0.1", "0.5", "0.9"),
    labels = c("OLS mean", "tau = 0.10", "tau = 0.50", "tau = 0.90")
  ) +
  labs(title = "quality vs. alcohol: OLS mean vs. quantile fits",
       x = "alcohol", y = "quality (jittered)") +
  theme_minimal()

# ============================================================
# 7. Coefficient paths across quantiles (with bootstrap confidence bands)
# ============================================================
tau_grid <- seq(0.05, 0.95, by = 0.05)

qr_grid <- rq(formula_flexible, data = mydata_tr, tau = tau_grid)
coef_path <- as.data.frame(t(coef(qr_grid)))
coef_path$tau <- tau_grid
coef_long <- coef_path %>% pivot_longer(cols = -tau, names_to = "variable", values_to = "coefficient")

key_vars <- c("alcohol_c", "log_sulphates_c", "volatile_acidity_c", "pH_c",
              "log_total_sulfur_dioxide_c", "alcohol_c:log_sulphates_c",
              "volatile_acidity_c:alcohol_c", "log_total_sulfur_dioxide_c:pH_c")

ols_ref <- data.frame(variable = names(coef(ols_flexible)), ols_coefficient = as.numeric(coef(ols_flexible))) %>%
  filter(variable %in% key_vars)

ggplot(coef_long %>% filter(variable %in% key_vars), aes(x = tau, y = coefficient)) +
  geom_line(linewidth = 1) +
  geom_point(size = 1.4) +
  geom_hline(data = ols_ref, aes(yintercept = ols_coefficient), linetype = "dashed") +
  facet_wrap(~variable, scales = "free_y") +
  labs(title = "Quantile regression coefficient paths",
       subtitle = "Dashed line = OLS coefficient (flexible model)",
       x = "tau", y = "coefficient") +
  theme_minimal()

# Bootstrap SE + 95% CI at each tau, for the key variables
coef_ci_list <- lapply(tau_grid, function(tau_now) {
  m <- rq(formula_flexible, data = mydata_tr, tau = tau_now)
  s <- summary(m, se = "boot", R = 100)
  cm <- as.data.frame(s$coefficients)
  cm$variable <- rownames(cm)
  cm$tau <- tau_now
  names(cm)[1:4] <- c("estimate", "std_error", "t_value", "p_value")
  cm
})
coef_ci_df <- do.call(rbind, coef_ci_list) %>%
  filter(variable %in% key_vars) %>%
  mutate(
    ci_low = estimate - 1.96 * std_error,
    ci_high = estimate + 1.96 * std_error,
    significant_5pct = ifelse(p_value < 0.05, "Significant at 5%", "Not significant at 5%")
  )

ggplot(coef_ci_df, aes(x = tau, y = estimate)) +
  geom_hline(yintercept = 0, linetype = "dotted", color = "gray35") +
  geom_hline(data = ols_ref, aes(yintercept = ols_coefficient), linetype = "dashed") +
  geom_ribbon(aes(ymin = ci_low, ymax = ci_high), fill = "#9ECAE1", alpha = 0.45) +
  geom_line(color = "#08519C", linewidth = 1) +
  geom_point(aes(shape = significant_5pct), color = "#CB181D", size = 2) +
  scale_shape_manual(values = c("Significant at 5%" = 16, "Not significant at 5%" = 1)) +
  facet_wrap(~variable, scales = "free_y") +
  labs(title = "Quantile regression coefficient paths with 95% confidence bands",
       subtitle = "Dashed = OLS; dotted = zero; shaded = approx. 95% CI",
       x = "tau", y = "coefficient", shape = "Inference") +
  theme_minimal() + theme(legend.position = "bottom")

# ============================================================
# 8. Statistical tests for dropping unnecessary predictors
# ============================================================
cat("\nTest 1: are baseline coefficients equal across quantiles? (Wald)\n")
print(anova(qr_baseline, test = "Wald"))

# Nested-model Wald tests (baseline vs. interaction; interaction vs. flexible).
# quantreg's anova.rq only performs a valid nested-model test when both fits
# share a SINGLE common tau (per the documentation: "the fitted objects all
# have the same specified quantile"). Comparing two multi-tau ("rqs") fits
# with different formulas, as in the lecture script, does not trigger this
# comparison - it silently re-runs the equality-of-slopes test on the first
# object instead (verified: the two calls returned identical statistics to
# Test 1). The correct approach, used here, is to repeat the nested test
# separately at each tau of interest - which is also more informative, since
# a term can matter at one quantile and not another.
cat("\nTest 2: baseline vs. interaction quantile model (Wald), by tau\n")
for (tau in tau_values) {
  cat("\ntau =", tau, "\n")
  print(anova(rq(formula_baseline, data = mydata_tr, tau = tau),
              rq(formula_interaction, data = mydata_tr, tau = tau), test = "Wald"))
}

cat("\nTest 3: interaction vs. flexible quantile model (Wald), by tau\n")
for (tau in tau_values) {
  cat("\ntau =", tau, "\n")
  print(anova(rq(formula_interaction, data = mydata_tr, tau = tau),
              rq(formula_flexible, data = mydata_tr, tau = tau), test = "Wald"))
}

# Terms that are never significant at 5% anywhere on the tau grid are
# candidates for removal from the flexible model.
sig_summary <- coef_ci_df %>%
  group_by(variable) %>%
  summarise(pct_significant = mean(p_value < 0.05), .groups = "drop") %>%
  arrange(pct_significant)
cat("\nShare of quantiles (tau grid) where each key term is significant at 5%:\n")
print(sig_summary)

never_significant <- sig_summary %>% filter(pct_significant == 0) %>% pull(variable)
cat("\nTerms never significant across the tau grid:", paste(never_significant, collapse = ", "), "\n")

# Build a trimmed flexible model without those terms, as an additional
# candidate for the final model-selection step below.
if (length(never_significant) > 0) {
  formula_trimmed <- as.formula(
    paste("quality ~", paste(setdiff(all.vars(formula_flexible)[-1], never_significant), collapse = " + "))
  )
} else {
  formula_trimmed <- formula_flexible
}
cat("\nTrimmed formula:\n"); print(formula_trimmed)

qr_trimmed <- rq(formula_trimmed, data = mydata_tr, tau = tau_values)

# ============================================================
# 9. Model selection: in-sample check loss / pseudo-R1, and out-of-sample
#    (train/test) check loss + coverage
# ============================================================
check_loss <- function(y, yhat, tau) {
  u <- y - yhat
  mean(ifelse(u >= 0, tau * u, (tau - 1) * u))
}
pseudo_r1 <- function(y, yhat, tau) {
  null_pred <- as.numeric(quantile(y, probs = tau, type = 7))
  1 - check_loss(y, yhat, tau) / check_loss(y, rep(null_pred, length(y)), tau)
}

model_list <- list(Baseline = formula_baseline, Interaction = formula_interaction,
                    Flexible = formula_flexible, Trimmed = formula_trimmed)

fit_table <- data.frame()
for (tau in tau_values) {
  for (mname in names(model_list)) {
    pred <- as.numeric(predict(rq(model_list[[mname]], data = mydata_tr, tau = tau)))
    fit_table <- rbind(fit_table, data.frame(
      tau = tau, model = mname,
      check_loss = check_loss(mydata_tr$quality, pred, tau),
      pseudo_R1 = pseudo_r1(mydata_tr$quality, pred, tau)
    ))
  }
}
cat("\nIn-sample model fit table:\n")
print(fit_table)

ggplot(fit_table, aes(x = tau, y = check_loss, color = model, group = model)) +
  geom_line(linewidth = 1) + geom_point(size = 2) +
  labs(title = "In-sample check loss by model and quantile") +
  theme_minimal()

# ---- Out-of-sample (train/test) validation ----
set.seed(123)
train_index <- sample(seq_len(nrow(mydata_tr)), size = floor(0.7 * nrow(mydata_tr)))
train_data <- mydata_tr[train_index, ]
test_data <- mydata_tr[-train_index, ]

validation_table <- data.frame()
for (tau in tau_values) {
  for (mname in names(model_list)) {
    m <- rq(model_list[[mname]], data = train_data, tau = tau)
    pred <- as.numeric(predict(m, newdata = test_data))
    validation_table <- rbind(validation_table, data.frame(
      tau = tau, model = mname,
      test_check_loss = check_loss(test_data$quality, pred, tau),
      test_coverage = mean(test_data$quality <= pred)
    ))
  }
}
validation_table$coverage_error <- validation_table$test_coverage - validation_table$tau
cat("\nOut-of-sample validation table:\n")
print(validation_table)

ggplot(validation_table, aes(x = tau, y = test_check_loss, color = model, group = model)) +
  geom_line(linewidth = 1) + geom_point(size = 2) +
  labs(title = "Out-of-sample check loss by model and quantile",
       subtitle = "Lower is better; compare models within the same tau") +
  theme_minimal()

best_per_tau <- validation_table %>%
  group_by(tau) %>%
  slice_min(test_check_loss, n = 1) %>%
  select(tau, model, test_check_loss, test_coverage)
cat("\nBest model per quantile (lowest out-of-sample check loss):\n")
print(best_per_tau)

avg_by_model <- validation_table %>%
  group_by(model) %>%
  summarise(mean_test_check_loss = mean(test_check_loss),
            mean_abs_coverage_error = mean(abs(coverage_error)), .groups = "drop") %>%
  arrange(mean_test_check_loss)
cat("\nAverage out-of-sample performance by model (across all tau):\n")
print(avg_by_model)

# ============================================================
# 10. OLS vs. quantile regression: discussion
# ============================================================
# Data: n = 1143, no outlier removal (as instructed - the check-function loss
# of quantile regression is far less sensitive to outliers than OLS's squared
# loss, so trimming observations is unnecessary and would throw away exactly
# the information quantile regression is best suited to use).
#
# OLS benchmark: R^2 rises only modestly across specifications - baseline
# 0.379, +interactions 0.386, +quadratics 0.392 - but both nested F-tests are
# significant (baseline->interaction p=0.0053; interaction->flexible
# p=0.0027). OLS therefore says the extra terms matter overall, but gives no
# sense of WHERE in the distribution of quality they matter.
#
# Quantile regression fills in exactly that gap:
#   - Test 1 (equality of slopes across tau, baseline model): F = 15.44,
#     p < 2.2e-16. This is strong, direct evidence that the relationship
#     between the predictors and quality is NOT the same at low, median and
#     high conditional quality - i.e. a single OLS mean effect is
#     genuinely misleading here, not just a simplification.
#   - Test 2 (interaction terms jointly significant, tested separately at
#     each tau): significant at every quantile tested (tau=0.10 p=1.3e-4,
#     0.25 p<2.2e-16, 0.50 p=0.037, 0.75 p=2.2e-4, 0.90 p=1.3e-5). The
#     alcohol x sulphates and volatile.acidity x alcohol interactions are
#     consistently useful across the whole quality distribution.
#   - Test 3 (quadratic terms jointly significant, by tau): significant at
#     tau=0.10 (p=0.044), 0.50 (p=0.040) and especially 0.75 (p<0.001), but
#     NOT at tau=0.25 (p=0.993) or tau=0.90 (p=0.671). The nonlinearity in
#     alcohol's and volatile acidity's effects is concentrated in the lower-
#     middle-to-upper-middle part of the quality distribution and essentially
#     absent at the tails - a pattern invisible to OLS, which only reports
#     one (small, averaged-out) quadratic effect for the whole sample.
#   - Individual-coefficient bootstrap significance across a dense grid of
#     19 quantiles confirms alcohol, sulphates and volatile acidity as the
#     most robust predictors (significant at ~90% of quantiles), while pH
#     and total SO2 are significant at roughly a third to half of quantiles,
#     and the interaction terms are significant mainly at low-to-median
#     quantiles and fade out at the top of the distribution - no single term
#     was found completely unnecessary, so the "Trimmed" model coincides
#     with the "Flexible" model here.
#
# Model selection (out-of-sample check loss and coverage, 70/30 split):
# averaged across all five quantiles, the Flexible/Trimmed specification has
# both the lowest mean test check loss (0.170) and the best-calibrated
# coverage (mean |coverage error| = 0.021), compared with Interaction
# (0.170 / 0.023) and Baseline (0.172 / 0.088). Baseline nominally has the
# lowest check loss at the two extreme quantiles (tau=0.10 and 0.90), but at
# tau=0.10 its empirical coverage is badly miscalibrated (42.6% of test
# observations fall below the predicted 10th quantile, vs. a target of 10%),
# while Interaction/Flexible/Trimmed are well calibrated there (~8-10%). This
# is exactly the caution taught in the lecture: check loss and coverage must
# be read together, and by that combined standard the Flexible/Trimmed model
# is the most reliable choice overall, even though no single model dominates
# at every quantile - itself a substantive quantile-regression finding.
#
# Connection to Part A: the linear-regression analysis found statistically
# significant heteroscedasticity in the OLS residuals (Breusch-Pagan
# p = 0.0034) that could not be resolved by WLS. Test 1 above offers a
# structural explanation for that finding: if the true slopes of total SO2,
# pH, alcohol and its interactions genuinely change across the conditional
# quality distribution (as they do here), then any single-slope linear model
# will systematically under- or over-predict in different parts of that
# distribution, which shows up precisely as heteroscedasticity in its
# residuals. Quantile regression does not just describe this pattern after
# the fact - it estimates it directly, which is why it is the more
# appropriate tool for a variable like quality, whose relationship with the
# wine's physicochemical properties is not adequately summarized by a single
# conditional mean.
