# ============================================================
# Part B - Quantile Regression
# Dataset: WineQT.csv (same data as Part A - linear regression)
# Dependent variable: alcohol (continuous), not quality (discrete 3-8) - see
# Part A for the rationale. density is excluded a priori as a candidate
# predictor for the same reason as in Part A: it is a near-deterministic
# function of alcohol and dissolved solids, so including it would reproduce
# the near-tautological-regression issue found (and excluded) with
# close ~ open/high/low in the stock panel-data part of this project.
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
mydata <- mydata %>% select(-Id, -density, -quality)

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
#    Iterative rule (same spirit as the VIF loop in Part A, applied to pairwise
#    correlation since VIF isn't used in Part B): while any pair of surviving
#    predictors has |r| > threshold, drop whichever predictor appears in the
#    most such pairs, then recompute.
# ============================================================
cor_matrix <- cor(mydata %>% select(-alcohol))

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

cor_threshold <- 0.6  # lower than the 0.8 used in the lecture demo (Boston data),
                       # because none of this dataset's predictor pairs reach 0.8;
                       # 0.6 is the cutoff that actually surfaces actionable redundancy here

mydata_reduced <- mydata
vars_dropped_corr <- c()
repeat {
  cm <- cor(mydata_reduced %>% select(-alcohol))
  cl <- as.data.frame(as.table(cm))
  names(cl) <- c("var1", "var2", "correlation")
  pairs_high <- cl %>%
    filter(as.character(var1) < as.character(var2), abs(correlation) > cor_threshold) %>%
    arrange(desc(abs(correlation)))
  if (nrow(pairs_high) == 0) break
  cat("\nPredictor pairs with |correlation| >", cor_threshold, ":\n")
  print(pairs_high)
  tbl <- table(c(as.character(pairs_high$var1), as.character(pairs_high$var2)))
  var_to_drop <- names(which.max(tbl))
  cat("Dropping (most redundant):", var_to_drop, "\n")
  vars_dropped_corr <- c(vars_dropped_corr, var_to_drop)
  mydata_reduced <- mydata_reduced %>% select(-all_of(var_to_drop))
}
cat("\nVariables dropped by correlation screening:", paste(vars_dropped_corr, collapse = ", "), "\n")
cat("Remaining predictors:", paste(setdiff(names(mydata_reduced), "alcohol"), collapse = ", "), "\n")

# ============================================================
# 3. Predictors vs. alcohol (graphs) + transformations
# ============================================================
data_long <- mydata_reduced %>%
  pivot_longer(cols = -alcohol, names_to = "variable", values_to = "value")

ggplot(data_long, aes(x = value, y = alcohol)) +
  geom_point(alpha = 0.25) +
  geom_smooth(method = "lm", col = "red", se = FALSE) +
  facet_wrap(~variable, scales = "free_x") +
  labs(title = "Explanatory variables vs. alcohol (outliers retained)")

skewness_by_var <- sapply(mydata_reduced %>% select(-alcohol), function(x) {
  descdist(x, graph = FALSE)$skewness
})
cat("\nSkewness of predictors (no outlier removal):\n")
print(sort(skewness_by_var, decreasing = TRUE))

# Variables with skewness > 1 are log-transformed (no Box-Cox, consistent with Part A).
skewed_vars <- names(skewness_by_var[skewness_by_var > 1])
cat("\nLog-transformed (skewness > 1):", paste(skewed_vars, collapse = ", "), "\n")

mydata_tr <- mydata_reduced
if ("chlorides" %in% skewed_vars) {
  mydata_tr$log_chlorides <- log(mydata_tr$chlorides)
  mydata_tr$chlorides <- NULL
}
if ("residual.sugar" %in% skewed_vars) {
  mydata_tr$log_residual_sugar <- log(mydata_tr$residual.sugar + 1)
  mydata_tr$residual.sugar <- NULL
}
if ("sulphates" %in% skewed_vars) {
  mydata_tr$log_sulphates <- log(mydata_tr$sulphates)
  mydata_tr$sulphates <- NULL
}
if ("total.sulfur.dioxide" %in% skewed_vars) {
  mydata_tr$log_total_sulfur_dioxide <- log(mydata_tr$total.sulfur.dioxide)
  mydata_tr$total.sulfur.dioxide <- NULL
}
if ("free.sulfur.dioxide" %in% skewed_vars) {
  mydata_tr$log_free_sulfur_dioxide <- log(mydata_tr$free.sulfur.dioxide)
  mydata_tr$free.sulfur.dioxide <- NULL
}
if ("fixed.acidity" %in% skewed_vars) {
  mydata_tr$log_fixed_acidity <- log(mydata_tr$fixed.acidity)
  mydata_tr$fixed.acidity <- NULL
}

# ============================================================
# 4. Interactions (+ centering of the variables involved, so that main
#    effects remain interpretable at the sample mean once interaction /
#    quadratic terms are added - same approach as in the lecture demo).
#    alcohol is now the response, so it can no longer be used as an
#    interaction ingredient - these replace the old alcohol-based ones with
#    the same interactions introduced for this reason in Part A, kept
#    conditional on the ingredient variables having survived screening above.
# ============================================================
center_if_present <- function(df, var) {
  if (var %in% names(df)) df[[paste0(var, "_c")]] <- df[[var]] - mean(df[[var]])
  df
}
for (v in c("log_sulphates", "volatile.acidity", "log_total_sulfur_dioxide", "pH", "citric.acid")) {
  mydata_tr <- center_if_present(mydata_tr, v)
}

cat("\nInteractions used, and why:\n")
cat("1. log_residual_sugar x total SO2: heavier sulfiting is typically applied to\n")
cat("   sweeter (higher residual-sugar) wines to prevent secondary fermentation - links\n")
cat("   leftover sugar to how the wine was sulfited, same interaction used in Part A.\n")
cat("2. total SO2 x pH: the antimicrobial/preservative effectiveness of SO2 depends on\n")
cat("   pH (only the molecular form of SO2, which depends on pH, is active).\n")
cat("3. citric.acid x volatile.acidity: both are acids; tests whether the (negative,\n")
cat("   vinegar-like) association of volatile acidity depends on the wine's citric-acid profile.\n")

main_effect_candidates <- c("fixed.acidity", "log_fixed_acidity", "citric.acid_c",
                             "log_residual_sugar", "log_chlorides",
                             "log_total_sulfur_dioxide_c", "pH_c",
                             "log_sulphates_c", "volatile.acidity_c")
baseline_terms <- intersect(main_effect_candidates, names(mydata_tr))
formula_baseline <- as.formula(paste("alcohol ~", paste(baseline_terms, collapse = " + ")))

interaction_terms <- c()
if (all(c("log_residual_sugar", "log_total_sulfur_dioxide_c") %in% names(mydata_tr))) {
  interaction_terms <- c(interaction_terms, "log_residual_sugar:log_total_sulfur_dioxide_c")
}
if (all(c("log_total_sulfur_dioxide_c", "pH_c") %in% names(mydata_tr))) {
  interaction_terms <- c(interaction_terms, "log_total_sulfur_dioxide_c:pH_c")
}
if (all(c("citric.acid_c", "volatile.acidity_c") %in% names(mydata_tr))) {
  interaction_terms <- c(interaction_terms, "citric.acid_c:volatile.acidity_c")
}
formula_interaction <- as.formula(paste("alcohol ~", paste(c(baseline_terms, interaction_terms), collapse = " + ")))

quad_terms <- intersect(c("volatile.acidity_c", "pH_c"), names(mydata_tr))
quad_terms_formula <- paste0("I(", quad_terms, "^2)")
formula_flexible <- as.formula(paste("alcohol ~",
  paste(c(baseline_terms, interaction_terms, quad_terms_formula), collapse = " + ")))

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
# Illustrative bivariate quantile lines (as in the lecture): which raw
# predictor is the strongest single driver of alcohol? Use whichever of
# residual sugar / total SO2 has the largest |OLS coefficient| in the
# baseline model as the illustrative x-axis variable.
# ============================================================
illustrative_var <- "log_residual_sugar"
if (illustrative_var %in% names(mydata_tr)) {
  ggplot(mydata_tr, aes(x = .data[[illustrative_var]], y = alcohol)) +
    geom_point(alpha = 0.25) +
    geom_smooth(aes(color = "OLS mean"), method = "lm", se = FALSE, linewidth = 1.2) +
    geom_quantile(aes(color = after_stat(as.factor(quantile))),
                  quantiles = c(0.1, 0.5, 0.9), linewidth = 1.2) +
    scale_color_manual(
      name = "Fit",
      values = c("OLS mean" = "black", "0.1" = "#D55E00", "0.5" = "#009E73", "0.9" = "#0072B2"),
      breaks = c("OLS mean", "0.1", "0.5", "0.9"),
      labels = c("OLS mean", "tau = 0.10", "tau = 0.50", "tau = 0.90")
    ) +
    labs(title = paste("alcohol vs.", illustrative_var, ": OLS mean vs. quantile fits"),
         x = illustrative_var, y = "alcohol") +
    theme_minimal()
}

# ============================================================
# 7. Coefficient paths across quantiles (with bootstrap confidence bands)
# ============================================================
tau_grid <- seq(0.05, 0.95, by = 0.05)

qr_grid <- rq(formula_flexible, data = mydata_tr, tau = tau_grid)
coef_path <- as.data.frame(t(coef(qr_grid)))
coef_path$tau <- tau_grid
coef_long <- coef_path %>% pivot_longer(cols = -tau, names_to = "variable", values_to = "coefficient")

key_vars <- c(baseline_terms, interaction_terms, quad_terms_formula)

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

# Nested-model Wald tests (baseline vs. interaction; interaction vs. flexible),
# repeated separately at each tau (see Part B lecture-vs-package note: anova.rq
# only validly compares two fits sharing a single common tau).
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

if (length(never_significant) > 0) {
  # Use term LABELS (attr(terms(...), "term.labels")), not all.vars(): the
  # latter collapses interactions/quadratics down to their bare constituent
  # variable names and would silently drop the surviving term structure
  # (e.g. I(pH_c^2)) instead of removing only the flagged never-significant
  # terms.
  flexible_term_labels <- attr(terms(formula_flexible), "term.labels")
  trimmed_terms <- setdiff(flexible_term_labels, never_significant)
  formula_trimmed <- as.formula(paste("alcohol ~", paste(trimmed_terms, collapse = " + ")))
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
      check_loss = check_loss(mydata_tr$alcohol, pred, tau),
      pseudo_R1 = pseudo_r1(mydata_tr$alcohol, pred, tau)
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
      test_check_loss = check_loss(test_data$alcohol, pred, tau),
      test_coverage = mean(test_data$alcohol <= pred)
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
# See report/results.json (generated by report/generate_report_assets.R) and
# the accompanying Word report for the final numeric results and discussion
# under this alcohol-as-response specification.
