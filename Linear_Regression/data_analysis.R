library(corrplot)
library(lmtest)
library(sandwich)
library(fitdistrplus)  # loads MASS, which masks dplyr::select() - load before tidyverse
library(tseries)
library(tidyverse)
library(ggplot2)
library(tidyr)

# ============================================================
# 1. Load data + handle missing values + remove outliers
# ============================================================
mydata <- read.csv("projectA/Linear_Regression/data/WineQT.csv")

# remove ID column (not informative)
mydata <- mydata %>% select(-Id)

# ---- Dependent variable: alcohol (not quality) ----
# quality is a discrete/ordinal score (integer values 3-8) - too coarse to
# satisfy the "continuous dependent variable" requirement. alcohol (%) is a
# genuinely continuous physicochemical measurement, so it is used as the
# response instead.
#
# density is dropped as a CANDIDATE PREDICTOR from the very start (before any
# correlation/VIF screening), not because of a correlation finding but
# because of what density physically IS: it is a near-deterministic function
# of alcohol content and dissolved solids (alcohol is less dense than water,
# sugar/other solutes are denser) - i.e. close to definitionally linked to
# alcohol rather than a genuinely independent explanatory variable. Using it
# here would reproduce the same near-tautological-regression problem that was
# found (and excluded for the same reason) with close ~ open/high/low in the
# stock panel-data part of this project. quality is also excluded as a
# candidate predictor, since it is not continuous and was the original
# (now replaced) response variable.
mydata <- mydata %>% select(-density, -quality)

# ---- Missing values ----
missing_values <- mydata %>%
  summarise(across(everything(), ~ sum(is.na(.))))

print("Missing values per column:")
print(missing_values)

total_missing <- sum(missing_values)
cat("Total missing values:", total_missing, "\n")

if (total_missing > 0) {
  n_before_na <- nrow(mydata)
  share_missing <- total_missing / (nrow(mydata) * ncol(mydata))
  if (share_missing < 0.01) {
    # negligible amount -> omit the affected rows
    mydata <- na.omit(mydata)
    cat("Rows removed due to missing values:", n_before_na - nrow(mydata), "\n")
  } else {
    stop("Missing values are not negligible (>1%) - choose an imputation strategy before continuing.")
  }
} else {
  cat("No missing values found.\n")
}

# ---- Outlier detection (Z-score method) ----
# only numeric predictors (excluding target)
features <- mydata %>%
  select(-alcohol)

# compute z-scores
z_scores <- scale(features)

# count rows before cleaning
n_before <- nrow(mydata)

# keep only rows where ALL values are within 3 std
keep_rows <- apply(abs(z_scores) < 3, 1, all)

mydata_clean <- mydata[keep_rows, ]

# report removal
n_after <- nrow(mydata_clean)

cat("Rows before:", n_before, "\n")
cat("Rows after :", n_after, "\n")
cat("Removed    :", n_before - n_after, "\n")

# ============================================================
# 2. Normality of the dependent variable (alcohol)
# ============================================================
par(mfrow = c(1, 1))

hist(mydata_clean$alcohol, main = "Distribution of alcohol", xlab = "alcohol (%)", breaks = 20)
qqnorm(mydata_clean$alcohol)
qqline(mydata_clean$alcohol, col = "red")

descdist(mydata_clean$alcohol, discrete = FALSE)
shapiro.test(mydata_clean$alcohol)
jarque.bera.test(mydata_clean$alcohol)
# Unlike quality, alcohol is a genuinely continuous measurement, so a
# reasonably close-to-normal distribution is plausible here (though skewed:
# fermentation tends to produce a right-skewed alcohol distribution with a
# floor and a long right tail toward stronger wines).

# ============================================================
# Train / Test split (done before any further modeling step so that
# variable selection, transformations and the final model are all
# evaluated out-of-sample, as done in the course example)
# ============================================================
set.seed(125)
train.size <- floor(nrow(mydata_clean) * 0.7)
train.index <- sample(1:nrow(mydata_clean), train.size, replace = FALSE)
train.set <- mydata_clean[train.index, ]
test.set  <- mydata_clean[-train.index, ]

# ============================================================
# 3. Correlation matrix (train set only, to avoid leaking test-set
# information into variable-selection decisions) + correlation-based
# variable removal (per the guidelines: "presenting the correlation matrix
# AND dropping variables" is its own step, separate from the VIF check
# below). Same iterative rule used in Part B: while any pair of surviving
# predictors has |r| > threshold, drop whichever predictor appears in the
# most such pairs, then recompute.
# ============================================================
cor_matrix <- cor(train.set %>% select(-alcohol))

corrplot(cor_matrix,
         method = "color",
         type = "upper",
         tl.cex = 0.8,
         addCoef.col = "black")

cor_threshold <- 0.6  # same threshold used in Part B, for consistency
train_reduced <- train.set
vars_dropped_corr <- c()
repeat {
  cm <- cor(train_reduced %>% select(-alcohol))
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
  train_reduced <- train_reduced %>% select(-all_of(var_to_drop))
}
cat("\nVariables dropped by correlation screening:", paste(vars_dropped_corr, collapse = ", "), "\n")
cat("Remaining predictors:", paste(setdiff(names(train_reduced), "alcohol"), collapse = ", "), "\n")

# ============================================================
# 4. Initial linear regression + VIF check and feature selection
#    (threshold: VIF > 8), run on the correlation-screened predictor set
# ============================================================
model_full <- lm(alcohol ~ ., data = train_reduced)
summary(model_full)

# Manual VIF, following the course definition exactly (Lecture 1, slide 50):
# for each predictor x_j, regress it on all the other predictors, obtain R_j^2,
# and compute VIF_j = 1 / (1 - R_j^2). Implemented manually here because the
# 'car' package could not be installed cleanly in this R setup.
compute_vif <- function(data, response = "alcohol") {
  predictors <- setdiff(names(data), response)
  pred_data <- data[, predictors, drop = FALSE]
  vif_values <- sapply(predictors, function(v) {
    f <- as.formula(paste(v, "~ ."))
    r2 <- summary(lm(f, data = pred_data))$r.squared
    1 / (1 - r2)
  })
  names(vif_values) <- predictors
  vif_values
}

vif_values <- compute_vif(train_reduced)
print(sort(vif_values, decreasing = TRUE))

data_vif <- train_reduced
iteration <- 1

repeat {
  cat("\n============================\n")
  cat("Iteration:", iteration, "\n")
  cat("============================\n")

  vif_values <- compute_vif(data_vif)

  cat("\nCurrent VIF values:\n")
  print(sort(vif_values, decreasing = TRUE))

  max_vif <- max(vif_values)
  cat("\nMax VIF =", max_vif, "\n")

  if (max_vif <= 8) {
    cat("\nAll VIF values are <= 8. Stopping procedure.\n")
    break
  }

  var_to_remove <- names(which.max(vif_values))
  cat("\nRemoving variable:", var_to_remove, "\n")

  data_vif <- data_vif %>% select(-all_of(var_to_remove))

  cat("\nRemaining variables:\n")
  print(names(data_vif))

  iteration <- iteration + 1
}

cat("\n============================\n")
cat("Model after VIF filtering\n")
cat("============================\n")

final_vif_model <- lm(alcohol ~ ., data = data_vif)
print(summary(final_vif_model))

# predictors + response that survived VIF filtering; the same columns will be
# selected from the test set once feature engineering is applied below
selected_vars <- names(data_vif)

# ============================================================
# 5. Predictors vs. alcohol (graphs) + transformations
# ============================================================
data_long <- data_vif %>%
  pivot_longer(cols = -alcohol, names_to = "variable", values_to = "value")

ggplot(data_long, aes(x = value, y = alcohol)) +
  geom_point(alpha = 0.3) +
  geom_smooth(method = "lm", col = "red") +
  facet_wrap(~variable, scales = "free_x")

# Skewness of each surviving predictor - used to decide which ones need a
# log transformation (no Box-Cox, as instructed)
skewness_by_var <- sapply(data_vif %>% select(-alcohol), function(x) {
  descdist(x, graph = FALSE)$skewness
})
print(sort(skewness_by_var, decreasing = TRUE))

# chlorides and residual sugar are the most strongly right-skewed predictors
# (confirmed above and in the scatter plots), so they are log-transformed.
# +1 is used for residual sugar in case of zero values.
# ============================================================
# 6. Feature engineering: log transforms + interactions
# ============================================================
# Applied through a function so the exact same transformations can be
# reproduced on the test set for out-of-sample evaluation later on.
add_features <- function(df) {
  if ("chlorides" %in% names(df)) {
    df$log_chlorides <- log(df$chlorides)
    df$chlorides <- NULL  # drop the raw version: keeping both would make the
                           # model nearly collinear (they carry the same information)
  }
  if ("residual.sugar" %in% names(df)) {
    df$log_residual_sugar <- log(df$residual.sugar + 1)
    df$residual.sugar <- NULL
  }

  # Interactions (alcohol is now the response, so it can no longer be used as
  # an interaction ingredient - these replace the old alcohol-based ones):
  # residual sugar x total SO2: winemakers commonly dose more SO2 into
  # sweeter (higher residual-sugar) wines to prevent secondary/unwanted
  # fermentation, so the relationship between leftover sugar and eventual
  # alcohol level may depend on how heavily the wine was sulfited.
  if (all(c("log_residual_sugar", "total.sulfur.dioxide") %in% names(df))) {
    df$sugar_so2 <- df$log_residual_sugar * df$total.sulfur.dioxide
  }
  # fixed acidity x pH: pH is chemically shaped by the wine's acids; this
  # tests whether their joint effect on the fermentation environment (beyond
  # each main effect) matters for the resulting alcohol level.
  if (all(c("fixed.acidity", "pH") %in% names(df))) {
    df$acidity_pH <- df$fixed.acidity * df$pH
  }

  df
}

train_fe <- add_features(data_vif)
test_fe  <- add_features(test.set[, selected_vars])

# ============================================================
# 7. Regression: iteratively remove the least significant predictor
#    until all remaining predictors are significant (alpha = 0.05)
# ============================================================
data_model <- train_fe
iteration <- 1

repeat {
  cat("\n========================\n")
  cat("Iteration:", iteration, "\n")
  cat("========================\n")

  model <- lm(alcohol ~ ., data = data_model)
  summ <- summary(model)

  pvals <- coef(summ)[, 4]
  pvals <- pvals[-1]  # remove intercept

  print(pvals)

  max_p <- max(pvals)
  cat("Max p-value:", max_p, "\n")

  if (max_p < 0.05) {
    cat("All variables are significant. Stopping.\n")
    break
  }

  var_to_remove <- names(which.max(pvals))
  cat("Removing:", var_to_remove, "\n")

  data_model <- data_model %>% select(-all_of(var_to_remove))

  iteration <- iteration + 1
}

final_model <- lm(alcohol ~ ., data = data_model)
summary(final_model)

# ---- Out-of-sample evaluation on the untouched test set ----
final_vars <- names(data_model)
test_final <- test_fe[, final_vars]

yhat.test <- predict(final_model, newdata = test_final)
e <- test_final$alcohol - yhat.test
test.mse <- mean(e^2)
rse <- sum(e^2) / sum((test_final$alcohol - mean(test_final$alcohol))^2)
r2_test <- 1 - rse

cat("Test MSE:", test.mse, "\n")
cat("Test R^2 (out-of-sample):", r2_test, "\n")
cat("Correlation(actual, predicted):", cor(test_final$alcohol, yhat.test), "\n")

par(mfrow = c(1, 1))
plot(test_final$alcohol ~ yhat.test,
     xlab = "Predicted alcohol", ylab = "Actual alcohol",
     main = "Final model: predicted vs. actual (test set)")
abline(0, 1, col = "red")

# ============================================================
# 8. Normality of the residuals
# ============================================================
res <- residuals(final_model)

hist(res, main = "Residuals Distribution")
qqnorm(res)
qqline(res, col = "red")

shapiro.test(res)
jarque.bera.test(res)

# ============================================================
# 9. Heteroscedasticity: test, and remedies if present
# ============================================================
bptest(final_model)

# ---- Remedy 1: heteroscedasticity-robust (White/HC1) standard errors ----
coeftest(final_model, vcov = vcovHC(final_model, type = "HC1"))

# ---- Remedy 2: Weighted Least Squares (WLS) ----
# Model the error variance as a function of the predictors,
# Var(u|x) = sigma^2 * h(x). h(x) is estimated with a multiplicative
# ("feasible GLS") specification, log(u_hat^2) ~ x, so that h_hat = exp(.)
# is guaranteed positive (a plain linear regression of u_hat^2 on x, as
# used for the Breusch-Pagan test itself, was tried first and produced
# near-zero/negative fitted variances that blow up the resulting weights
# and made the heteroscedasticity worse instead of better).
# Each observation is then weighted by 1/h_i, as taught in the course for
# the case where the heteroscedasticity form is unknown but estimable.
aux_data <- data_model
aux_data$log_res_sq <- log(residuals(final_model)^2)
aux_model <- lm(log_res_sq ~ . - alcohol, data = aux_data)
h_hat <- pmax(exp(fitted(aux_model)), 1e-8)  # keep weights finite
weights_wls <- 1 / h_hat

final_model_wls <- lm(alcohol ~ ., data = data_model, weights = weights_wls)
summary(final_model_wls)

# re-check heteroscedasticity of the WLS fit
bp_ols <- bptest(final_model)
bp_wls <- bptest(final_model_wls)
print(bp_wls)

cat("\nComparison of Breusch-Pagan p-values:\n")
cat("  OLS (final_model)     : p =", bp_ols$p.value, "\n")
cat("  WLS (final_model_wls) : p =", bp_wls$p.value, "\n")
if (bp_wls$p.value <= bp_ols$p.value) {
  cat("WLS did NOT resolve the heteroscedasticity here (it did not improve on OLS).\n")
  cat("Heteroscedasticity-robust (HC1) standard errors are used for inference\n")
  cat("on the final model instead.\n")
} else {
  cat("WLS improved the Breusch-Pagan p-value relative to OLS and is used for\n")
  cat("inference on the final model instead of / alongside robust SEs.\n")
}

# ============================================================
# 10. Conclusions
# ============================================================
# See report/results.json (generated by report/generate_report_assets.R) and
# the accompanying Word report for the final numeric results, coefficient
# interpretation, and residual-diagnostics discussion under this alcohol-as-
# response specification.
