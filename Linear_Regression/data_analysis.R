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
mydata <- read.csv("projectA/proA_linearregression/data/WineQT.csv")

# remove ID column (not informative)
mydata <- mydata %>% select(-Id)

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
  select(-quality)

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
# 2. Normality of the dependent variable (quality)
# ============================================================
par(mfrow = c(1, 1))

hist(mydata_clean$quality, main = "Distribution of quality", xlab = "quality", breaks = 6)
qqnorm(mydata_clean$quality)
qqline(mydata_clean$quality, col = "red")

descdist(mydata_clean$quality, discrete = TRUE)
shapiro.test(mydata_clean$quality)
jarque.bera.test(mydata_clean$quality)
# quality is a discrete/ordinal score (integer values in a narrow 3-8 range),
# so it is not expected to pass a normality test; both tests above are
# expected to reject H0. This is revisited in the conclusions section.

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
# information into variable-selection decisions)
# ============================================================
cor_matrix <- cor(train.set %>% select(-quality))

corrplot(cor_matrix,
         method = "color",
         type = "upper",
         tl.cex = 0.8,
         addCoef.col = "black")
# Several pairs show high correlation (e.g. free/total sulfur dioxide,
# fixed acidity/pH/citric acid/density). Rather than dropping variables by
# eye here, this is handled formally and iteratively with VIF below.

# ============================================================
# 4. Initial linear regression + VIF check and feature selection
#    (threshold: VIF > 8)
# ============================================================
model_full <- lm(quality ~ ., data = train.set)
summary(model_full)

# Manual VIF, following the course definition exactly (Lecture 1, slide 50):
# for each predictor x_j, regress it on all the other predictors, obtain R_j^2,
# and compute VIF_j = 1 / (1 - R_j^2). Implemented manually here because the
# 'car' package could not be installed cleanly in this R setup.
compute_vif <- function(data, response = "quality") {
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

vif_values <- compute_vif(train.set)
print(sort(vif_values, decreasing = TRUE))

data_vif <- train.set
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

final_vif_model <- lm(quality ~ ., data = data_vif)
print(summary(final_vif_model))

# predictors + response that survived VIF filtering; the same columns will be
# selected from the test set once feature engineering is applied below
selected_vars <- names(data_vif)

# ============================================================
# 5. Predictors vs. quality (graphs) + transformations
# ============================================================
data_long <- data_vif %>%
  pivot_longer(cols = -quality, names_to = "variable", values_to = "value")

ggplot(data_long, aes(x = value, y = quality)) +
  geom_point(alpha = 0.3) +
  geom_smooth(method = "lm", col = "red") +
  facet_wrap(~variable, scales = "free_x")

# Skewness of each surviving predictor - used to decide which ones need a
# log transformation (no Box-Cox, as instructed)
skewness_by_var <- sapply(data_vif %>% select(-quality), function(x) {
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

  # Interactions:
  # alcohol and sulphates both tend to raise perceived wine quality; their
  # combined effect (a well-preserved, higher-alcohol wine) is tested here.
  if (all(c("alcohol", "sulphates") %in% names(df))) {
    df$alcohol_sulphates <- df$alcohol * df$sulphates
  }
  # volatile acidity lowers quality (vinegar taste); this effect is tested
  # for being more/less pronounced in higher-alcohol wines.
  if (all(c("volatile.acidity", "alcohol") %in% names(df))) {
    df$acidity_alcohol <- df$volatile.acidity * df$alcohol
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

  model <- lm(quality ~ ., data = data_model)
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

final_model <- lm(quality ~ ., data = data_model)
summary(final_model)

# ---- Out-of-sample evaluation on the untouched test set ----
final_vars <- names(data_model)
test_final <- test_fe[, final_vars]

yhat.test <- predict(final_model, newdata = test_final)
e <- test_final$quality - yhat.test
test.mse <- mean(e^2)
rse <- sum(e^2) / sum((test_final$quality - mean(test_final$quality))^2)
r2_test <- 1 - rse

cat("Test MSE:", test.mse, "\n")
cat("Test R^2 (out-of-sample):", r2_test, "\n")
cat("Correlation(actual, predicted):", cor(test_final$quality, yhat.test), "\n")

par(mfrow = c(1, 1))
plot(test_final$quality ~ yhat.test,
     xlab = "Predicted quality", ylab = "Actual quality",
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
aux_model <- lm(log_res_sq ~ . - quality, data = aux_data)
h_hat <- pmax(exp(fitted(aux_model)), 1e-8)  # keep weights finite
weights_wls <- 1 / h_hat

final_model_wls <- lm(quality ~ ., data = data_model, weights = weights_wls)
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
  cat("This is a plausible/known failure mode: quality is a bounded, discrete\n")
  cat("outcome (3-8), so its residual variance pattern is not necessarily a smooth\n")
  cat("function of the same regressors used in the mean model, which makes the\n")
  cat("auxiliary variance regression unstable. Heteroscedasticity-robust (HC1)\n")
  cat("standard errors are therefore used for inference on the final model.\n")
} else {
  cat("WLS improved the Breusch-Pagan p-value relative to OLS and is used for\n")
  cat("inference on the final model instead of / alongside robust SEs.\n")
}

# ============================================================
# 10. Conclusions
# ============================================================
# Data: after removing outliers (Z-score > 3 on any feature), 1046 of the
# original 1143 observations remained; no missing values were present.
#
# Dependent variable (quality): clearly not normal (Shapiro-Wilk
# W = 0.854, p < 2.2e-16; Jarque-Bera p = 6.2e-05). This is expected: quality
# is a discrete, ordinal score confined to the narrow range 3-8 (skewness
# 0.30, close to symmetric, but a bounded integer scale cannot be normal).
# It is still modeled with OLS, as is standard practice for this kind of
# near-symmetric bounded score, but this is a genuine limitation - see below.
#
# Multicollinearity: on the training set, the highest VIF was 7.93
# (fixed.acidity), so nothing exceeded the VIF > 8 threshold and no variable
# was removed at that stage; multicollinearity was not a material problem
# for this feature set.
#
# Final model (after removing non-significant predictors one at a time):
#   quality ~ total.sulfur.dioxide + pH + alcohol + alcohol:sulphates + volatile.acidity:alcohol
# All five predictors are significant at the 0.1% level. In-sample
# R^2 = 0.412 (adj. R^2 = 0.408). On the untouched test set: MSE = 0.439,
# out-of-sample R^2 = 0.351, corr(actual, predicted) = 0.593 - a moderate but
# real drop from the in-sample fit, consistent with a model that generalizes
# reasonably but leaves a large share of quality unexplained (expected, since
# sensory wine quality depends on many factors not in this dataset).
#
# Interpretation of the final coefficients (train-set estimates):
#   - total.sulfur.dioxide: -0.0037 - more SO2 is (mildly) associated with
#     lower quality, controlling for the rest.
#   - pH: -0.50 - more acidic/basic pH away from the sample's typical range
#     is associated with lower quality.
#   - alcohol: +0.25 - higher alcohol content is associated with higher
#     quality, the strongest single driver among the linear terms.
#   - alcohol:sulphates (+0.14) and volatile.acidity:alcohol (-0.074): both
#     interactions are significant, confirming they were worth including.
#     The positive alcohol-sulphates interaction means the positive effect
#     of alcohol is amplified in wines with more sulphates (better
#     preservation); the negative acidity-alcohol interaction means the
#     quality-reducing effect of volatile acidity (vinegar taste) is more
#     pronounced in higher-alcohol wines.
#
# Residual diagnostics:
#   - Normality: rejected (Shapiro-Wilk p = 4.0e-06, Jarque-Bera p = 3.3e-07).
#     Combined with the non-normal, discrete dependent variable, this means
#     the classical normality assumption behind the exact t/F distributions
#     does not strictly hold; with n = 732 in the training set this is a
#     minor concern in practice (approximate normality of the sampling
#     distribution of the coefficients via the CLT), but it should be
#     flagged as a limitation.
#   - Heteroscedasticity: present (Breusch-Pagan BP = 17.70, df = 5,
#     p = 0.0034), so the classical OLS standard errors are not reliable.
#     Two remedies were tried:
#       (1) Heteroscedasticity-robust (HC1 / White) standard errors: the
#           coefficient estimates are unchanged (OLS stays unbiased/
#           consistent), standard errors adjust, and all five predictors
#           remain significant at the same 0.1% level.
#       (2) Weighted Least Squares (WLS), estimating h(x) via an auxiliary
#           regression of log(residuals^2) on the predictors: this did NOT
#           fix the problem - the Breusch-Pagan p-value on the WLS fit was
#           essentially 0 (worse than the OLS model's p = 0.0034). This is a
#           real, informative result rather than an implementation error: it
#           was checked with two different auxiliary specifications (a plain
#           linear model of squared residuals, and the log-linear one kept
#           in the final script), and both made the heteroscedasticity worse.
#           A plausible explanation is that the heteroscedasticity here is
#           tied to the discreteness/boundedness of quality (e.g. residual
#           variance shrinking near the 3 and 8 endpoints) rather than to a
#           smooth function of the same regressors used in the mean model,
#           so the auxiliary variance regression has little real signal to
#           fit and mostly amplifies noise.
#     Conclusion: robust (HC1) standard errors are the remedy actually relied
#     on for inference on the final model; the WLS attempt is kept in the
#     script to document that it was tried, as instructed, but is not used.
#
# Overall: the final model is a modest but genuine linear predictor of wine
# quality, dominated by alcohol content (directly and through its
# interactions) together with total SO2 and pH. Its main limitations are (a)
# quality is a bounded, discrete/ordinal outcome that a linear model treats
# as continuous, which likely drives both the residual non-normality and
# part of the heteroscedasticity, and (b) roughly 60% of the variance in
# quality remains unexplained out-of-sample, implying important predictors
# of sensory wine quality are not captured by this physicochemical feature
# set alone.
