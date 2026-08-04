library(dplyr)
library(plm)
library(lmtest)
library(sandwich)
library(pROC)
library(ggplot2)
library(corrplot)

# ==============================================================================
# 0. Data Loading and Preparation
# ==============================================================================
# Loading the dataset
# (path fixed: the folder is "Longitudinal_data_Qualitative_Dependent", with the
# csv directly inside it - no "data" subfolder, unlike the other two parts)
stocks <- read.csv("projectA/Longitudinal_data_Qualitative_Dependent/all_stocks_5yr.csv", stringsAsFactors = FALSE)

# Basic Data Engineering for the models
stocks_clean <- stocks %>%
  # Convert date string to Date object
  mutate(date = as.Date(date, format="%Y-%m-%d")) %>%
  # Drop rows with missing values to ensure models run smoothly
  na.omit() %>%
  # Create the qualitative dependent variable (1 if stock went up, 0 otherwise)
  mutate(is_up = ifelse(close > open, 1, 0)) %>%
  # Create daily return as a continuous alternative dependent variable - used
  # below (1.4) as a robustness check on the price-level model
  mutate(daily_return = (close - open) / open)

# הצגת המבנה הכללי של הנתונים לאחר הניקוי
str(stocks_clean)

# סטטיסטיקה תיאורית למשתנים הרציפים (מחירים ונפח מסחר)
summary(stocks_clean %>% select(open, high, low, close, volume))

# בדיקה כמה מניות עלו וכמה ירדו (המשתנה האיכותי החדש שיצרנו)
table(stocks_clean$is_up)
prop.table(table(stocks_clean$is_up)) # מציג את זה באחוזים

# בדיקת חפיפה בין הערכים החסרים: 11 שורות חסרות ב-open, 8 ב-high/low, אך רק
# 11 שורות סה"כ מוסרות ב-na.omit() -> כל 8 השורות החסרות ב-high/low הן תת-קבוצה
# של אותן 11 שורות שחסר בהן גם open (רשומות מסחר שנכשלו לחלוטין באותו יום)
cat("Missing open:", sum(is.na(stocks$open)),
    "| Missing high:", sum(is.na(stocks$high)),
    "| Missing low:", sum(is.na(stocks$low)),
    "| Rows dropped by na.omit:", nrow(stocks) - nrow(stocks_clean %>% select(-is_up, -daily_return)), "\n")

# ==============================================================================
# PART 1: Longitudinal Data with Fixed and Random Effects
# ==============================================================================

# 1.1 Convert to Panel Data (pdata.frame)
# Entities = Name (Stock Ticker), Time = date
panel_data <- pdata.frame(stocks_clean, index = c("Name", "date"))

# Why the "full model" here only includes open + volume (not high/low):
# close is, by construction, always between the day's low and high
# (low <= open, close <= high), so high/low are near-tautologically related to
# close rather than genuinely explanatory - this is the same collinearity
# argument used formally via the correlation matrix in Part 2 below. Checking
# it directly here too:
cat("cor(close, open):", cor(stocks_clean$close, stocks_clean$open), "\n")
cat("cor(close, high):", cor(stocks_clean$close, stocks_clean$high), "\n")
cat("cor(close, low):", cor(stocks_clean$close, stocks_clean$low), "\n")
# All three correlations are > 0.999, confirming high/low would be redundant
# (and definitionally circular) predictors of close. open and volume are the
# only two variables that are genuinely "explanatory" (known before/independent
# of the day's price range), so they form the full candidate model.

# 1.2 Running Fixed Effects (FE) and Random Effects (RE) Models
# Dependent variable: close price. Independent: volume, open
formula_panel <- close ~ volume + open

# Fixed Effects Model (Within)
fe_model <- plm(formula_panel, data = panel_data, model = "within")
summary(fe_model)

# Random Effects Model (Random)
re_model <- plm(formula_panel, data = panel_data, model = "random")
summary(re_model)

# 1.3 Choosing the Appropriate Model: Hausman Test
# Null Hypothesis: Random Effects is preferred.
# Alternative: Fixed Effects is preferred (if p-value < 0.05)
# Both models are estimated from the SAME formula_panel object, so their
# explanatory variables match exactly, as required for phtest() to be valid.
hausman_test <- phtest(fe_model, re_model)
print(hausman_test)

# 1.4 Filtering explanatory variables by significance in the chosen (FE) model
# Both open and volume are significant at well under 0.1% (see summary(fe_model)
# above), so no further elimination is needed here - the "full" model (open,
# volume; high/low excluded a priori for the tautology reason above) is already
# the final model.

# 1.5 Checking for Error Misspecifications and Fixing
# Testing for serial correlation in idiosyncratic errors (Breusch-Godfrey/Wooldridge test)
pbgtest(fe_model)

# Testing for Heteroskedasticity (Breusch-Pagan test)
bptest(fe_model)

# Fixing misspecifications using Robust Standard Errors (Arellano method handles
# both heteroskedasticity and serial correlation; cluster="group" clusters by
# stock). This ONE call is the single source of truth for the robust results
# reported in the write-up.
robust_coefs <- coeftest(fe_model, vcov. = vcovHC(fe_model, method = "arellano", type = "HC3", cluster = "group"))
print(robust_coefs)

# ------------------------------------------------------------------------------
# 1.6 Robustness check: same FE/RE/Hausman workflow on daily_return instead of
# the raw close price level.
#
# Why this matters: the price-level model above will show an extremely high R^2
# and enormous t-statistics almost by construction - within a firm, a given
# day's closing price is nearly identical to that day's opening price (typical
# daily moves are a few percent), and each firm's own price level trends over
# the 5-year window. Demeaning (the "within" transformation) does not remove
# this, so close ~ open ends up close to a tautology rather than a genuine
# behavioral/economic relationship. Re-running the same test on daily_return
# (which removes the price-level trend entirely) is the honest check of
# whether there is real explanatory content here.
# ------------------------------------------------------------------------------
formula_panel_return <- daily_return ~ volume + open

fe_model_return <- plm(formula_panel_return, data = panel_data, model = "within")
summary(fe_model_return)

re_model_return <- plm(formula_panel_return, data = panel_data, model = "random")
summary(re_model_return)

hausman_test_return <- phtest(fe_model_return, re_model_return)
print(hausman_test_return)

robust_coefs_return <- coeftest(fe_model_return, vcov. = vcovHC(fe_model_return, method = "arellano", type = "HC3", cluster = "group"))
print(robust_coefs_return)
# Expectation: R^2 collapses to (near) zero on daily_return, even though the
# variables may still come out "statistically significant" thanks to the huge
# sample size (n ~ 619,000). This is the point: statistical significance here
# does not imply economically meaningful predictive power - the same caution
# applied to the logit model in Part 2 below.


# ==============================================================================
# PART 2: Qualitative Dependent Variable (Logit Model)
# ==============================================================================

# 2.1 Graphical Presentation of Interesting Relationships
# Plotting the distribution of Volume based on whether the stock went up or down
ggplot(stocks_clean, aes(x = as.factor(is_up), y = log(volume), fill = as.factor(is_up))) +
  geom_boxplot() +
  labs(title = "Log(Volume) vs. Stock Direction", x = "Stock Went Up (1 = Yes, 0 = No)", y = "Log of Volume") +
  theme_minimal()

# 2.2 Checking Correlations and Dropping Variables (Avoiding Multicollinearity)
# Selecting numeric explanatory variables to check
features <- stocks_clean %>% select(open, high, low, volume)
cor_matrix <- cor(features)

# Presenting the correlation matrix
corrplot(cor_matrix, method = "number", type = "upper")

# 'high' and 'low' are extremely correlated with 'open' (and with each other -
# same tautology noted in Part 1: close/open/high/low are all realized on the
# same trading day and definitionally bounded by one another).
# To avoid multicollinearity, we will drop 'high' and 'low' and use only 'open' and 'volume'.

# 2.3 Running the Logistic Model (Logit)
logit_model <- glm(is_up ~ open + volume, data = stocks_clean, family = binomial(link = "logit"))
summary(logit_model)


# 2.4 Checking ROC Curve and AUC
# Predicting probabilities on the dataset
predicted_probs <- predict(logit_model, type = "response")

# Generating the ROC curve
roc_curve <- roc(stocks_clean$is_up, predicted_probs)
plot(roc_curve, col = "blue", main = "ROC Curve for Logit Model")

# Printing AUC (Area Under the Curve)
auc(roc_curve)

# 2.5 Choosing Optimal Cutoff and Presenting Criterion
# Using Youden's J statistic (maximizes Sensitivity + Specificity) to find the best threshold
optimal_cutoff <- coords(roc_curve, "best", ret = "threshold", best.method = "youden")
cat("Optimal Cutoff Value based on Youden's J Statistic:", optimal_cutoff$threshold, "\n")

# Evaluating the model with the chosen cutoff
predicted_classes <- ifelse(predicted_probs >= optimal_cutoff$threshold, 1, 0)
confusion_matrix <- table(Predicted = predicted_classes, Actual = stocks_clean$is_up)
print(confusion_matrix)
