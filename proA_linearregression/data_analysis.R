library(corrplot) 
library(car)     
library(lmtest)   
library(sandwich) 
library(tidyverse)
library(ggplot2)
library(tidyr)

# Section1

# =========================
# 1. Load data
# =========================
mydata <- read.csv("projectA/proA_linearregression/data/WineQT.csv")

# remove ID column (not informative)
mydata <- mydata %>% select(-Id)

# =========================
# 2. Missing values check
# =========================
missing_values <- mydata %>%
  summarise(across(everything(), ~ sum(is.na(.))))

print("Missing values per column:")
print(missing_values)

# =========================
# 4. Outlier detection (Z-score method)
# =========================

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

# Section2
# =========================
# 5. Correlation matrix
# =========================

cor_matrix <- cor(mydata_clean %>% select(-quality))

corrplot(cor_matrix, 
         method = "color", 
         type = "upper",
         tl.cex = 0.8,
         addCoef.col = "black")
# כרגע יש חשד לקורולציה גבוהה בין המשתנים ונבדוק בסעיפים הבאים

# Section3

# =========================
# 6. Initial Linear Regression
# =========================

model_full <- lm(quality ~ ., data = mydata_clean)
summary(model_full)

# =========================
# 7. VIF check
# =========================

vif_values <- vif(model_full)
print(vif_values)
# =========================
# 8. VIF-based feature selection
# threshold: VIF > 8
# =========================
data_vif <- mydata_clean

iteration <- 1

repeat {
  
  cat("\n============================\n")
  cat("Iteration:", iteration, "\n")
  cat("============================\n")
  
  # fit model
  model <- lm(quality ~ ., data = data_vif)
  
  # compute VIF
  vif_values <- vif(model)
  
  # print current VIFs
  cat("\nCurrent VIF values:\n")
  print(sort(vif_values, decreasing = TRUE))
  
  # max VIF
  max_vif <- max(vif_values)
  cat("\nMax VIF =", max_vif, "\n")
  
  # stop condition
  if (max_vif <= 8) {
    cat("\n✔ All VIF values are <= 8. Stopping procedure.\n")
    break
  }
  
  # variable to remove
  var_to_remove <- names(which.max(vif_values))
  cat("\n❌ Removing variable:", var_to_remove, "\n")
  
  # remove it
  data_vif <- data_vif %>% select(-all_of(var_to_remove))
  
  cat("\nRemaining variables:\n")
  print(names(data_vif))
  
  iteration <- iteration + 1
}

# final model
cat("\n============================\n")
cat("Final Model after VIF filtering\n")
cat("============================\n")

final_vif_model <- lm(quality ~ ., data = data_vif)

print(summary(final_vif_model))


# Section4

# ניצור דאטה בפורמט ארוך
data_long <- data_vif %>%
  pivot_longer(cols = -quality,
               names_to = "variable",
               values_to = "value")

# scatter plots לכל משתנה מול quality
ggplot(data_long, aes(x = value, y = quality)) +
  geom_point(alpha = 0.3) +
  geom_smooth(method = "lm", col = "red") +
  facet_wrap(~variable, scales = "free_x")

# טרנפורמציה לוג
data_vif$log_chlorides <- log(data_vif$chlorides)
data_vif$log_residual_sugar <- log(data_vif$residual.sugar + 1)

# Section5
# אינטרקציות
data_vif$alcohol_sulphates <- data_vif$alcohol * data_vif$sulphates
data_vif$acidity_alcohol <- data_vif$volatile.acidity * data_vif$alcohol

# Section6

data_model <- data_vif

iteration <- 1

repeat {
  
  cat("\n========================\n")
  cat("Iteration:", iteration, "\n")
  cat("========================\n")
  
  model <- lm(quality ~ ., data = data_model)
  summ <- summary(model)
  
  pvals <- coef(summ)[,4]
  pvals <- pvals[-1]  # remove intercept
  
  print(pvals)
  
  max_p <- max(pvals)
  
  cat("Max p-value:", max_p, "\n")
  
  if (max_p < 0.05) {
    cat("✔ All variables are significant. Stopping.\n")
    break
  }
  
  var_to_remove <- names(which.max(pvals))
  cat("❌ Removing:", var_to_remove, "\n")
  
  data_model <- data_model %>% select(-all_of(var_to_remove))
  
  iteration <- iteration + 1
}

final_model <- lm(quality ~ ., data = data_model)
summary(final_model)

# Section7
# מבחן להתפלגות נורמלית
res <- residuals(final_model)

# histogram
hist(res, main = "Residuals Distribution")

# QQ plot
qqnorm(res)
qqline(res, col = "red")

# Shapiro-Wilk test
shapiro.test(res)

# Section8
# יש הטרוקדסטיות
library(lmtest)
library(sandwich)
library(lmtest)

bptest(final_model)

coeftest(final_model, vcov = vcovHC(final_model, type = "HC1"))
# "המודל שלך עדיין טוב, אבל הסטטיסטיקה הקלאסית שלו לא אמינה בגלל שונות לא קבועה"