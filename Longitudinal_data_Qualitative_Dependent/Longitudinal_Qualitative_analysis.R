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
stocks <- read.csv("projectA/Longitudinal_data/data/all_stocks_5yr.csv", stringsAsFactors = FALSE)

# Basic Data Engineering for the models
stocks_clean <- stocks %>%
  # Convert date string to Date object
  mutate(date = as.Date(date, format="%Y-%m-%d")) %>%
  # Drop rows with missing values to ensure models run smoothly
  na.omit() %>%
  # Create the qualitative dependent variable (1 if stock went up, 0 otherwise)
  mutate(is_up = ifelse(close > open, 1, 0)) %>%
  # Create daily return as a potential continuous dependent variable
  mutate(daily_return = (close - open) / open)

# הצגת המבנה הכללי של הנתונים לאחר הניקוי
str(stocks_clean)

# סטטיסטיקה תיאורית למשתנים הרציפים (מחירים ונפח מסחר)
summary(stocks_clean %>% select(open, high, low, close, volume))

# בדיקה כמה מניות עלו וכמה ירדו (המשתנה האיכותי החדש שיצרנו)
table(stocks_clean$is_up)
prop.table(table(stocks_clean$is_up)) # מציג את זה באחוזים
# ==============================================================================
# PART 1: Longitudinal Data with Fixed and Random Effects
# ==============================================================================

# 1.1 Convert to Panel Data (pdata.frame)
# Entities = Name (Stock Ticker), Time = date
panel_data <- pdata.frame(stocks_clean, index = c("Name", "date"))

# 1.2 Running Fixed Effects (FE) and Random Effects (RE) Models
# Dependent variable: close price. Independent: volume, open, high, low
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
hausman_test <- phtest(fe_model, re_model)
print(hausman_test)

# 1.5 Checking for Error Misspecifications and Fixing
# Testing for serial correlation in idiosyncratic errors (Breusch-Godfrey/Wooldridge test)
pbgtest(fe_model)

# Testing for Heteroskedasticity (Breusch-Pagan test)
#bptest(close ~ volume + open + factor(Name), data = stocks_clean, studentize=F)
bptest(fe_model)
# Fixing misspecifications using Robust Standard Errors (Arellano method handles both heteroskedasticity and serial correlation)
robust_coefs <- coeftest(fe_model, vcov. = vcovHC(fe_model, type = "HC3", cluster = "group"))
print(robust_coefs)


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

# 'high' and 'low' are extremely correlated with 'open'. 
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
