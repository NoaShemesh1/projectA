# ==============================================================================
# Part 5 - Time Series Analysis
# Dataset: all_stocks_5yr.csv (same raw data as the panel/logit part), but
# time-series techniques (ACF/PACF, unit-root tests, ARIMA) apply to a SINGLE
# series observed over time, not to a panel of 505 different companies. We
# therefore select one stock and analyze its own price history.
#
# Chosen ticker: AAPL - it has all 1,259 trading days present (2013-02-08 to
# 2018-02-07) with zero missing values, and is a well-known, liquid stock.
# ==============================================================================
library(dplyr)
library(tseries)
library(forecast)
library(ggplot2)

# ------------------------------------------------------------------------------
# 0. Load data and isolate the single series
# ------------------------------------------------------------------------------
stocks <- read.csv("projectA/Time_Series/all_stocks_5yr.csv", stringsAsFactors = FALSE)

ticker <- "AAPL"
aapl <- stocks %>%
  filter(Name == ticker) %>%
  mutate(date = as.Date(date, format = "%Y-%m-%d")) %>%
  arrange(date)

cat("Observations:", nrow(aapl), "| Missing close values:", sum(is.na(aapl$close)), "\n")
cat("Date range:", format(min(aapl$date)), "to", format(max(aapl$date)), "\n")

# Work in logs: standard for price series - stabilizes the (roughly
# multiplicative) growth and makes the first difference interpretable
# directly as a continuously-compounded daily return.
log_close <- ts(log(aapl$close))
log_ret <- diff(log_close)

plot(aapl$date, aapl$close, type = "l", main = paste(ticker, "- Closing Price"),
     xlab = "Date", ylab = "Close ($)")

# ------------------------------------------------------------------------------
# 1. ACF and PACF - levels (log price)
# ------------------------------------------------------------------------------
acf(log_close, main = paste(ticker, "log(close) - ACF"))
pacf(log_close, main = paste(ticker, "log(close) - PACF"))
# Expectation: ACF decays extremely slowly (near 1 across many lags), PACF has
# a single dominant spike at lag 1 close to 1 - the textbook signature of a
# non-stationary, unit-root (random-walk-like) series.

# ------------------------------------------------------------------------------
# 2. Statistical tests to confirm the graphical conclusion (levels)
# ------------------------------------------------------------------------------
# ADF: H0 = unit root (non-stationary). KPSS: H0 = stationary (opposite null) -
# running both is the standard way to corroborate a stationarity conclusion.
adf.test(log_close)
kpss.test(log_close, null = "Level")
# Expectation: ADF fails to reject H0 (p > 0.05) AND KPSS rejects H0 (p < 0.05)
# - both point the same way: the level series is non-stationary.

# ------------------------------------------------------------------------------
# 3. First difference (log-returns) - re-check ACF/PACF and stationarity
# ------------------------------------------------------------------------------
plot(log_ret, main = paste(ticker, "- Daily Log Return"), ylab = "log return")
acf(log_ret, main = paste(ticker, "log-return - ACF"))
pacf(log_ret, main = paste(ticker, "log-return - PACF"))

adf.test(log_ret)
kpss.test(log_ret, null = "Level")
# Expectation: after differencing, both tests now agree the series is
# stationary (ADF rejects H0, KPSS fails to reject H0), and the ACF/PACF
# should look close to white noise (few/no significant spikes) - consistent
# with the (near) unpredictability of daily stock returns.

# ------------------------------------------------------------------------------
# 4. Fitting the appropriate model
# ------------------------------------------------------------------------------
# Since log(close) is I(1), an ARIMA(p,1,q) is the appropriate class of model.
# auto.arima() selects (p,d,q) objectively via information criteria (and its
# own internal KPSS-based differencing check, which should agree with step 3).
fit <- auto.arima(log_close)
summary(fit)

# Residual diagnostics: the model is adequate if residuals behave like white
# noise (no leftover autocorrelation).
acf(residuals(fit), main = "Residual ACF")
Box.test(residuals(fit), lag = 20, type = "Ljung-Box", fitdf = sum(arimaorder(fit)[c(1, 3)]))

# Forecast a few weeks ahead, as the concrete deliverable of "running" the model
fc <- forecast(fit, h = 20)
plot(fc, main = paste(ticker, "- ARIMA Forecast (log price)"))

# ------------------------------------------------------------------------------
# 5. Extension: is the CONDITIONAL VARIANCE predictable, even though the
# conditional MEAN (the ARIMA fit above) is close to a pure random walk?
# This connects directly to Part A (OLS residual heteroskedasticity) and
# Part 3 (the price-level vs. daily-return robustness check): the *mean* of
# daily stock movements is close to unpredictable, but volatility often
# clusters (calm periods followed by calm periods, turbulent followed by
# turbulent) even when returns themselves don't.
# ------------------------------------------------------------------------------
acf(residuals(fit)^2, main = "Squared Residuals ACF (volatility clustering check)")
Box.test(residuals(fit)^2, lag = 20, type = "Ljung-Box")
# Expectation: significant autocorrelation in squared residuals/returns -
# evidence of ARCH effects (volatility clustering), even though the returns
# themselves showed none in step 3.

garch_fit <- garch(log_ret, order = c(1, 1), trace = FALSE)
summary(garch_fit)
# A significant GARCH(1,1) fit means volatility today depends on volatility
# and shocks from previous days - the "appropriate model" for the variance,
# complementing the ARIMA model for the mean.
