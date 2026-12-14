---
title: "Time series and forecasting"
description: "Stationarity, ACF and PACF, ARIMA, exponential smoothing, lag-feature models, backtesting and forecast metrics, built from scratch in NumPy."
seoTitle: "Time series forecasting from the ground up"
---

# Time series and forecasting

A **time series** is a sequence of measurements of the same quantity taken in order, usually at even intervals: daily sales, hourly electricity load, a sensor reading every second. **Forecasting** is predicting the values that have not happened yet from the ones that have, and saying honestly how uncertain that prediction is.

## Where this fits

The [supervised learning](./supervised-learning) chapters assume that rows are independent and that a random subset of them makes a fair test set. A time series breaks both assumptions, and almost every mistake people make with forecasting comes from carrying those assumptions over. Three things are different:

1. **Order carries the information.** Shuffle the rows of a table of house prices and nothing is lost. Shuffle a time series and you have destroyed it.
2. **Observations depend on each other.** Today's temperature is close to yesterday's. That dependence is the signal a forecaster exploits, and it is also what makes the standard errors from [statistics](../math/statistics) and the [independent-errors assumption of linear regression](./linear-models#what-the-model-assumes) wrong when applied naively.
3. **The future is not available at training time.** A forecast made on Monday may only use what was known on Monday. Any evaluation that lets the model peek past that point, even indirectly through a feature or a fold, reports an accuracy you will never get in production. This is a special and very common case of [data leakage](./features-and-dimensionality#data-leakage).

This chapter starts with what a series is made of (level, trend, seasonality, noise) and the trivial baselines every model has to beat. It then builds the classical toolkit: stationarity, autocorrelation, the ARIMA family and exponential smoothing. After that it recasts forecasting as supervised learning on lag features, which is how [gradient-boosted trees](./trees-and-ensembles#gradient-boosting) and neural networks are applied, and ends with the part that matters most in practice: how to evaluate a forecaster without fooling yourself.

The code uses one helper series throughout: twelve years of monthly data with a level, a linear trend, a yearly cycle and noise. The first check makes point 1 concrete. Neighboring values of the real series are almost perfectly correlated, and a shuffled copy of the same numbers has no such structure.

```python
import numpy as np


def make_monthly(n=144, seed=0, level=100.0, slope=0.3, amp=12.0, noise=2.0):
    """Level + linear trend + yearly sine cycle + Gaussian noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return level + slope * t + amp * np.sin(2 * np.pi * t / 12) + rng.normal(0, noise, n)


def acf(x, nlags):
    """Sample autocorrelation at lags 0..nlags. O(n * nlags) time."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    denom = x @ x
    return np.array([1.0] + [x[k:] @ x[:-k] / denom for k in range(1, nlags + 1)])


Y = make_monthly()
shuffled = np.random.default_rng(1).permutation(Y)
assert acf(Y, 1)[1] > 0.8                 # neighbors move together
assert abs(acf(shuffled, 1)[1]) < 0.2     # same numbers, order destroyed
```

The function `acf` is explained properly in the section on autocorrelation. For now read `acf(Y, 1)[1]` as "the correlation between each value and the one before it".

## What a series is made of

### Level, trend, seasonality and noise

It helps to think of a series as a sum of parts that behave differently:

- **Level**: the typical value around the current time.
- **Trend**: a slow, persistent change in the level, up or down.
- **Seasonality**: a pattern that repeats with a fixed, known period $m$. Monthly data with a yearly pattern has $m = 12$; hourly data usually has a daily pattern ($m = 24$) and a weekly one ($m = 168$) at once.
- **Noise** (also called the remainder or irregular component): everything else.

A **cycle** is different from seasonality: it is a rise and fall with no fixed period, such as a business cycle. Seasonality can be handled with the calendar. Cycles have to be modeled through the dependence between nearby values.

In an **additive** model the parts are summed:

$$y_t = T_t + S_t + R_t$$

where $T_t$ is the trend (including the level), $S_t$ the seasonal component and $R_t$ the remainder.

<figure>
<svg viewBox="0 0 360 330" width="360" role="img" aria-label="A series split into trend, seasonal and remainder panels that add back up to the observed series">
  <text x="24" y="16" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">Observed = trend + seasonal + remainder</text>
  <line x1="24" y1="76" x2="336" y2="76" stroke="currentColor" stroke-opacity="0.3"/>
  <polyline points="24.0,62.3 28.4,68.4 32.8,57.3 37.2,58.0 41.6,58.4 46.0,60.6 50.4,69.0 54.8,68.7 59.2,73.0 63.5,63.5 67.9,69.3 72.3,66.8 76.7,61.6 81.1,57.5 85.5,54.6 89.9,51.2 94.3,49.8 98.7,54.3 103.1,55.4 107.5,62.2 111.9,64.5 116.3,61.5 120.7,62.2 125.1,60.9 129.5,55.0 133.9,48.2 138.3,41.0 142.6,44.6 147.0,45.2 151.4,45.0 155.8,53.5 160.2,56.1 164.6,56.1 169.0,57.5 173.4,56.9 177.8,51.7 182.2,55.1 186.6,40.7 191.0,41.6 195.4,41.6 199.8,37.6 204.2,39.3 208.6,46.1 213.0,51.7 217.4,51.8 221.7,52.7 226.1,47.4 230.5,45.1 234.9,41.4 239.3,34.1 243.7,33.4 248.1,33.4 252.5,30.5 256.9,33.3 261.3,39.2 265.7,44.6 270.1,44.9 274.5,52.2 278.9,42.8 283.3,39.4 287.7,39.5 292.1,30.3 296.5,28.9 300.8,23.0 305.2,30.4 309.6,30.5 314.0,30.6 318.4,33.5 322.8,44.4 327.2,41.0 331.6,37.3 336.0,35.7" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="24" y="98" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">Trend: the slow drift in level</text>
  <line x1="24" y1="158" x2="336" y2="158" stroke="currentColor" stroke-opacity="0.3"/>
  <polyline points="24.0,155.0 28.4,154.5 32.8,153.9 37.2,153.4 41.6,152.9 46.0,152.4 50.4,151.8 54.8,151.3 59.2,150.8 63.5,150.2 67.9,149.7 72.3,149.2 76.7,148.6 81.1,148.1 85.5,147.6 89.9,147.1 94.3,146.5 98.7,146.0 103.1,145.5 107.5,144.9 111.9,144.4 116.3,143.9 120.7,143.3 125.1,142.8 129.5,142.3 133.9,141.8 138.3,141.2 142.6,140.7 147.0,140.2 151.4,139.6 155.8,139.1 160.2,138.6 164.6,138.1 169.0,137.5 173.4,137.0 177.8,136.5 182.2,135.9 186.6,135.4 191.0,134.9 195.4,134.3 199.8,133.8 204.2,133.3 208.6,132.8 213.0,132.2 217.4,131.7 221.7,131.2 226.1,130.6 230.5,130.1 234.9,129.6 239.3,129.0 243.7,128.5 248.1,128.0 252.5,127.5 256.9,126.9 261.3,126.4 265.7,125.9 270.1,125.3 274.5,124.8 278.9,124.3 283.3,123.8 287.7,123.2 292.1,122.7 296.5,122.2 300.8,121.6 305.2,121.1 309.6,120.6 314.0,120.0 318.4,119.5 322.8,119.0 327.2,118.5 331.6,117.9 336.0,117.4" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="24" y="180" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">Seasonal: repeats every 12 steps</text>
  <line x1="24" y1="240" x2="336" y2="240" stroke="currentColor" stroke-opacity="0.3"/>
  <polyline points="24.0,213.0 28.4,208.5 32.8,205.1 37.2,203.9 41.6,205.1 46.0,208.5 50.4,213.0 54.8,217.5 59.2,220.9 63.5,222.1 67.9,220.9 72.3,217.5 76.7,213.0 81.1,208.5 85.5,205.1 89.9,203.9 94.3,205.1 98.7,208.5 103.1,213.0 107.5,217.5 111.9,220.9 116.3,222.1 120.7,220.9 125.1,217.5 129.5,213.0 133.9,208.5 138.3,205.1 142.6,203.9 147.0,205.1 151.4,208.5 155.8,213.0 160.2,217.5 164.6,220.9 169.0,222.1 173.4,220.9 177.8,217.5 182.2,213.0 186.6,208.5 191.0,205.1 195.4,203.9 199.8,205.1 204.2,208.5 208.6,213.0 213.0,217.5 217.4,220.9 221.7,222.1 226.1,220.9 230.5,217.5 234.9,213.0 239.3,208.5 243.7,205.1 248.1,203.9 252.5,205.1 256.9,208.5 261.3,213.0 265.7,217.5 270.1,220.9 274.5,222.1 278.9,220.9 283.3,217.5 287.7,213.0 292.1,208.5 296.5,205.1 300.8,203.9 305.2,205.1 309.6,208.5 314.0,213.0 318.4,217.5 322.8,220.9 327.2,222.1 331.6,220.9 336.0,217.5" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="24" y="262" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">Remainder: what is left, ideally noise</text>
  <line x1="24" y1="322" x2="336" y2="322" stroke="currentColor" stroke-opacity="0.3"/>
  <polyline points="24.0,290.1 28.4,301.2 32.8,294.0 37.2,296.4 41.6,296.1 46.0,295.5 50.4,299.9 54.8,295.6 59.2,297.1 63.5,287.0 67.9,294.5 72.3,295.9 76.7,295.7 81.1,296.6 85.5,297.6 89.9,295.9 94.3,293.8 98.7,295.6 103.1,292.7 107.5,295.5 111.9,294.9 116.3,291.3 120.7,293.7 125.1,296.2 129.5,295.4 133.9,293.7 138.3,290.3 142.6,295.7 147.0,295.6 151.4,292.6 155.8,297.1 160.2,295.7 164.6,292.9 169.0,293.6 173.4,294.8 177.8,293.4 182.2,301.8 186.6,292.5 191.0,297.3 195.4,299.0 199.8,294.3 204.2,293.3 208.6,296.1 213.0,297.6 217.4,294.9 221.7,295.1 226.1,291.6 230.5,293.2 234.9,294.5 239.3,292.3 243.7,295.5 248.1,297.2 252.5,293.6 256.9,293.6 261.3,295.5 265.7,296.9 270.1,294.4 274.5,301.0 278.9,293.3 283.3,293.8 287.7,299.0 292.1,294.9 296.5,297.3 300.8,293.2 305.2,299.9 309.6,297.2 314.0,293.3 318.4,292.2 322.8,300.2 327.2,296.2 331.6,294.2 336.0,296.5" fill="none" stroke="currentColor" stroke-width="1.5"/>
</svg>
<figcaption>An additive decomposition. The observed series at the top is the sum of the three panels below it. A decomposition is good when the bottom panel has no visible pattern left.</figcaption>
</figure>

### Classical decomposition

The classical way to pull the parts apart takes three steps, and each one is a simple average.

1. **Estimate the trend with a moving average whose length is one full season.** Averaging over exactly $m$ consecutive points cancels the seasonal pattern, because every phase of the season appears once. When $m$ is even, a window of $m$ points has no center, so the standard fix is a window of $m + 1$ points with half weight on the two ends.
2. **Subtract the trend and average by season.** The mean of all detrended Januaries is the January effect, and so on. Shift the $m$ effects so they sum to zero.
3. **What remains is the remainder.**

```python
def centered_moving_average(y, m):
    """Trend estimate: an m-term average, centered. NaN where the window does not fit."""
    w = np.ones(m) / m if m % 2 else np.r_[0.5, np.ones(m - 1), 0.5] / m
    half = len(w) // 2
    out = np.full(len(y), np.nan)
    out[half:len(y) - half] = np.convolve(y, w, mode="valid")
    return out


def decompose_additive(y, m):
    """Classical additive decomposition. Returns (trend, seasonal, remainder). O(n * m)."""
    trend = centered_moving_average(y, m)
    detrended = y - trend
    effects = np.array([np.nanmean(detrended[i::m]) for i in range(m)])
    effects -= effects.mean()
    seasonal = np.tile(effects, len(y) // m + 1)[:len(y)]
    return trend, seasonal, y - trend - seasonal


trend_hat, seasonal_hat, remainder_hat = decompose_additive(Y, 12)
t_idx = np.arange(len(Y))
true_seasonal = 12.0 * np.sin(2 * np.pi * t_idx / 12)
assert np.abs(seasonal_hat - true_seasonal).max() < 2.0          # seasonal shape recovered
assert np.nanmax(np.abs(trend_hat - (100 + 0.3 * t_idx))) < 2.5  # trend recovered
assert np.isnan(trend_hat[:6]).all() and np.isnan(trend_hat[-6:]).all()
```

The last assert shows the main weakness: a centered average needs future points, so the trend is undefined for the most recent half season, which is the part a forecaster cares about most. More robust methods (STL, which uses local regression and lets the seasonal shape change slowly) are covered in the first further-reading entry. For forecasting, the exponential smoothing methods later in this chapter estimate the same components using only the past.

### Additive or multiplicative, and why logs help

In many real series the seasonal swing grows with the level. A shop that sells ten times more than it did a decade ago has a December peak ten times bigger, not the same number of extra units. That is a **multiplicative** structure:

$$y_t = T_t \times S_t \times R_t$$

Taking logarithms turns products into sums:

$$\log y_t = \log T_t + \log S_t + \log R_t$$

so a multiplicative series becomes an additive one on the log scale, and every additive tool applies. The log also turns constant percentage growth (an exponential curve) into a straight line, and stabilizes noise whose size is proportional to the level. This is the same reason [log-normal](../math/distributions#log-normal) models show up for prices and incomes.

```python
rng_mult = np.random.default_rng(2)
y_mult = (100 * 1.01 ** t_idx) * (1 + 0.2 * np.sin(2 * np.pi * t_idx / 12)) \
    * np.exp(rng_mult.normal(0, 0.02, len(t_idx)))

_, _, rem_add = decompose_additive(y_mult, 12)
_, _, rem_log = decompose_additive(np.log(y_mult), 12)
rem_add, rem_log = rem_add[6:-6], rem_log[6:-6]

# The additive fit leaves a yearly pattern behind; the fit on logs does not.
assert acf(rem_add, 12)[12] > 0.4
assert abs(acf(rem_log, 12)[12]) < 0.3
```

Two cautions about logs. They need strictly positive data, so series with zeros need a different treatment (`log(1 + y)` is a common patch, with the drawback that it is no longer a clean multiplicative model). And a forecast made on the log scale and exponentiated back is a forecast of the **median**, not the mean, because the exponential of an average is not the average of the exponentials. For skewed data the mean is higher.

## Baselines you must beat

Before fitting anything, compute the forecasts that need no model at all. They are astonishingly hard to beat on many real series, and a complicated model that loses to them is a bug report.

Write $y_1, \dots, y_T$ for the history and $\hat y_{T+h \mid T}$ for the forecast of the value $h$ steps ahead made at time $T$. The number $h$ is the **horizon**.

| Baseline | Forecast for step $T + h$ | Right when |
|---|---|---|
| Naive | $y_T$ | The series is close to a random walk (prices, many daily metrics) |
| Seasonal naive | The value one season back from the target: $y_{T+h-m}$ for $h \le m$ | Seasonality dominates |
| Moving average | Mean of the last $k$ values | A noisy series around a slowly moving level |
| Drift | $y_T + h \cdot \dfrac{y_T - y_1}{T - 1}$ | A steady trend |

The drift forecast extends the straight line through the first and last observations. The slope in it is just the average of all one-step changes, since those changes telescope to $y_T - y_1$.

```python
def naive_forecast(y, h):
    return np.full(h, y[-1])


def seasonal_naive_forecast(y, h, m):
    """Repeat the last full season. Step k (0-based) copies the value m steps before it."""
    return np.array([y[len(y) - m + (k % m)] for k in range(h)])


def moving_average_forecast(y, h, k):
    return np.full(h, np.mean(y[-k:]))


def drift_forecast(y, h):
    slope = (y[-1] - y[0]) / (len(y) - 1)
    return y[-1] + slope * np.arange(1, h + 1)


def mae(actual, forecast):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(forecast))))


Y_TRAIN, Y_TEST = Y[:120], Y[120:]          # last two years held out
H = len(Y_TEST)
baseline_mae = {
    "naive": mae(Y_TEST, naive_forecast(Y_TRAIN, H)),
    "seasonal naive": mae(Y_TEST, seasonal_naive_forecast(Y_TRAIN, H, 12)),
    "moving average": mae(Y_TEST, moving_average_forecast(Y_TRAIN, H, 12)),
    "drift": mae(Y_TEST, drift_forecast(Y_TRAIN, H)),
}
assert min(baseline_mae, key=baseline_mae.get) == "seasonal naive"
assert np.isclose(np.mean(np.diff(Y_TRAIN)), (Y_TRAIN[-1] - Y_TRAIN[0]) / 119)  # drift slope
```

On this series the seasonal naive forecast has a mean absolute error of about 5.3 over the two held-out years, and the other three are roughly 8 to 9. Its remaining error is almost exactly the trend it ignores: it repeats last year's values while the level keeps rising by 0.3 a month. Keep the number 5.3 in mind. Every model later in the chapter is judged against it.

## Stationarity

### What it means and why models need it

A series is **stationary** when its statistical behavior does not depend on when you look. The working definition (weak stationarity) asks for three things:

- the mean $\mathbb{E}[y_t]$ is the same for every $t$,
- the variance is the same for every $t$,
- the covariance between $y_t$ and $y_{t-k}$ depends only on the gap $k$, not on $t$.

A series with a trend fails the first condition. A series whose swings grow fails the second. A seasonal series fails the first too, since the expected value in July differs from the one in January.

The reason models want stationarity is simple once stated: **a model learns from the past, and that only helps if the future follows the same rules**. With one history you cannot average over parallel worlds, so you average over time instead. A sample mean, a sample correlation or a fitted coefficient computed along the series only estimates something meaningful if that something is constant along the series. Stationarity is what licenses treating different stretches of one series as repeated samples of the same process.

Real series are rarely stationary as they arrive. The classical approach is to transform them until they are (take logs, remove trend and seasonality), model the stationary remainder, and then undo the transformations on the forecasts.

### Random walks and mean reversion

Two processes that look similar on paper behave in opposite ways. Let $\varepsilon_t$ be **white noise**: independent draws with mean zero and variance $\sigma^2$.

$$\text{Random walk:}\quad y_t = y_{t-1} + \varepsilon_t \qquad\qquad \text{AR(1):}\quad y_t = \phi\, y_{t-1} + \varepsilon_t,\ \ \lvert \phi \rvert < 1$$

Unroll the random walk from $y_0 = 0$ and it is the sum of every shock so far, $y_t = \varepsilon_1 + \dots + \varepsilon_t$. Each shock stays in the series forever, so the variance is $t\sigma^2$ and grows without bound. The series wanders and has no level it prefers. Its best forecast is its last value, at every horizon, which is why the naive baseline is so hard to beat on anything that resembles a random walk.

Unroll the AR(1) the same way:

$$y_t = \varepsilon_t + \phi\,\varepsilon_{t-1} + \phi^2 \varepsilon_{t-2} + \cdots$$

Now old shocks are multiplied by ever higher powers of $\phi$ and fade away. The variance is a geometric series:

$$\operatorname{Var}(y_t) = \sigma^2 (1 + \phi^2 + \phi^4 + \cdots) = \frac{\sigma^2}{1 - \phi^2}$$

which is finite exactly when $\lvert \phi \rvert < 1$. This is the **stationarity condition for AR(1)**. Such a series is **mean-reverting**: after a shock it is pulled back toward its mean at a rate set by $\phi$. At $\phi = 1$ the pull vanishes and you have the random walk. For $\lvert \phi \rvert > 1$ the series explodes.

```python
rng_paths = np.random.default_rng(3)
shocks = rng_paths.normal(0, 1, size=(2000, 400))     # 2000 independent paths
random_walks = np.cumsum(shocks, axis=1)
ar1_paths = np.zeros_like(shocks)
for i in range(1, shocks.shape[1]):
    ar1_paths[:, i] = 0.8 * ar1_paths[:, i - 1] + shocks[:, i]

# Random walk: variance across paths grows like t. AR(1): it settles at 1 / (1 - 0.8^2).
assert abs(random_walks[:, 99].var() / 100 - 1) < 0.15
assert abs(random_walks[:, 399].var() / 400 - 1) < 0.15
assert abs(ar1_paths[:, 99].var() - 1 / (1 - 0.64)) < 0.3
assert abs(ar1_paths[:, 399].var() - 1 / (1 - 0.64)) < 0.3
```

### Differencing

The random walk is not stationary, but its changes are: $y_t - y_{t-1} = \varepsilon_t$ is white noise. Taking successive differences is the standard cure for a wandering level.

$$\Delta y_t = y_t - y_{t-1}$$

One difference removes a random-walk level and also turns a linear trend into a constant (the slope). A second difference removes a quadratic trend, though needing two is uncommon and differencing more than necessary adds noise. A series that becomes stationary after $d$ differences is called **integrated of order $d$**, written $I(d)$.

A **seasonal difference** subtracts the value one season ago:

$$\Delta_m y_t = y_t - y_{t-m}$$

It removes a stable seasonal pattern, because the January effect cancels against last January's. Monthly data with trend and seasonality often needs one of each.

```python
def difference(y, lag=1):
    return y[lag:] - y[:-lag]


assert abs(acf(random_walks[0], 1)[1]) > 0.9                  # a walk looks strongly dependent
assert abs(acf(difference(random_walks[0]), 1)[1]) < 0.15     # its changes are just noise

seasonally_differenced = difference(Y, 12)       # removes the yearly cycle AND the linear trend
assert abs(seasonally_differenced.mean() - 12 * 0.3) < 1.0    # what is left: one year of trend
assert seasonally_differenced.std() < 0.5 * Y.std()
```

To forecast, model the differenced series, forecast it, and add the forecasts back up from the last observed value (a cumulative sum). Differencing throws away the level, and integration restores it.

### Unit roots and the idea of the ADF test

A slowly reverting AR(1) with $\phi = 0.97$ and a random walk with $\phi = 1$ look alike in a plot, but one needs differencing and the other does not. The case $\phi = 1$ is called a **unit root**, because the polynomial $1 - \phi z$ that defines the process has its root at $z = 1$.

A natural test is to fit $y_t = c + \phi\, y_{t-1} + \varepsilon_t$ and check whether $\phi$ is significantly below 1. Subtracting $y_{t-1}$ from both sides puts the question in a more convenient form:

$$\Delta y_t = c + \gamma\, y_{t-1} + \varepsilon_t, \qquad \gamma = \phi - 1$$

If $\gamma = 0$ the level of the series has no effect on its next change, which is the random walk. If $\gamma < 0$ a high value is followed by a fall on average, which is mean reversion. The **Dickey-Fuller test** computes the usual t-statistic for $\gamma$ from this regression, with the null hypothesis $\gamma = 0$ (unit root, not stationary).

The catch, and the reason this is a named test, is that under the null hypothesis the regressor $y_{t-1}$ is itself a random walk, and the t-statistic does not follow the t distribution. Its distribution is shifted to the left, so the usual cutoffs reject far too often. With an intercept in the regression the 5% critical value is about $-2.86$, compared with $-1.65$ for a one-sided normal test. The **augmented** Dickey-Fuller (ADF) test adds lagged differences $\Delta y_{t-1}, \Delta y_{t-2}, \dots$ as extra regressors to soak up autocorrelation in the errors, and it uses the same kind of critical values.

```python
def ols_fit(X, y):
    """Least squares with standard errors. Returns (coefficients, standard errors, residuals)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    return beta, se, resid


def dickey_fuller_stat(y):
    """t-statistic of gamma in: diff(y)_t = c + gamma * y_{t-1} + error."""
    dy = np.diff(y)
    X = np.column_stack([np.ones(len(dy)), y[:-1]])
    beta, se, _ = ols_fit(X, dy)
    return beta[1] / se[1]


df_walks = np.array([dickey_fuller_stat(random_walks[i, :200]) for i in range(500)])
df_ar1 = np.array([dickey_fuller_stat(ar1_paths[i, 100:300]) for i in range(500)])

assert np.mean(df_walks < -2.86) < 0.10      # true unit roots: rejected about 5% of the time
assert np.mean(df_walks < -1.65) > 0.30      # the normal cutoff would reject far too often
assert np.mean(df_ar1 < -2.86) > 0.95        # stationary AR(1): the test sees the reversion
```

Read the result the right way round. A small p-value rejects the unit root, which is evidence **for** stationarity. A large one means "could not rule out a random walk", and with short series or $\phi$ close to 1 the test has little power to do so. The KPSS test reverses the hypotheses (its null is stationarity), and the two are often run together. The general logic of null hypotheses and p-values is in [Statistics](../math/statistics#hypothesis-testing).

### Spurious regression

Here is the most expensive mistake that non-stationarity causes. Generate two random walks that have nothing to do with each other and regress one on the other. The slope comes out "significant" most of the time.

```python
def slope_t_stat(x, y):
    X = np.column_stack([np.ones(len(x)), x])
    beta, se, _ = ols_fit(X, y)
    return beta[1] / se[1]


rng_spur = np.random.default_rng(4)
t_levels, t_changes = [], []
for _ in range(500):
    a = np.cumsum(rng_spur.normal(size=200))     # two independent random walks
    b = np.cumsum(rng_spur.normal(size=200))
    t_levels.append(slope_t_stat(a, b))
    t_changes.append(slope_t_stat(np.diff(a), np.diff(b)))

spurious_rate = np.mean(np.abs(t_levels) > 1.96)
honest_rate = np.mean(np.abs(t_changes) > 1.96)
assert spurious_rate > 0.6        # "significant at 5%" in most runs, with no relationship at all
assert honest_rate < 0.10         # regress changes on changes and the false alarms vanish
```

In this run about 85% of the unrelated pairs pass a 5% significance test, when 5% should. The mechanism: each walk drifts in some direction for long stretches, any two long drifts are correlated or anti-correlated over a finite window, and the regression residuals are themselves a wandering series rather than independent noise, so the standard error formula (which assumes independence) is far too small. Two series that both simply trend upward, such as almost any pair of economic totals measured over the same decades, do the same thing.

The defenses are to regress changes on changes, to detrend both series first, or to include lags of the target as regressors. Whenever a regression between two time series shows a high $R^2$ and strongly autocorrelated residuals, suspect this before believing it. The exception is **cointegration**, where two non-stationary series share the same wandering component and some combination of them is stationary; that is a real relationship, and it is tested by checking the regression residuals for a unit root. Separating real relationships from coincident trends is also a central theme of [causal inference](./causal-inference).

## Autocorrelation

### ACF: correlation with your own past

The **autocovariance** at lag $k$ of a stationary series is the covariance between values $k$ steps apart, $\gamma_k = \operatorname{Cov}(y_t, y_{t-k})$, and the **autocorrelation** is that divided by the variance:

$$\rho_k = \frac{\gamma_k}{\gamma_0}, \qquad \hat\rho_k = \frac{\sum_{t=k+1}^{T} (y_t - \bar y)(y_{t-k} - \bar y)}{\sum_{t=1}^{T} (y_t - \bar y)^2}$$

The right-hand formula is the sample estimate, and it is what the `acf` function at the top of the chapter computes. The **autocorrelation function** (ACF) is $\rho_k$ as a function of $k$, and its plot (a correlogram) is the first diagnostic to look at for any series:

- **Slow, almost linear decay from near 1**: the series has a trend or a unit root. Difference it and look again.
- **Spikes at $m$, $2m$, $3m$**: seasonality with period $m$.
- **Nothing outside the noise band**: white noise. There is no linear structure left to model.

For white noise, each $\hat\rho_k$ is approximately normal with mean 0 and standard deviation $1/\sqrt{T}$, so values within $\pm 1.96/\sqrt{T}$ are consistent with no correlation. That is the dashed band on every correlogram. With 20 lags plotted, expect about one to poke outside by chance.

### PACF: the direct effect of each lag

In an AR(1) with $\phi = 0.8$, the value two steps back is correlated with today at $0.8^2 = 0.64$. But that correlation is entirely second-hand: $y_{t-2}$ influences $y_{t-1}$, which influences $y_t$. Once you know $y_{t-1}$, the older value adds nothing.

The **partial autocorrelation** at lag $k$ measures what is left after accounting for the lags in between. Concretely, it is the last coefficient, $\phi_{kk}$, in the best linear prediction of $y_t$ from its previous $k$ values:

$$y_t = \phi_{k1}\, y_{t-1} + \phi_{k2}\, y_{t-2} + \cdots + \phi_{kk}\, y_{t-k} + \text{error}$$

So the PACF at lag 3 answers: "given lags 1 and 2, does lag 3 help?" You could compute it by running $k$ regressions. The **Durbin-Levinson recursion** gets the same numbers from the ACF alone in $O(K^2)$ time for $K$ lags, by updating the order-$k$ coefficients from the order-$(k-1)$ ones:

$$\phi_{kk} = \frac{\rho_k - \sum_{j=1}^{k-1} \phi_{k-1,j}\, \rho_{k-j}}{1 - \sum_{j=1}^{k-1} \phi_{k-1,j}\, \rho_j}, \qquad \phi_{kj} = \phi_{k-1,j} - \phi_{kk}\, \phi_{k-1,k-j}$$

```python
def pacf(x, nlags):
    """Partial autocorrelations at lags 0..nlags by Durbin-Levinson. O(nlags^2) after the ACF."""
    r = acf(x, nlags)
    out = [1.0]
    phi = np.array([])                       # coefficients of the order-(k-1) predictor
    for k in range(1, nlags + 1):
        num = r[k] - phi @ r[k - 1:0:-1]
        den = 1.0 - phi @ r[1:k]
        a = num / den
        phi = np.r_[phi - a * phi[::-1], a]
        out.append(a)
    return np.array(out)


def pacf_by_regression(x, k):
    """Brute force: the last coefficient of an order-k least-squares autoregression."""
    X = np.column_stack([np.ones(len(x) - k)] + [x[k - j:len(x) - j] for j in range(1, k + 1)])
    beta, *_ = np.linalg.lstsq(X, x[k:], rcond=None)
    return beta[-1]


def simulate_arma(phi, theta, n, seed, c=0.0, burn=200):
    """x_t = c + sum phi_j x_{t-j} + e_t + sum theta_j e_{t-j}, with unit-variance noise."""
    rng = np.random.default_rng(seed)
    p, q = len(phi), len(theta)
    e = rng.normal(size=n + burn)
    x = np.zeros(n + burn)
    for i in range(max(p, q), n + burn):
        x[i] = (c + sum(phi[j] * x[i - 1 - j] for j in range(p))
                + e[i] + sum(theta[j] * e[i - 1 - j] for j in range(q)))
    return x[burn:]                          # drop the start-up transient


AR2 = simulate_arma([0.6, -0.3], [], n=4000, seed=5)
MA1 = simulate_arma([], [0.7], n=4000, seed=6)

for k in (1, 2, 3, 4):                       # recursion agrees with brute-force regression
    assert abs(pacf(AR2, 4)[k] - pacf_by_regression(AR2, k)) < 0.01
```

### Reading the pair: which model does the data look like

The two functions together fingerprint the simplest models. The next section defines AR and MA models in full; the pattern to remember is this.

| Process | ACF | PACF |
|---|---|---|
| AR($p$) | Decays gradually (exponentially, or as a damped wave) | **Cuts off after lag $p$** |
| MA($q$) | **Cuts off after lag $q$** | Decays gradually |
| ARMA($p$, $q$) | Decays gradually | Decays gradually |
| White noise | All inside the band | All inside the band |

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="Stem plots of the ACF and PACF for an AR(2) process and an MA(1) process">
  <text x="110" y="32" text-anchor="middle" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">AR(2): ACF decays</text>
  <line x1="40" y1="80" x2="180" y2="80" stroke="currentColor"/>
  <line x1="40" y1="74" x2="180" y2="74" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>
  <line x1="40" y1="86" x2="180" y2="86" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>
  <line x1="57" y1="80" x2="57" y2="47.8" stroke="currentColor" stroke-width="2"/>
  <circle cx="57" cy="47.8" r="2.5" fill="currentColor"/>
  <line x1="74" y1="80" x2="74" y2="81.4" stroke="currentColor" stroke-width="2"/>
  <circle cx="74" cy="81.4" r="2.5" fill="currentColor"/>
  <line x1="91" y1="80" x2="91" y2="90.5" stroke="currentColor" stroke-width="2"/>
  <circle cx="91" cy="90.5" r="2.5" fill="currentColor"/>
  <line x1="108" y1="80" x2="108" y2="85.6" stroke="currentColor" stroke-width="2"/>
  <circle cx="108" cy="85.6" r="2.5" fill="currentColor"/>
  <line x1="125" y1="80" x2="125" y2="80.7" stroke="currentColor" stroke-width="2"/>
  <circle cx="125" cy="80.7" r="2.5" fill="currentColor"/>
  <line x1="142" y1="80" x2="142" y2="78.6" stroke="currentColor" stroke-width="2"/>
  <circle cx="142" cy="78.6" r="2.5" fill="currentColor"/>
  <line x1="159" y1="80" x2="159" y2="79.3" stroke="currentColor" stroke-width="2"/>
  <circle cx="159" cy="79.3" r="2.5" fill="currentColor"/>
  <text x="275" y="32" text-anchor="middle" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">AR(2): PACF stops at 2</text>
  <line x1="205" y1="80" x2="345" y2="80" stroke="currentColor"/>
  <line x1="205" y1="74" x2="345" y2="74" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>
  <line x1="205" y1="86" x2="345" y2="86" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>
  <line x1="222" y1="80" x2="222" y2="47.8" stroke="currentColor" stroke-width="2"/>
  <circle cx="222" cy="47.8" r="2.5" fill="currentColor"/>
  <line x1="239" y1="80" x2="239" y2="101.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="239" cy="101.0" r="2.5" fill="currentColor"/>
  <line x1="256" y1="80" x2="256" y2="80.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="256" cy="80.0" r="2.5" fill="currentColor"/>
  <line x1="273" y1="80" x2="273" y2="80.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="273" cy="80.0" r="2.5" fill="currentColor"/>
  <line x1="290" y1="80" x2="290" y2="80.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="290" cy="80.0" r="2.5" fill="currentColor"/>
  <line x1="307" y1="80" x2="307" y2="80.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="307" cy="80.0" r="2.5" fill="currentColor"/>
  <line x1="324" y1="80" x2="324" y2="80.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="324" cy="80.0" r="2.5" fill="currentColor"/>
  <text x="110" y="142" text-anchor="middle" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">MA(1): ACF stops at 1</text>
  <line x1="40" y1="190" x2="180" y2="190" stroke="currentColor"/>
  <line x1="40" y1="184" x2="180" y2="184" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>
  <line x1="40" y1="196" x2="180" y2="196" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>
  <line x1="57" y1="190" x2="57" y2="157.1" stroke="currentColor" stroke-width="2"/>
  <circle cx="57" cy="157.1" r="2.5" fill="currentColor"/>
  <line x1="74" y1="190" x2="74" y2="190.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="74" cy="190.0" r="2.5" fill="currentColor"/>
  <line x1="91" y1="190" x2="91" y2="190.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="91" cy="190.0" r="2.5" fill="currentColor"/>
  <line x1="108" y1="190" x2="108" y2="190.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="108" cy="190.0" r="2.5" fill="currentColor"/>
  <line x1="125" y1="190" x2="125" y2="190.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="125" cy="190.0" r="2.5" fill="currentColor"/>
  <line x1="142" y1="190" x2="142" y2="190.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="142" cy="190.0" r="2.5" fill="currentColor"/>
  <line x1="159" y1="190" x2="159" y2="190.0" stroke="currentColor" stroke-width="2"/>
  <circle cx="159" cy="190.0" r="2.5" fill="currentColor"/>
  <text x="275" y="142" text-anchor="middle" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">MA(1): PACF decays</text>
  <line x1="205" y1="190" x2="345" y2="190" stroke="currentColor"/>
  <line x1="205" y1="184" x2="345" y2="184" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>
  <line x1="205" y1="196" x2="345" y2="196" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>
  <line x1="222" y1="190" x2="222" y2="157.1" stroke="currentColor" stroke-width="2"/>
  <circle cx="222" cy="157.1" r="2.5" fill="currentColor"/>
  <line x1="239" y1="190" x2="239" y2="209.6" stroke="currentColor" stroke-width="2"/>
  <circle cx="239" cy="209.6" r="2.5" fill="currentColor"/>
  <line x1="256" y1="190" x2="256" y2="177.4" stroke="currentColor" stroke-width="2"/>
  <circle cx="256" cy="177.4" r="2.5" fill="currentColor"/>
  <line x1="273" y1="190" x2="273" y2="198.4" stroke="currentColor" stroke-width="2"/>
  <circle cx="273" cy="198.4" r="2.5" fill="currentColor"/>
  <line x1="290" y1="190" x2="290" y2="184.4" stroke="currentColor" stroke-width="2"/>
  <circle cx="290" cy="184.4" r="2.5" fill="currentColor"/>
  <line x1="307" y1="190" x2="307" y2="193.5" stroke="currentColor" stroke-width="2"/>
  <circle cx="307" cy="193.5" r="2.5" fill="currentColor"/>
  <line x1="324" y1="190" x2="324" y2="187.2" stroke="currentColor" stroke-width="2"/>
  <circle cx="324" cy="187.2" r="2.5" fill="currentColor"/>
  <text x="110" y="238" text-anchor="middle" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">lag 1 to 7</text>
  <text x="275" y="238" text-anchor="middle" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">lag 1 to 7</text>
</svg>
<figcaption>Signatures of the two pure models. Dashed lines are the white-noise band. An AR(2) has exactly two significant partial autocorrelations; an MA(1) has exactly one significant autocorrelation. Whichever plot cuts off sharply tells you the model family and the order.</figcaption>
</figure>

The reason for the AR cutoff is the definition itself: in an AR($p$), $y_t$ depends directly on only $p$ lags, so the direct effect of any older lag is zero. The reason for the MA cutoff is that an MA($q$) value is built from the last $q + 1$ shocks, so two values more than $q$ steps apart share no shocks and are uncorrelated.

```python
band = 1.96 / np.sqrt(4000)                  # about 0.031

ar2_pacf, ar2_acf = pacf(AR2, 8), acf(AR2, 8)
assert abs(ar2_pacf[1]) > 0.4 and abs(ar2_pacf[2]) > 0.25    # two real partial correlations
assert np.all(np.abs(ar2_pacf[3:]) < 0.05)                   # then nothing: PACF cuts off at 2
assert abs(ar2_acf[3]) > 3 * band                            # while the ACF is still going

ma1_acf, ma1_pacf = acf(MA1, 8), pacf(MA1, 8)
assert abs(ma1_acf[1] - 0.7 / (1 + 0.7 ** 2)) < 0.03         # theory: theta / (1 + theta^2)
assert np.all(np.abs(ma1_acf[2:]) < 0.05)                    # ACF cuts off at 1
assert np.all(np.abs(ma1_pacf[1:5]) > 0.1)                   # PACF tails off, alternating in sign
```

Real correlograms are messier than these, with 4,000 clean simulated points. With 100 observations the band is $\pm 0.2$ and the cutoff is a judgment call, which is why order selection by an information criterion (below) is the usual practice and the plots are used as a sanity check.

### White noise checks on residuals

The ACF has a second job that matters more than identifying models: checking them. If a model has captured all the predictable structure, its one-step forecast errors (the **residuals**) should be white noise. If they are autocorrelated, there is information left that a better model would use. If their mean is not zero, the forecasts are biased.

Looking at the residual correlogram is the first check. The **Ljung-Box test** bundles the first $h$ autocorrelations into one number:

$$Q = T(T+2) \sum_{k=1}^{h} \frac{\hat\rho_k^{\,2}}{T - k}$$

Under the null hypothesis of white noise, $Q$ is approximately chi-square with $h$ degrees of freedom (minus the number of fitted ARMA coefficients when applied to model residuals). A large $Q$ rejects whiteness. For $h = 10$ the 5% critical value is 18.31.

```python
def ljung_box(x, h):
    n = len(x)
    r = acf(x, h)[1:]
    return float(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, h + 1))))


white = np.random.default_rng(7).normal(size=4000)
assert ljung_box(white, 10) < 18.31          # noise passes
assert ljung_box(AR2, 10) > 100              # a structured series fails loudly
```

## AR, MA, ARMA and ARIMA

### The building blocks

All four names describe ways of writing a stationary series as a linear function of its own past and of past random shocks $\varepsilon_t$ (white noise with variance $\sigma^2$).

An **autoregressive** model of order $p$, AR($p$), is a regression of the series on its own last $p$ values:

$$y_t = c + \phi_1 y_{t-1} + \phi_2 y_{t-2} + \cdots + \phi_p y_{t-p} + \varepsilon_t$$

A **moving average** model of order $q$, MA($q$), writes the series as a weighted sum of the last $q + 1$ shocks:

$$y_t = \mu + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \cdots + \theta_q \varepsilon_{t-q}$$

The name is unfortunate: this has nothing to do with the moving-average smoother used for the trend earlier. An MA model has a short memory by construction. A shock affects the next $q$ values and is then gone.

An **ARMA($p$, $q$)** model has both kinds of terms. The point of combining them is economy: a process that would need many AR terms can often be described with one AR and one MA term.

An **ARIMA($p$, $d$, $q$)** model is an ARMA($p$, $q$) fitted to the series after differencing it $d$ times. The "I" stands for integrated, since the forecasts are summed back up. The three numbers mean:

| Order | Meaning | Typical values |
|---|---|---|
| $p$ | How many past values enter directly | 0 to 3 |
| $d$ | How many times the series is differenced to make it stationary | 0, 1, rarely 2 |
| $q$ | How many past shocks enter | 0 to 3 |

Several models from earlier are special cases. White noise is ARIMA(0,0,0). The random walk is ARIMA(0,1,0), and with a constant it is the drift baseline. The AR(1) is ARIMA(1,0,0).

**Stationarity of an AR model.** For AR(1) the condition is $\lvert \phi_1 \rvert < 1$, derived above. For general $p$, the condition is that every root $z$ of the polynomial $1 - \phi_1 z - \cdots - \phi_p z^p$ lies outside the unit circle ($\lvert z \rvert > 1$). For AR(1) the single root is $1/\phi_1$, which gives back the same condition. An MA model is always stationary, because it is a finite sum of shocks. MA models have a mirror-image requirement called **invertibility** (roots of $1 + \theta_1 z + \cdots + \theta_q z^q$ outside the unit circle), which makes the shocks recoverable from past data and the parameters unique.

**The mean of an AR model.** Take expectations of both sides of the AR($p$) equation, using stationarity so that every $\mathbb{E}[y_{t-j}]$ equals the same $\mu$:

$$\mu = c + (\phi_1 + \cdots + \phi_p)\,\mu \quad\Longrightarrow\quad \mu = \frac{c}{1 - \phi_1 - \cdots - \phi_p}$$

The constant $c$ is not the mean. Confusing the two is a common source of forecasts that converge to the wrong level.

### Fitting an AR model by least squares

An AR($p$) is a linear regression whose features happen to be lagged copies of the target, so it can be fitted with the [normal equations](./linear-models#solving-it-exactly-the-normal-equations). Build a design matrix with one row per time step $t > p$, containing a 1 and the $p$ previous values, and regress $y_t$ on it. The cost is $O(Tp^2)$ to form and solve, and $O(Tp)$ memory.

```python
def fit_ar(x, p):
    """Least-squares AR(p). Returns (c, phi, sigma2, residuals). O(n p^2) time."""
    X = np.column_stack([np.ones(len(x) - p)] + [x[p - j:len(x) - j] for j in range(1, p + 1)])
    beta, *_ = np.linalg.lstsq(X, x[p:], rcond=None)
    resid = x[p:] - X @ beta
    return beta[0], beta[1:], float(resid @ resid / len(resid)), resid


X_AR = simulate_arma([0.6, -0.3], [], n=4000, seed=5, c=2.0)    # true mean: 2 / (1 - 0.3) = 2.857
c_hat, phi_hat, sigma2_hat, ar_resid = fit_ar(X_AR, 2)

assert np.allclose(phi_hat, [0.6, -0.3], atol=0.04)     # coefficients recovered
assert abs(c_hat - 2.0) < 0.15 and abs(sigma2_hat - 1.0) < 0.05
assert abs(c_hat / (1 - phi_hat.sum()) - X_AR.mean()) < 0.01    # implied mean matches the data
assert ljung_box(ar_resid, 10) < 18.31                  # residuals are white: nothing left to model
```

MA and ARMA models cannot be fitted this way, because their regressors are past shocks, and the shocks are not observed. They are estimated by maximum likelihood with an iterative optimizer: guess the parameters, reconstruct the shocks they imply, score the likelihood, improve the guess. That is what statistical libraries do, and it is the reason this chapter fits only the AR part by hand.

### Forecasts revert to the mean, intervals widen

To forecast an AR model, apply the equation with future shocks replaced by their expected value, zero, and feed each forecast back in as the next input:

$$\hat y_{T+h \mid T} = c + \phi_1\, \hat y_{T+h-1 \mid T} + \cdots + \phi_p\, \hat y_{T+h-p \mid T}$$

where a "forecast" of a value already observed is just that value. For AR(1), write $\mu = c/(1-\phi)$ and the recursion solves in closed form:

$$\hat y_{T+h \mid T} = \mu + \phi^h\,(y_T - \mu)$$

Read it as: start from how far the last observation is from the mean, and shrink that gap by a factor $\phi$ per step. With $\phi = 0.8$, half of today's deviation is gone in about three steps ($0.8^3 = 0.51$). **Forecasts of a stationary model decay to the mean**, and at long horizons the model has nothing to say beyond "the long-run average".

The uncertainty follows from the unrolled form. The actual future value is the forecast plus the shocks that have not happened yet:

$$y_{T+h} - \hat y_{T+h \mid T} = \varepsilon_{T+h} + \phi\,\varepsilon_{T+h-1} + \cdots + \phi^{h-1}\varepsilon_{T+1}$$

so the forecast error variance for AR(1) is

$$\sigma_h^2 = \sigma^2 \left(1 + \phi^2 + \cdots + \phi^{2(h-1)}\right) = \sigma^2\, \frac{1 - \phi^{2h}}{1 - \phi^2}$$

It starts at $\sigma^2$ for one step ahead, **grows with the horizon**, and levels off at the variance of the series itself, $\sigma^2/(1-\phi^2)$. That limit makes sense: at long range the forecast is the mean, and the error of guessing the mean is the spread of the series. For a random walk ($\phi = 1$) the sum does not level off: $\sigma_h^2 = h\sigma^2$, so the interval widens like $\sqrt{h}$ forever.

For a general ARMA model the same argument works with the weights $\psi_j$ of the unrolled form $y_t = \mu + \sum_j \psi_j \varepsilon_{t-j}$, and $\sigma_h^2 = \sigma^2 \sum_{j=0}^{h-1} \psi_j^2$. If the shocks are normal, a 95% **prediction interval** is $\hat y_{T+h \mid T} \pm 1.96\, \sigma_h$.

```python
def forecast_ar(x, c, phi, h):
    """Recursive h-step forecast from the end of x. O(h p)."""
    hist = list(x[-len(phi):])
    out = []
    for _ in range(h):
        nxt = c + sum(phi[j] * hist[-1 - j] for j in range(len(phi)))
        out.append(nxt)
        hist.append(nxt)
    return np.array(out)


def psi_weights(phi, h):
    """First h weights of the unrolled (infinite MA) form of an AR model."""
    psi = [1.0]
    for j in range(1, h):
        psi.append(sum(phi[i] * psi[j - 1 - i] for i in range(min(len(phi), j))))
    return np.array(psi)


ar_fc = forecast_ar(X_AR, c_hat, phi_hat, 20)
ar_mean = c_hat / (1 - phi_hat.sum())
assert abs(ar_fc[0] - ar_mean) > 0.5 and abs(ar_fc[-1] - ar_mean) < 1e-3   # decays to the mean

ar_se = np.sqrt(sigma2_hat * np.cumsum(psi_weights(phi_hat, 20) ** 2))
assert np.all(np.diff(ar_se) >= 0)                      # intervals never narrow with horizon
assert abs(ar_se[-1] - X_AR.std()) < 0.02               # and level off at the series' own spread

# The AR(1) formula, checked against the general psi-weight computation.
assert np.allclose(np.cumsum(psi_weights(np.array([0.8]), 5) ** 2),
                   [(1 - 0.8 ** (2 * h)) / (1 - 0.64) for h in range(1, 6)])

# Coverage: simulate 5000 real futures from the true process and count how many land inside.
rng_future = np.random.default_rng(8)
futures = np.zeros((5000, 10))
for i in range(futures.shape[0]):
    hist = [X_AR[-2], X_AR[-1]]
    for h in range(futures.shape[1]):
        hist.append(2.0 + 0.6 * hist[-1] - 0.3 * hist[-2] + rng_future.normal())
        futures[i, h] = hist[-1]
coverage = np.mean(np.abs(futures - ar_fc[:10]) <= 1.96 * ar_se[:10], axis=0)
assert np.all(np.abs(coverage - 0.95) < 0.02)           # about 95% at every horizon
```

These intervals account only for future shocks. They ignore the error in the estimated coefficients and, more importantly, the possibility that the model is wrong, so real intervals built this way tend to be too narrow.

### ARIMA in practice: difference, fit, integrate

An ARIMA($p$, 1, 0) forecast takes three lines given the pieces above: difference, fit an AR to the changes, and cumulatively sum the forecast changes onto the last level. The example series has changes that follow an AR(1) with a positive mean, so the level wanders upward.

```python
changes = simulate_arma([0.5], [], n=1500, seed=9, c=0.2)    # mean change 0.2 / (1 - 0.5) = 0.4
level_series = 50 + np.cumsum(changes)                        # an ARIMA(1,1,0) series with drift

c_d, phi_d, _, _ = fit_ar(np.diff(level_series), 1)
arima_fc = level_series[-1] + np.cumsum(forecast_ar(np.diff(level_series), c_d, phi_d, 30))

assert abs(phi_d[0] - 0.5) < 0.05
long_run_slope = arima_fc[-1] - arima_fc[-2]
assert abs(long_run_slope - c_d / (1 - phi_d[0])) < 1e-6     # far out: a straight line
assert abs(long_run_slope - 0.4) < 0.08                      # whose slope is the mean change
```

This shows what $d$ does to the long-run shape of a forecast. With $d = 0$ forecasts flatten at the mean. With $d = 1$ they flatten at a constant level (no constant in the model) or continue along a straight line (with one). The forecast changes revert to their mean, so the forecast levels settle into a constant slope. And since errors accumulate through the sum, the intervals of any model with $d \ge 1$ widen without limit.

### Seasonal ARIMA, briefly

Seasonal data needs terms at seasonal lags. **SARIMA** is written ARIMA$(p, d, q)(P, D, Q)_m$: the lowercase orders are as before, $D$ is the number of seasonal differences $y_t - y_{t-m}$, and $P$ and $Q$ count AR and MA terms at lags $m, 2m, \dots$. For example ARIMA$(0,1,1)(0,1,1)_{12}$, a common choice for monthly data, differences the series once regularly and once seasonally and then fits one MA term at lag 1 and one at lag 12. The seasonal part is identified the same way as the regular part, by looking at the ACF and PACF at multiples of $m$. SARIMA handles one seasonal period; for several at once (daily and weekly in hourly data), the usual tools are Fourier terms as regressors or the feature-based models later in this chapter.

### Choosing the orders

A model with more terms always fits the training data at least as well, so training error cannot choose $p$ and $q$. The **Akaike information criterion** adds a penalty for each parameter:

$$\text{AIC} = -2 \log L + 2k$$

where $L$ is the maximized likelihood and $k$ the number of estimated parameters. For Gaussian errors, $-2\log L$ is $T \log \hat\sigma^2$ plus a constant, so the AIC trades a smaller residual variance against a larger $k$. Lower is better. The **BIC** replaces the penalty $2k$ with $k \log T$, which is harsher once $T$ is 8 or more and therefore picks smaller models.

```python
def ar_information_criteria(x, max_p):
    """(p, AIC, BIC) for AR(1..max_p), all fitted on the same rows so they are comparable."""
    out = []
    for p in range(1, max_p + 1):
        X = np.column_stack([np.ones(len(x) - max_p)]
                            + [x[max_p - j:len(x) - j] for j in range(1, p + 1)])
        beta, *_ = np.linalg.lstsq(X, x[max_p:], rcond=None)
        resid = x[max_p:] - X @ beta
        n, k = len(resid), p + 1
        loglik_term = n * np.log(resid @ resid / n)
        out.append((p, loglik_term + 2 * k, loglik_term + k * np.log(n)))
    return out


for seed in (5, 11, 12):
    sample = simulate_arma([0.6, -0.3], [], n=600, seed=seed)
    table = ar_information_criteria(sample, 6)
    aic_choice = min(table, key=lambda row: row[1])[0]
    bic_choice = min(table, key=lambda row: row[2])[0]
    assert bic_choice == 2            # BIC finds the true order in all three samples
    assert aic_choice >= 2            # AIC never underfits here, and sometimes picks 3 or 4
```

The asserts show a known tendency: the AIC leans toward slightly larger models. For forecasting that is often harmless, since an unnecessary coefficient estimated near zero costs little. Automatic procedures search over $(p, q)$ by AIC after choosing $d$ with unit-root tests. Two rules keep the comparison valid: compare only models fitted to the **same data**, which means the same $d$ and $D$ (differencing changes the data, so its likelihood is not comparable), and afterwards check the residuals of the winner for whiteness. A model chosen by AIC with autocorrelated residuals is the best of a bad set.

## Exponential smoothing

ARIMA models describe the correlation structure of a series. **Exponential smoothing** methods come from the opposite direction: they track the components (level, trend, season) directly, updating each one a little with every new observation.

### Simple exponential smoothing

Suppose a series has no trend or seasonality, just a level that drifts slowly. The naive forecast uses only the last value and is jerked around by noise. The mean of all history is smooth but ignores that the level has moved. The compromise is to update a running estimate $\ell_t$ of the level by moving it part of the way toward each new observation:

$$\ell_t = \alpha\, y_t + (1 - \alpha)\, \ell_{t-1}, \qquad 0 < \alpha \le 1$$

and to forecast every future step with the current level: $\hat y_{T+h \mid T} = \ell_T$.

**Where the name comes from.** Substitute the same equation for $\ell_{t-1}$, then for $\ell_{t-2}$, and so on:

$$
\begin{aligned}
\ell_t &= \alpha y_t + (1-\alpha)\left[\alpha y_{t-1} + (1-\alpha)\ell_{t-2}\right] \\
&= \alpha y_t + \alpha(1-\alpha)\, y_{t-1} + \alpha(1-\alpha)^2\, y_{t-2} + \cdots + (1-\alpha)^t\, \ell_0
\end{aligned}
$$

The level is a weighted average of all past observations, with weights $\alpha, \alpha(1-\alpha), \alpha(1-\alpha)^2, \dots$ that shrink by the constant factor $(1-\alpha)$ per step back: an **exponentially weighted moving average**. The weights sum to one, since $\alpha \sum_{j \ge 0} (1-\alpha)^j = 1$. With $\alpha = 0.3$ they are 0.30, 0.21, 0.147, 0.103 and so on. A large $\alpha$ forgets quickly and reacts fast ($\alpha = 1$ is the naive forecast); a small $\alpha$ has a long memory and smooths heavily. A useful rule of thumb is that the weights have an average age of $(1-\alpha)/\alpha$ steps, so $\alpha = 0.1$ has the same average age (9 steps) as a plain average of the last 19 points.

There is a third way to write the same update, the **error-correction form**. With $e_t = y_t - \ell_{t-1}$ the one-step forecast error:

$$\ell_t = \ell_{t-1} + \alpha\, e_t$$

Each step, move the level by a fraction $\alpha$ of the latest surprise. This is a one-parameter cousin of a [gradient descent](../math/optimization) step, and of the constant-step-size value updates in [bandits](../reinforcement-learning/bandits).

```python
def ses_levels(y, alpha):
    """Simple exponential smoothing. level[t] is the forecast for t+1. O(n) time, O(n) space."""
    level = np.empty(len(y))
    level[0] = y[0]
    for t in range(1, len(y)):
        level[t] = alpha * y[t] + (1 - alpha) * level[t - 1]
    return level


y_flat = np.random.default_rng(0).normal(10, 1, 50)
alpha = 0.3
T_last = len(y_flat) - 1
weights = alpha * (1 - alpha) ** np.arange(T_last)                   # 0.30, 0.21, 0.147, ...
explicit = weights @ y_flat[T_last:0:-1] + (1 - alpha) ** T_last * y_flat[0]
assert np.isclose(ses_levels(y_flat, alpha)[-1], explicit)           # recursion == weighted average
assert np.isclose(weights.sum() + (1 - alpha) ** T_last, 1.0)        # weights sum to one
assert np.allclose(ses_levels(y_flat, 1.0), y_flat)                  # alpha = 1 is the naive forecast
```

The parameter $\alpha$ is chosen by minimizing the sum of squared one-step errors over the history, with a one-dimensional search.

Simple exponential smoothing is the steady-state Kalman filter for a random walk observed in noise; see [Probabilistic graphical models](./graphical-models#continuous-state-the-kalman-filter).

### The link to ARIMA(0,1,1)

Simple exponential smoothing looks like a heuristic, but it is the optimal forecast for a specific ARIMA model, and the derivation takes three lines. From the error-correction form, $y_t = \ell_{t-1} + e_t$ and $\ell_{t-1} = \ell_{t-2} + \alpha e_{t-1}$. Then

$$
\begin{aligned}
y_t - y_{t-1} &= (\ell_{t-1} + e_t) - (\ell_{t-2} + e_{t-1}) \\
&= \alpha\, e_{t-1} + e_t - e_{t-1} \\
&= e_t - (1 - \alpha)\, e_{t-1}
\end{aligned}
$$

The differenced series is an MA(1) with coefficient $\theta_1 = -(1-\alpha)$. So if the one-step errors $e_t$ are white noise, the data follow an ARIMA(0,1,1), and conversely, simple exponential smoothing with $\alpha = 1 + \theta_1$ produces the best forecasts for such a series. The intuition for that model is "a random walk observed through noise": the level takes permanent random steps, each observation adds temporary noise on top, and $\alpha$ reflects how much of each surprise is permanent.

```python
def ses_sse(y, alpha):
    level = ses_levels(y, alpha)
    return float(np.sum((y[1:] - level[:-1]) ** 2))


rng_ima = np.random.default_rng(10)
e_ima = rng_ima.normal(size=4001)
y_ima = np.cumsum(e_ima[1:] - 0.6 * e_ima[:-1])       # ARIMA(0,1,1): changes = e_t - 0.6 e_{t-1}

alpha_grid = np.round(np.arange(0.05, 1.0, 0.05), 2)
best_alpha = alpha_grid[np.argmin([ses_sse(y_ima, a) for a in alpha_grid])]
assert np.isclose(best_alpha, 1 - 0.6)                # the best alpha is 1 + theta_1 = 0.4
```

### Holt's method: adding a trend

Simple smoothing forecasts a flat line, so it lags behind any trend. **Holt's linear method** tracks a second component, the slope $b_t$, with its own smoothing parameter $\beta$:

$$
\begin{aligned}
\ell_t &= \alpha\, y_t + (1-\alpha)(\ell_{t-1} + b_{t-1}) \\
b_t &= \beta\,(\ell_t - \ell_{t-1}) + (1-\beta)\, b_{t-1} \\
\hat y_{T+h \mid T} &= \ell_T + h\, b_T
\end{aligned}
$$

The level update compares the new observation with where the old level and slope said it would be. The slope update smooths the most recent change in level. The forecast is a straight line from the current level along the current slope.

A straight line extrapolated forever is a strong claim, and it tends to overshoot at long horizons. The **damped trend** variant multiplies the slope by a factor $\phi$ slightly below 1 at each step ahead, so the forecast curve bends toward a horizontal line. It is a sensible default whenever the horizon is long.

### Holt-Winters: adding seasonality

**Holt-Winters** adds a third component: one seasonal effect per position in the season, each updated only when its turn comes round, with a third parameter $\gamma$. In the additive version:

$$
\begin{aligned}
\ell_t &= \alpha\,(y_t - s_{t-m}) + (1-\alpha)(\ell_{t-1} + b_{t-1}) \\
b_t &= \beta\,(\ell_t - \ell_{t-1}) + (1-\beta)\, b_{t-1} \\
s_t &= \gamma\,(y_t - \ell_t) + (1-\gamma)\, s_{t-m} \\
\hat y_{T+h \mid T} &= \ell_T + h\, b_T + s_{T+h-m} \quad (1 \le h \le m)
\end{aligned}
$$

The level is updated from the seasonally adjusted observation $y_t - s_{t-m}$, and the seasonal effect from the detrended one, $y_t - \ell_t$. The multiplicative version divides where this one subtracts and multiplies in the forecast; alternatively, take logs and use the additive version.

```python
def holt_forecast(y, alpha, beta, h):
    """Holt's linear trend method. O(n + h)."""
    level, slope = y[0], y[1] - y[0]
    for t in range(1, len(y)):
        new_level = alpha * y[t] + (1 - alpha) * (level + slope)
        slope = beta * (new_level - level) + (1 - beta) * slope
        level = new_level
    return level + slope * np.arange(1, h + 1)


def holt_winters_forecast(y, m, alpha, beta, gamma, h):
    """Additive Holt-Winters. O(n + h) time, O(n) space for the seasonal history."""
    level = y[:m].mean()
    slope = (y[m:2 * m].mean() - y[:m].mean()) / m      # average change between first two seasons
    seasonal = list(y[:m] - level)                      # seasonal[t] plays the role of s_{t-m}
    for t in range(len(y)):
        new_level = alpha * (y[t] - seasonal[t]) + (1 - alpha) * (level + slope)
        slope = beta * (new_level - level) + (1 - beta) * slope
        seasonal.append(gamma * (y[t] - new_level) + (1 - gamma) * seasonal[t])
        level = new_level
    n = len(y)
    return np.array([level + (k + 1) * slope + seasonal[n + (k % m)] for k in range(h)])


# On an exact line, Holt continues the line.
assert np.allclose(holt_forecast(3 + 2 * np.arange(20.0), 0.5, 0.3, 3), [43, 45, 47])

hw_mae = mae(Y_TEST, holt_winters_forecast(Y_TRAIN, 12, 0.3, 0.05, 0.1, H))
assert hw_mae < 0.6 * baseline_mae["seasonal naive"]            # trend + season beats season alone
assert mae(Y_TEST, holt_forecast(Y_TRAIN, 0.3, 0.05, H)) > baseline_mae["seasonal naive"]
```

Holt-Winters brings the error on the held-out two years down to about 2.4, against 5.3 for seasonal naive, because it carries the trend forward as well as the seasonal shape. Holt without the seasonal term does worse than seasonal naive here: on this series, missing the season costs more than missing the trend. The noise standard deviation in the data is 2, so a mean absolute error near 1.6 is the floor that no method can beat.

Exponential smoothing and ARIMA overlap heavily (the linear smoothing methods all have ARIMA equivalents) and are the two standard families of **local** statistical models, meaning models fitted to one series at a time. They are fast, need little data, and give prediction intervals. On a single series of a few hundred points they remain the methods to beat.

## Forecasting as supervised learning

### Turning a series into a table

Any one-step forecast is a function from the recent past to the next value. So build a table where each row is one time step, the features describe the past as of that step, and the label is the value to predict. Then any regression model applies. The features come in three kinds:

- **Lag features**: $y_{t-1}, y_{t-2}, \dots$, and seasonal lags such as $y_{t-m}$. A linear model on lags is exactly an AR model.
- **Rolling statistics**: the mean, standard deviation, minimum or maximum over a recent window, such as the average of the last 7 days. These summarize level and volatility in a few numbers and must be computed from values strictly before the forecast time.
- **Calendar features**: month, day of week, hour, holiday flags, days until the next holiday. These are known in advance for any future date, which makes them safe and valuable. Periodic ones are often encoded as a sine and cosine pair so that December sits next to January.

Other series can be added the same way (price, weather, promotions), with one question asked of each: **will this value be known at the moment the forecast is made?** A planned promotion is known in advance. Tomorrow's weather is not, so the model must be given either a lagged value or a weather forecast, and if it is trained on actual weather but served forecasts, its real accuracy will be worse than the backtest says.

```python
def make_supervised(y, lags, horizon=1):
    """Rows of lag features and the target `horizon` steps after the newest lag.

    Row for time t uses y[t - l] for l in lags and predicts y[t + horizon - 1].
    """
    start = max(lags)
    rows = range(start, len(y) - horizon + 1)
    X = np.array([[y[t - l] for l in lags] for t in rows])
    target = np.array([y[t + horizon - 1] for t in rows])
    return X, target


def fit_linear(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta


def predict_linear(beta, X):
    return beta[0] + np.asarray(X) @ beta[1:]


X_demo, y_demo = make_supervised(np.arange(10.0), lags=[1, 2], horizon=1)
assert X_demo[0].tolist() == [1.0, 0.0] and y_demo[0] == 2.0      # features are strictly older
assert X_demo[-1].tolist() == [8.0, 7.0] and y_demo[-1] == 9.0
```

### Recursive and direct multi-step forecasts

A one-step model gives tomorrow. For a horizon of $h$ steps there are two basic strategies.

**Recursive**: train one one-step model and apply it $h$ times, feeding each prediction back in as if it were an observation. This is what `forecast_ar` did. It needs one model and produces a coherent path, but errors compound: step 5 is predicted from four earlier predictions, and the model was only ever trained on real inputs.

**Direct**: train a separate model for each horizon, where model $k$ maps the features at time $t$ straight to $y_{t+k}$. No prediction is ever fed back, so errors do not compound and each model is tuned for its own horizon. The cost is $h$ models, each seeing slightly fewer training rows, and forecasts for neighboring horizons that need not be consistent with each other.

```python
LAGS = list(range(1, 14))                    # the last 13 months: covers lag 12 and its neighbors


def recursive_forecast(y, lags, h):
    beta = fit_linear(*make_supervised(y, lags, horizon=1))
    hist = list(y)
    for _ in range(h):
        hist.append(predict_linear(beta, [hist[-l] for l in lags]))
    return np.array(hist[len(y):])


def direct_forecast(y, lags, h):
    out = []
    for k in range(1, h + 1):                # one model per horizon
        beta_k = fit_linear(*make_supervised(y, lags, horizon=k))
        out.append(predict_linear(beta_k, [y[len(y) - l] for l in lags]))
    return np.array(out)


recursive_mae = mae(Y_TEST, recursive_forecast(Y_TRAIN, LAGS, H))
direct_mae = mae(Y_TEST, direct_forecast(Y_TRAIN, LAGS, H))
assert recursive_mae < 0.5 * baseline_mae["seasonal naive"]
assert direct_mae < 0.5 * baseline_mae["seasonal naive"]
```

Both come in near 2, well under the seasonal naive baseline and in the same range as Holt-Winters. Neither strategy wins in general. Recursive tends to do better when the one-step model is close to correct, direct when it is misspecified and the horizon is long. A third option is a single model that outputs all $h$ values at once (a multi-output model), which is what most neural forecasters do.

Calendar features alone can also carry a seasonal series. A straight line in time plus one sine and cosine pair describes the helper series completely:

```python
def calendar_features(t, m=12):
    return np.column_stack([np.sin(2 * np.pi * t / m), np.cos(2 * np.pi * t / m)])


X_cal = np.column_stack([t_idx, calendar_features(t_idx)])
beta_cal = fit_linear(X_cal[:120], Y_TRAIN)
calendar_mae = mae(Y_TEST, predict_linear(beta_cal, X_cal[120:]))
assert abs(beta_cal[1] - 0.3) < 0.02         # slope recovered
assert calendar_mae < 2.0                    # close to the noise floor of about 1.6
```

This model wins on the helper series because the series was generated from exactly this form. On real data a fixed line and a fixed seasonal shape are strong assumptions, and lag features adapt where they cannot.

### Gradient boosting on lags

The feature table is where [gradient-boosted trees](./trees-and-ensembles#gradient-boosting) come in. They handle hundreds of features of mixed types, find interactions (a promotion matters more on a weekend), cope with missing values, and need no scaling. Lag, rolling and calendar features fed to a boosted tree model is the standard industrial recipe for demand forecasting, and the M5 competition discussed below was won by it.

### Why trees cannot extrapolate a trend

A regression tree predicts the average training target of whichever leaf an input lands in. Its output is therefore always between the smallest and largest target it saw in training. A boosted ensemble is a sum of such trees and is bounded the same way in practice. So a tree model can never forecast a value above the historical maximum, and on a growing series that is precisely what is needed.

```python
def fit_tree_1d(x, y, depth, min_leaf=10):
    """A tiny regression tree on one feature. Leaves predict the mean of their targets."""
    if depth == 0 or len(x) < 2 * min_leaf:
        return float(np.mean(y))
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    best = None
    for i in range(min_leaf, len(xs) - min_leaf + 1):
        sse = ys[:i].var() * i + ys[i:].var() * (len(ys) - i)
        if best is None or sse < best[0]:
            best = (sse, (xs[i - 1] + xs[i]) / 2, i)
    _, threshold, i = best
    return (threshold,
            fit_tree_1d(xs[:i], ys[:i], depth - 1, min_leaf),
            fit_tree_1d(xs[i:], ys[i:], depth - 1, min_leaf))


def predict_tree_1d(tree, x):
    while isinstance(tree, tuple):
        tree = tree[1] if x <= tree[0] else tree[2]
    return tree


rng_tree = np.random.default_rng(11)
t_line = np.arange(100.0)
y_line = 5 + 2 * t_line + rng_tree.normal(0, 1, 100)      # a clean upward trend
t_tr, t_te, y_tr, y_te = t_line[:80], t_line[80:], y_line[:80], y_line[80:]

tree_raw = fit_tree_1d(t_tr, y_tr, depth=3)
pred_raw = np.array([predict_tree_1d(tree_raw, v) for v in t_te])
assert pred_raw.max() <= y_tr.max()                       # never above anything seen in training
assert np.ptp(pred_raw) == 0                              # every future step lands in one leaf
assert mae(y_te, pred_raw) > 20                           # and the trend runs away from it
```

The tree predicts one flat value for the entire future, the mean of the last leaf, while the truth keeps climbing. The same thing happens with lag features: lags of a future value exceed every lag seen in training, and all of them fall into the outermost leaves.

The fixes all have the same shape: **make the target something that stays in a fixed range, and let a simple component carry the trend.**

```python
# Fix 1: remove the trend with a linear model, let the tree model what is left.
beta_trend = fit_linear(t_tr[:, None], y_tr)
tree_resid = fit_tree_1d(t_tr, y_tr - predict_linear(beta_trend, t_tr[:, None]), depth=3)
pred_detrended = predict_linear(beta_trend, t_te[:, None]) \
    + np.array([predict_tree_1d(tree_resid, v) for v in t_te])
assert mae(y_te, pred_detrended) < 1.5

# Fix 2: predict the change instead of the level, then add the changes back up.
tree_diff = fit_tree_1d(t_tr[1:], np.diff(y_tr), depth=3)
pred_diff = y_tr[-1] + np.cumsum([predict_tree_1d(tree_diff, v) for v in t_te])
assert mae(y_te, pred_diff) < 0.25 * mae(y_te, pred_raw)
```

In practice the options are: difference the target (predict $y_t - y_{t-1}$ or $y_t - y_{t-m}$); predict a ratio to a recent level such as $y_t$ divided by the trailing mean; subtract a fitted trend first and model the residuals; or use a boosting library's option to fit linear models in the leaves. The same reasoning applies to the features: a raw lag of a trending series drifts out of the training range, while a lag expressed relative to the recent level does not.

### Global models across many series

ARIMA and exponential smoothing are fitted per series. A retailer with 50,000 products then has 50,000 small models, each learning its seasonal shape from a few years of its own noisy history. A **global model** is one model trained on rows pooled from all the series, usually with features that identify or describe the series (category, store, price band). What one product cannot teach about the shape of December, ten thousand similar products can. This pooling is often called cross-learning.

Because series differ in scale by orders of magnitude, each one is normally scaled first (divide by its own mean or recent level) and the forecast scaled back. The comparison below uses 200 short series that share the same dynamics at very different levels. A local AR(3) for each one has to estimate four numbers from eleven training rows; the global model estimates the same four from all 2,200.

```python
rng_many = np.random.default_rng(12)
n_series, length = 200, 15
series_set = []
for _ in range(n_series):
    z = simulate_arma([0.7], [], n=length, seed=int(rng_many.integers(1_000_000)))
    series_set.append(rng_many.uniform(10, 1000) * (1 + 0.1 * z))     # same dynamics, own scale

GLOBAL_LAGS = [1, 2, 3]
pooled_X, pooled_y = [], []
for s in series_set:
    scaled = s[:-1] / s[:-1].mean()                       # last point of each series is held out
    Xs, ys = make_supervised(scaled, GLOBAL_LAGS)
    pooled_X.append(Xs)
    pooled_y.append(ys)
beta_global = fit_linear(np.vstack(pooled_X), np.concatenate(pooled_y))

local_err, global_err = [], []
for s in series_set:
    scale = s[:-1].mean()
    scaled = s[:-1] / scale
    beta_local = fit_linear(*make_supervised(scaled, GLOBAL_LAGS))
    last_lags = [scaled[-l] for l in GLOBAL_LAGS]
    local_err.append(abs(predict_linear(beta_local, last_lags) - s[-1] / scale))
    global_err.append(abs(predict_linear(beta_global, last_lags) - s[-1] / scale))

assert np.mean(global_err) < 0.95 * np.mean(local_err)    # pooling wins when each series is short
```

The trade is the usual one between bias and variance. A global model assumes the series behave alike after scaling. When they do, it has far more data per parameter. When they do not, a flexible global model (boosted trees or a neural network with series-level features) can still learn group-specific behavior, but a single unusual series with a long history may be served better by its own local model. Global models also solve the **cold-start** problem: a product with two weeks of history can be forecast from what similar products did.

## Evaluating forecasts

### Why random K-fold leaks

[Cross-validation](./evaluation-metrics#cross-validation) estimates how a model does on unseen data by holding out random folds. On a time series the held-out points are surrounded on both sides by training points, and because neighbors are correlated, the model is in effect shown the answer. It is asked to **interpolate** between known values. A forecaster has to **extrapolate** past the end of the data, which is a much harder problem.

The demonstration below uses a random walk, for which the best possible one-step forecast is the previous value and its expected absolute error is known ($\sigma\sqrt{2/\pi} \approx 0.80$ for unit shocks). The "model" predicts a held-out point by averaging its nearest known neighbors in time. Under random 5-fold it appears to beat the best possible forecaster.

```python
def nearest_neighbor_in_time(train_idx, y, t):
    """Predict y[t] as the mean of the closest training point on each side (if any)."""
    left = train_idx[train_idx < t]
    right = train_idx[train_idx > t]
    values = ([y[left.max()]] if len(left) else []) + ([y[right.min()]] if len(right) else [])
    return float(np.mean(values))


walk = np.cumsum(np.random.default_rng(13).normal(size=600))
fold_of = np.random.default_rng(14).permutation(len(walk)) % 5

kfold_errors = []
for f in range(5):
    train_idx = np.flatnonzero(fold_of != f)
    kfold_errors += [abs(nearest_neighbor_in_time(train_idx, walk, t) - walk[t])
                     for t in np.flatnonzero(fold_of == f)]
kfold_mae = float(np.mean(kfold_errors))

# Honest version: the same rule, but only points before t are available. That is the naive forecast.
forward_mae = float(np.mean(np.abs(np.diff(walk))))

assert forward_mae > 0.7                 # the true difficulty of the problem
assert kfold_mae < 0.9 * forward_mae     # random folds report an error better than is achievable
```

Any flexible model does what this toy does. Give gradient boosting a time index or closely spaced lags, score it with shuffled folds, and it will look excellent and then fail in production. The rule from the cross-validation chapter, [never shuffle time series](./evaluation-metrics#rules-that-keep-cross-validation-honest), exists for this reason.

### Time-based splits and rolling-origin backtesting

The honest protocol mimics deployment: train on everything up to some time, forecast the next $h$ steps, compare with what happened. One such split gives one noisy estimate that depends on which period happened to be last. **Rolling-origin evaluation** (also called backtesting or time series cross-validation) repeats it at many **forecast origins** and averages.

<figure>
<svg viewBox="0 0 360 262" width="360" role="img" aria-label="Rolling-origin backtest folds: expanding training windows and sliding training windows, each followed by a gap and a test block later in time">
  <text x="20" y="18" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="600">Expanding window</text>
  <rect x="20" y="28" width="120" height="14" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <rect x="150" y="28" width="45" height="14" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <rect x="20" y="50" width="165" height="14" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <rect x="195" y="50" width="45" height="14" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <rect x="20" y="72" width="210" height="14" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <rect x="240" y="72" width="45" height="14" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <rect x="20" y="94" width="255" height="14" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <rect x="285" y="94" width="45" height="14" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <text x="20" y="136" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="600">Sliding window</text>
  <rect x="20" y="146" width="120" height="14" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <rect x="150" y="146" width="45" height="14" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <rect x="65" y="168" width="120" height="14" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <rect x="195" y="168" width="45" height="14" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <rect x="110" y="190" width="120" height="14" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <rect x="240" y="190" width="45" height="14" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <rect x="155" y="212" width="120" height="14" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <rect x="285" y="212" width="45" height="14" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <line x1="20" y1="240" x2="334" y2="240" stroke="currentColor"/>
  <path d="M334 236 L342 240 L334 244 Z" fill="currentColor"/>
  <text x="20" y="256" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">time</text>
  <rect x="150" y="246" width="12" height="12" fill="currentColor" fill-opacity="0.18" stroke="currentColor"/>
  <text x="167" y="256" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">train</text>
  <rect x="210" y="246" width="12" height="12" fill="currentColor" fill-opacity="0.7" stroke="currentColor"/>
  <text x="227" y="256" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">test (after a gap)</text>
</svg>
<figcaption>Rolling-origin backtesting. Each row is one fold: fit on the light block, forecast the dark block. The origin moves forward between folds. An expanding window keeps all history; a sliding window keeps a fixed amount. A gap between the blocks stands in for any delay between the last usable data and the first forecast step.</figcaption>
</figure>

The choices:

- **Expanding window**: each fold trains on all data before the origin. It uses the most data and matches how most systems are retrained.
- **Sliding window**: each fold trains on a fixed-length window ending at the origin. Use it when old data is no longer representative, or to learn how much history the model needs.
- **Horizon**: the test block should be as long as the horizon you will forecast in production, and errors should be reported per step ahead, since step 1 and step 28 are different problems.
- **Step**: how far the origin moves between folds. Smaller steps give more folds, which are more correlated with each other and cost more compute.
- **Gap** (also called an embargo): leave out some points between train and test. This is needed when production forecasts are made with a delay (data for yesterday arrives tomorrow), and when labels or features span several steps, so that the last training rows overlap the first test rows. A label defined as "sales over the next 7 days" at the last training time covers the first six test days; a gap of at least 6 removes the overlap.

```python
def rolling_origin_splits(n, initial, horizon, step=1, gap=0, window=None):
    """Yield (train_idx, test_idx) pairs for backtesting.

    initial: number of points before the first origin. window=None gives an expanding
    training set; an integer gives a sliding window of that length. O(1) folds of O(n) indices.
    """
    origin = initial
    while origin + gap + horizon <= n:
        start = 0 if window is None else origin - window
        yield np.arange(start, origin), np.arange(origin + gap, origin + gap + horizon)
        origin += step


def test_rolling_origin_expanding():
    folds = list(rolling_origin_splits(n=20, initial=10, horizon=3, step=2))
    assert len(folds) == 4                                 # origins 10, 12, 14, 16
    assert [len(tr) for tr, _ in folds] == [10, 12, 14, 16]
    for tr, te in folds:
        assert tr.max() < te.min()                         # every training point precedes the test
        assert len(te) == 3 and te.max() < 20
        assert te.min() == tr.max() + 1                    # no gap by default


def test_rolling_origin_sliding_with_gap():
    folds = list(rolling_origin_splits(n=30, initial=10, horizon=4, step=5, gap=2, window=8))
    assert len(folds) == 3                                 # origins 10, 15, 20
    for tr, te in folds:
        assert len(tr) == 8                                # fixed-size training window
        assert te.min() - tr.max() == 3                    # two points skipped between them
    assert folds[0][0].tolist() == list(range(2, 10))
    assert folds[-1][1].tolist() == [22, 23, 24, 25]


def test_rolling_origin_brute_force():
    """Compare with a direct enumeration of every valid origin."""
    for n, initial, horizon, step, gap in [(25, 5, 3, 1, 0), (40, 12, 6, 4, 3), (9, 9, 1, 1, 0)]:
        expected = [o for o in range(initial, n, step) if o + gap + horizon <= n]
        got = [int(tr.max()) + 1 for tr, _ in rolling_origin_splits(n, initial, horizon, step, gap)]
        assert got == expected


def backtest(y, forecaster, splits):
    """Absolute errors by horizon. Returns an array of shape (n_folds, horizon)."""
    return np.array([np.abs(y[te] - forecaster(y[tr], len(te))) for tr, te in splits])


folds_12 = list(rolling_origin_splits(len(Y), initial=72, horizon=12, step=6))
bt_snaive = backtest(Y, lambda hist, h: seasonal_naive_forecast(hist, h, 12), folds_12)
bt_hw = backtest(Y, lambda hist, h: holt_winters_forecast(hist, 12, 0.3, 0.05, 0.1, h), folds_12)
assert bt_snaive.shape == (11, 12)
assert bt_hw.mean() < bt_snaive.mean()                     # the earlier ranking holds across origins
```

The forecaster is refitted inside every fold, on that fold's training data only. So is everything else that learns from data: scalers, imputation values, feature selection, hyperparameter choices. Tuning hyperparameters on the same folds used to report the final score makes that score optimistic; keep the most recent period as a final untouched test, as with any [model selection](./evaluation-metrics#rules-that-keep-cross-validation-honest).

### Point forecast metrics

Write $e_t = y_t - \hat y_t$ for the errors over the test points. The general [regression metrics](./evaluation-metrics#regression-metrics) apply, with some forecasting-specific additions.

| Metric | Formula | Notes |
|---|---|---|
| MAE | $\operatorname{mean}(\lvert e_t \rvert)$ | In the units of the data. Minimized by forecasting the median |
| RMSE | $\sqrt{\operatorname{mean}(e_t^2)}$ | Same units, punishes large misses more. Minimized by the mean |
| MAPE | $100 \cdot \operatorname{mean}(\lvert e_t / y_t \rvert)$ | Unit-free, but see below |
| sMAPE | $200 \cdot \operatorname{mean}\left(\dfrac{\lvert e_t \rvert}{\lvert y_t \rvert + \lvert \hat y_t \rvert}\right)$ | Bounded by 200, still not symmetric |
| MASE | $\dfrac{\operatorname{mean}(\lvert e_t \rvert)}{\text{in-sample MAE of the naive forecast}}$ | Unit-free, safe with zeros in the data |

MAE and RMSE cannot be averaged across series of different scales: a product selling thousands a day would dominate one selling a few. That is the motivation for the unit-free metrics, and each has a catch.

**MAPE** is the most widely reported and the most flawed. It is undefined when an actual value is zero and explodes when one is near zero. It only makes sense for quantities with a true zero (not temperature in Celsius). And it is lopsided: a forecast that is too low can cost at most 100% (forecasting zero), while one that is too high has no upper limit. A model selected by MAPE is therefore pushed toward under-forecasting.

**sMAPE** divides by the average of actual and forecast to fix the lopsidedness. It does bound the error, but for the same absolute miss it now penalizes under-forecasts more than over-forecasts, and it is still unstable when both values are near zero. The authors of the first further-reading entry recommend against it.

**MASE** (mean absolute scaled error) divides the test MAE by the MAE that the one-step naive forecast achieved on the **training** data. For seasonal data the seasonal naive forecast is used, which gives:

$$\text{MASE} = \frac{\operatorname{mean}_{\text{test}} \lvert e_t \rvert}{\dfrac{1}{T-m}\sum_{t=m+1}^{T} \lvert y_t - y_{t-m} \rvert}$$

The denominator is a property of the series alone, so it is never zero unless the series is constant, and the result has a direct reading: below 1 means better than the naive method was in-sample, above 1 means worse. It is the safest default for comparing across series.

```python
def rmse(actual, forecast):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(forecast)) ** 2)))


def mape(actual, forecast):
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(100 * np.mean(np.abs((actual - forecast) / actual)))


def smape(actual, forecast):
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(200 * np.mean(np.abs(actual - forecast) / (np.abs(actual) + np.abs(forecast))))


def mase(actual, forecast, train, m=1):
    scale = np.mean(np.abs(train[m:] - train[:-m]))
    return mae(actual, forecast) / float(scale)


# MAPE: being 2x too low costs 50%, being 2x too high costs 100%.
assert np.isclose(mape([100], [50]), 50) and np.isclose(mape([50], [100]), 100)
# sMAPE treats that swap symmetrically ...
assert np.isclose(smape([100], [50]), smape([50], [100]))
# ... but for the same absolute miss of 50 it punishes the low forecast more.
assert smape([100], [50]) > smape([100], [150])
# RMSE >= MAE always, with equality only when every error has the same size.
assert rmse([0, 0, 0, 0], [1, 1, 1, 5]) > mae([0, 0, 0, 0], [1, 1, 1, 5])
# MASE of Holt-Winters on the helper series, scaled by in-sample seasonal naive error.
assert mase(Y_TEST, holt_winters_forecast(Y_TRAIN, 12, 0.3, 0.05, 0.1, H), Y_TRAIN, m=12) < 1.0
```

Whatever the metric, report it next to the same metric for a naive baseline, per horizon. "MAPE of 12%" means nothing alone. "12% against 19% for seasonal naive" means something. And choose the metric to match the decision: the forecast that minimizes MAE is a median and the one that minimizes RMSE is a mean, and for skewed demand those are different numbers.

### Quantile forecasts and pinball loss

A point forecast answers "what is the most likely value?". Most decisions need "how high might it go?". A shop that stocks the median demand runs out half the time. A **quantile forecast** $\hat q_\tau$ is a number that the outcome should fall below with probability $\tau$.

Quantile forecasts are scored with the **pinball loss** (quantile loss):

$$
L_\tau(y, \hat q) = \begin{cases} \tau\,(y - \hat q) & \text{if } y \ge \hat q \\ (1 - \tau)\,(\hat q - y) & \text{if } y < \hat q \end{cases}
$$

For $\tau = 0.9$, an outcome above the forecast costs 0.9 per unit and one below costs 0.1 per unit. The forecast is pushed up until being exceeded is rare enough that the two costs balance, and that happens exactly when 90% of outcomes fall below it. At $\tau = 0.5$ the loss is half the absolute error, which is why MAE is minimized by the median. Averaging the pinball loss over a grid of quantile levels scores a whole predictive distribution. Training a model with this loss instead of squared error (boosting libraries and neural networks both support it) gives a quantile forecaster.

```python
def pinball_loss(actual, q_forecast, tau):
    diff = np.asarray(actual, float) - np.asarray(q_forecast, float)
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))


demand = np.random.default_rng(15).gamma(shape=2.0, scale=10.0, size=5000)    # skewed, like sales
candidates = np.linspace(0, 100, 1001)
for tau in (0.1, 0.5, 0.9):
    best = candidates[np.argmin([pinball_loss(demand, c, tau) for c in candidates])]
    assert abs(best - np.quantile(demand, tau)) < 0.2      # the minimizer is the tau-quantile

assert np.isclose(pinball_loss([10.0], [7.0], 0.5), 0.5 * 3.0)                # half the abs error
```

### Prediction intervals

A **prediction interval** is a range that should contain the future value with a stated probability; an 80% interval is the pair of 10% and 90% quantile forecasts. It is not a [confidence interval](../math/statistics#confidence-intervals) for a parameter: it has to cover the randomness of the outcome itself, so it does not shrink to zero with more data.

Three ways to get one, in increasing order of how little they assume:

1. **From the model's formula**, as in the AR section: $\hat y \pm z\, \sigma_h$. Fast, but it assumes normal errors and a correct model.
2. **From quantile models**: train for the 10% and 90% quantiles with pinball loss.
3. **From backtest errors**: run a rolling-origin backtest, collect the actual errors at each horizon, and use their empirical quantiles as the interval offsets. This makes no distributional assumption and automatically includes the model's real-world misses. It is the idea behind conformal prediction.

Whichever is used, check **calibration** on held-out origins: an 80% interval should contain the outcome about 80% of the time, at each horizon. Intervals should also widen with the horizon. The code builds 80% intervals for a naive forecaster from backtest errors on one stretch of a random walk and checks them on a later stretch.

```python
walk_long = np.cumsum(np.random.default_rng(16).normal(size=9000))
HORIZON = 8
splits_all = list(rolling_origin_splits(len(walk_long), initial=100, horizon=HORIZON, step=4))
signed_errors = np.array([walk_long[te] - naive_forecast(walk_long[tr], HORIZON)
                          for tr, te in splits_all])
calib, check = signed_errors[:1100], signed_errors[1100:]

lower = np.quantile(calib, 0.10, axis=0)          # one offset per horizon
upper = np.quantile(calib, 0.90, axis=0)
covered = np.mean((check >= lower) & (check <= upper), axis=0)

assert np.all(np.abs(covered - 0.80) < 0.06)      # calibrated at every horizon
widths = upper - lower
assert np.all(np.diff(widths) > 0)                # wider further out
assert abs(widths[7] / widths[0] - np.sqrt(8)) < 0.5   # random walk: width grows like sqrt(h)
```

Intervals with a coverage guarantee that holds for any model come from [conformal prediction](./robustness-and-uncertainty#conformal-prediction).

## Leakage specific to time series

The general forms of [leakage](./features-and-dimensionality#data-leakage) all apply. Time adds its own, and they are easy to commit because the offending code looks innocent.

**Features computed with future data.** Anything fitted on the whole series before splitting has seen the test period: a scaler's mean, a decomposition's seasonal effects, a centered moving average, a smoothing filter, target encodings of categories, a per-series "average sales" feature. Each must be computed inside the fold from training data only.

**Rolling windows that include the present.** This is the classic. A feature described as "7-day average" is computed with a library call whose window ends at the current row, so it contains the very value being predicted. The fix is to shift the series by one step before rolling, so that the window ends at $t - 1$.

The demonstration predicts white noise, which is unpredictable by construction. A correct model must score an $R^2$ of about zero. With a 3-point rolling mean that includes the current value, the target is one third of the feature, and the model "explains" a third of the variance.

```python
noise_target = np.random.default_rng(17).normal(size=5000)


def rolling_mean_including_present(y, k):
    return np.array([y[t - k + 1:t + 1].mean() for t in range(k, len(y))])     # window ends at t


def rolling_mean_past_only(y, k):
    return np.array([y[t - k:t].mean() for t in range(k, len(y))])             # window ends at t-1


def r_squared(feature, target):
    beta = fit_linear(feature[:, None], target)
    resid = target - predict_linear(beta, feature[:, None])
    return 1 - resid.var() / target.var()


target_rows = noise_target[3:]
leaky_r2 = r_squared(rolling_mean_including_present(noise_target, 3), target_rows)
clean_r2 = r_squared(rolling_mean_past_only(noise_target, 3), target_rows)
assert abs(leaky_r2 - 1 / 3) < 0.03      # "predicts" pure noise: one third of the variance
assert abs(clean_r2) < 0.01              # the honest feature knows nothing, as it should
```

**Features unavailable at the forecast horizon.** A model that forecasts 7 days ahead cannot use lag 1 of the target date, because that value is 6 days in the future when the forecast is made. For horizon $h$ the newest usable lag is $h$. Recursive forecasting works around this with predicted lags; direct models must simply not have the feature.

**Late and revised data.** If yesterday's numbers arrive with a two-day delay, or are corrected a month later, then a backtest that uses the final values at their nominal timestamps is using data the model would not have had. The remedy is to record when each value became known and to build features "as of" the forecast time.

**Other series that know the future.** A sibling product's sales on the target day, an end-of-day total used to predict an afternoon, a "stockout" flag recorded after the fact. For each feature ask when it would be available, not what date it is labeled with.

The warning signs are the same as for any leakage: a result that is too good, a single feature with implausible importance, and a large drop from backtest to live performance.

## Hierarchical and intermittent demand

Business forecasts usually come in a **hierarchy**: item within store within region within country. Forecasting each level separately gives numbers that do not add up, which planners cannot use. The simple fixes are **bottom-up** (forecast the leaves and sum, which keeps item-level detail but the leaves are the noisiest series) and **top-down** (forecast the total and split by historical proportions, which is stable but blind to item-level changes). **Reconciliation** methods forecast every level and then adjust all the forecasts together, by a least-squares projection, into the nearest set that adds up, and this often improves accuracy across the levels. At the bottom of such hierarchies sits **intermittent demand**: series that are mostly zeros with occasional sales, such as spare parts. Percentage errors are undefined there, and a model minimizing absolute error will sensibly forecast zero forever, which is useless for stocking. The standard approaches model the two things separately, how large a sale is when it happens and how often sales happen (Croston's method smooths each with exponential smoothing), or forecast a count distribution such as a [Poisson](../math/distributions#poisson) or [negative binomial](../math/distributions#negative-binomial) and evaluate with quantile losses.

Flagging unusual points in a series is usually done on forecast residuals; see [Anomaly detection](./clustering#anomaly-detection).

## Deep forecasters, briefly

Neural networks enter forecasting as global models: one network trained across many series, mapping a window of history (plus covariates) to the next $h$ values or to a distribution over them. The building blocks, [recurrent networks](../deep-learning/architectures#recurrent-neural-networks) and [attention](../deep-learning/architectures#attention), are covered in their own chapter. The landmarks:

- **DeepAR** (Salinas, Flunkert and Gasthaus, 2017) trains an autoregressive recurrent network on a large collection of related series. Instead of a point forecast it outputs the parameters of a probability distribution for the next value, and sample paths are generated by feeding draws back in, which gives a full predictive distribution.
- **N-BEATS** (Oreshkin, Carpov, Chapados and Bengio, 2019) uses no recurrence or attention at all: a deep stack of fully connected blocks, where each block emits a forecast and a "backcast" of its input, and the next block works on what the previous ones failed to explain. Its authors reported beating the winner of the M4 competition, a hybrid of neural and statistical methods, by about 3%.
- **Temporal Fusion Transformer** (Lim, Arik, Loeff and Pfister, 2019) is built for the messy inputs of real problems: static attributes of each series, covariates known in advance (calendar, planned prices) and covariates only observed in the past. It combines recurrent layers for local patterns, self-attention for long-range ones, and learned variable selection that also makes the model partly interpretable. It forecasts several quantiles at once.
- **PatchTST** (Nie, Nguyen, Sinthong and Kalagnanam, 2022) feeds a transformer short segments of the series ("patches") as tokens instead of single time points, which keeps local shape in each token and cuts the cost of attention over a long history. Each variable is processed as its own univariate series with shared weights.
- **Pretrained "foundation" forecasters** are trained once on a very large and varied collection of series and then applied to new series without any fitting (zero-shot). Chronos (Ansari and colleagues, 2024) scales and quantizes values into a fixed vocabulary of tokens and trains a T5 language-model architecture on them with cross-entropy; TimesFM (Das, Kong, Sen and Zhou, 2023) is a decoder-only transformer over patches. Both papers report zero-shot accuracy on unseen datasets that is close to, and sometimes better than, models trained on those datasets.

### What the evidence says

The record is more mixed than the model names suggest, and the pattern in it is consistent.

- **On single, short series, simple statistical methods have held up.** A 2018 study by Makridakis, Spiliotis and Assimakopoulos compared eight machine learning methods with eight statistical ones on 1,045 monthly series, each model fitted to one series at a time. The statistical methods were more accurate at every horizon and far cheaper to compute.
- **Learning across many related series is where machine learning wins.** The M5 competition (2020) asked for forecasts of roughly 42,840 hierarchical Walmart sales series with prices, promotions and calendar events. The winning accuracy entry combined recursive and direct LightGBM models, and the top uncertainty entry was also built on LightGBM. A review of earlier Kaggle forecasting competitions by Bojer and Meldgaard found the same: gradient-boosted trees and neural networks won where external information and cross-learning were available, and every winner used global models.
- **Even there, the simple baseline is hard to beat.** In a discussion of M5, Kolassa noted that only 7.5% of the teams did better than bottom-up exponential smoothing. The winning methods were clearly better; most attempts at sophistication were not.
- **Architectural complexity has not reliably paid for itself.** Zeng, Chen, Zhang and Xu (2022) showed that a one-layer linear model outperformed the transformer forecasters of the time on nine standard long-horizon benchmarks, often by a wide margin, and argued that self-attention, being indifferent to order, is a poor fit for sequences where order is the whole point. Transformer designs have changed since then (PatchTST is one of the newer ones), but the lesson stands: always include a linear model among the baselines.
- **Zero-shot pretrained models are a real option, with claims that come mostly from their own authors.** They are attractive when there are many series, little history, or no time to build a pipeline. Benchmark them on your own data against seasonal naive and exponential smoothing like anything else.

The practical summary: deep and pretrained models earn their place with many related series, rich covariates, long histories and a need for full predictive distributions. For one series with a few hundred points, they rarely beat exponential smoothing or ARIMA, and they cost far more to run and to maintain.

## A decision guide

| Situation | Start with | Why |
|---|---|---|
| Any problem, first hour | Naive and seasonal naive, scored by rolling-origin backtest | Sets the bar and tests the evaluation pipeline |
| One series, clear trend and season, under a few hundred points | Holt-Winters (damped trend) or seasonal ARIMA | Few parameters, intervals included, hard to beat at this size |
| Series that wanders with no pattern (prices, rates) | Naive, with intervals from backtest errors | Close to a random walk; there is little to predict |
| Hundreds to millions of related series | One global gradient-boosted model on lag, rolling and calendar features | Cross-learning, handles covariates and cold start |
| Strong known drivers (price, promotions, weather) | Feature-based model, or regression with ARIMA errors | Lets the drivers explain what history alone cannot |
| Strong trend and a tree model | Difference or detrend the target first | Trees cannot output values beyond the training range |
| Several seasonal periods (hourly data) | Calendar or Fourier features in a feature-based model | SARIMA handles one period |
| Decisions depend on risk (stock levels, capacity) | Quantile forecasts scored by pinball loss | A point forecast says nothing about the tails |
| Mostly zeros | Croston-type methods or count distributions | Percentage errors and median forecasts break down |
| Many series, little history, no time to build | A pretrained forecaster, zero-shot, checked against baselines | No training needed; verify it on your data |
| Large data, rich covariates, a team to maintain it | DeepAR, N-BEATS, TFT or PatchTST alongside boosted trees | Can win at scale; needs careful backtesting to prove it |

The Fourier features in this table are explained in [Fourier analysis and the FFT](../math/fourier-analysis#seasonality-and-fourier-features-for-time-series).

## Common traps

- **Evaluating with a random split or shuffled K-fold.** The model interpolates between neighbors and the score is fiction. Split by time, always.
- **Not computing the naive and seasonal naive baselines.** Without them there is no way to tell whether a model has learned anything.
- **Regressing one trending series on another.** High $R^2$ and tiny p-values appear between unrelated series. Difference or detrend first, and check the residuals for autocorrelation.
- **Rolling features that include the current value**, and scalers or decompositions fitted on the full series. Shift before rolling, and fit everything inside the fold.
- **Using lags the model will not have at the forecast horizon.** A 7-step-ahead model cannot see lag 1.
- **Reading the ADF test backwards.** Its null hypothesis is a unit root. A small p-value supports stationarity; a large one is inconclusive.
- **Over-differencing.** Differencing a series that was already stationary adds noise and an artificial negative autocorrelation at lag 1.
- **Confusing the AR constant with the mean.** The mean is $c/(1 - \sum \phi_j)$.
- **Comparing AIC across different orders of differencing.** The models are fitted to different data.
- **Trusting MAPE** on data with zeros or small values, or using it to choose between models, since it rewards under-forecasting.
- **Giving trees a trending target.** They flatten out at the edge of the training range.
- **Forgetting that a log-scale forecast, exponentiated, is a median.** It under-forecasts the mean of skewed data, which matters when forecasts are summed.
- **Reporting one number for all horizons.** Step 1 is easy and step 30 is hard. Report error by horizon.
- **Intervals that do not widen with the horizon, or were never checked for coverage.**
- **Assuming the future resembles the training period.** A backtest cannot see a regime change. Monitor live errors and refit.

## Explain it simply

Forecasting is like predicting tomorrow's traffic on your street. You would start with what you know without thinking: tomorrow will look like today, or better, like the same weekday last week. Those are the naive and seasonal naive forecasts, and any clever method has to beat them to be worth anything. To do better you split what you have seen into parts: the general level, whether it is creeping up over the years, the weekly rhythm, and random bumps. Exponential smoothing keeps a running estimate of each part and nudges it a little after every new day, trusting recent days more than old ones. ARIMA models instead ask how much each day resembles the days just before it, after removing the slow drift by looking at day-to-day changes. Machine learning models turn the question into a table, "given the last few weeks and the calendar, what came next?", and learn from thousands of streets at once.

The one rule that cannot be broken is that you may only test yourself the way you will be used: stand at a past date, cover everything after it, make the forecast, then uncover and compare. Do that from many past dates. If any information from after the covered line sneaks in, even through an average that happens to include it, the test tells you that you are better than you are. And since no forecast is exactly right, an honest one comes with a range, and the range gets wider the further ahead you look.

## Practice questions

1. Name the three ways a time series differs from the tabular data assumed by most supervised learning, and one consequence of each.
2. A monthly series has a seasonal swing that doubles when the level doubles. What structure is that, what transformation makes it additive, and what does the back-transformed forecast estimate?
3. For history $y = [10, 12, 11, 15]$, compute the naive, drift and 2-point moving average forecasts for two steps ahead.
4. For an AR(1) with $c = 2$, $\phi = 0.5$ and $\sigma^2 = 1$: what is the long-run mean, the variance of the series, and the forecast and 95% interval for two steps ahead when $y_T = 8$?
5. Why does regressing one random walk on an independent random walk so often give a "significant" slope, and how do you avoid it?
6. A differenced series has an ACF with one clear spike at lag 1 and nothing after, and a PACF that decays slowly. What ARIMA model does that suggest for the original series, and what simpler method is equivalent to it?
7. Derive the weights that simple exponential smoothing with $\alpha = 0.5$ places on the last three observations. What forecast does it give for $y = [4, 8, 6]$ starting from $\ell_1 = 4$?
8. What is the difference between recursive and direct multi-step forecasting, and what does each risk?
9. A gradient-boosted tree model forecasts a steadily growing series well in a backtest over the middle of the data but badly on the most recent year. What is the likely cause and what are two fixes?
10. Why does random K-fold cross-validation overstate forecast accuracy? Describe the procedure that replaces it, and when you would add a gap.
11. The actual values are $[100, 200]$ and the forecasts are $[150, 150]$. Compute MAE, MAPE and sMAPE. Then explain why MASE is preferred for comparing across many series.
12. A feature called `sales_7d_mean` makes a model's backtest error drop by half, and the gain disappears in production. What probably happened, and how would you confirm and fix it?

::: details Answers
1. Order matters, so rows cannot be shuffled and splits must respect time. Observations are dependent, so nearby points carry overlapping information and standard errors that assume independence are too small. The future is unavailable when forecasting, so features and evaluation may use only what was known at the forecast time; anything else is leakage.
2. Multiplicative seasonality. Taking logs turns it into an additive structure with a constant seasonal swing. A forecast made on the log scale and exponentiated estimates the median of the original variable, which is below the mean for right-skewed data.
3. Naive: $[15, 15]$. Drift: the slope is $(15 - 10)/3 = 1.667$, so $[16.67, 18.33]$. Moving average of the last two: $(11 + 15)/2 = 13$, so $[13, 13]$.
4. Mean $\mu = 2/(1 - 0.5) = 4$. Variance $1/(1 - 0.25) = 1.333$. Forecast $\mu + \phi^2 (y_T - \mu) = 4 + 0.25 \cdot 4 = 5$. Error variance $1 + \phi^2 = 1.25$, standard deviation 1.118, so the interval is $5 \pm 1.96 \cdot 1.118$, about $[2.81, 7.19]$.
5. Each walk drifts for long stretches, so over a finite sample two independent walks are usually correlated one way or the other, and the regression residuals are themselves a wandering, strongly autocorrelated series. The standard error formula assumes independent errors and comes out far too small, so the t-statistic is inflated. Regress differences on differences (or detrend both), include lags, and check residual autocorrelation. If the series are believed to share a common trend, test for cointegration.
6. An MA(1) for the differenced series, so ARIMA(0,1,1) for the original. That is the model for which simple exponential smoothing is optimal, with $\alpha = 1 + \theta_1$.
7. Weights are $\alpha(1-\alpha)^j$: 0.5 on the latest, 0.25 on the one before, 0.125 on the one before that. $\ell_1 = 4$, $\ell_2 = 0.5 \cdot 8 + 0.5 \cdot 4 = 6$, $\ell_3 = 0.5 \cdot 6 + 0.5 \cdot 6 = 6$. The forecast for every future step is 6.
8. Recursive trains one one-step model and feeds its predictions back in as inputs to reach further horizons; errors compound, and the model sees its own predictions as inputs although it was trained only on real values. Direct trains a separate model per horizon from real inputs only; it needs $h$ models, each with fewer training rows, and the forecasts across horizons may be inconsistent with each other.
9. Trees predict averages of training targets, so they cannot output values above the training maximum; the recent year is beyond the range seen in training (in the target and in the lag features). Fixes: model differences or a ratio to a recent level instead of the raw value, remove a fitted trend and model the residuals, or use linear leaves. Scaling lag features relative to the recent level helps for the same reason.
10. Held-out points are surrounded by training points in time, so the model can interpolate between correlated neighbors, and it is trained on data from after the points it is tested on. Replace it with rolling-origin backtesting: for a sequence of origins, train only on data before the origin (expanding or sliding window), forecast the next $h$ steps, and average errors per horizon. Add a gap when production forecasts are made with a data delay, or when labels or window features span several steps so that training rows near the boundary overlap the test period.
11. Errors are $-50$ and $50$. MAE $= 50$. MAPE $= 100 \cdot (50/100 + 50/200)/2 = 37.5\%$. sMAPE $= 200 \cdot (50/250 + 50/350)/2 = 34.3\%$. MASE divides by the in-sample error of a naive forecast for the same series, so it is unit-free, defined when actual values are zero, treats over- and under-forecasts alike, and has a direct reading relative to a baseline.
12. The rolling mean almost certainly includes the current day's sales (the window ends at the row being predicted), or it was computed with values that arrive late in production. Confirm by checking the window boundaries on a few rows by hand and by recomputing the feature from data strictly before the forecast time, as of when it was actually available. Fix by shifting before rolling so the window ends at $t - h$ for an $h$-step forecast, and rerun the backtest; expect the gain to shrink to what production showed.
:::

## Further reading

- Rob J Hyndman and George Athanasopoulos, [Forecasting: Principles and Practice, 3rd edition](https://otexts.com/fpp3/), OTexts. The standard free textbook: decomposition (including STL), exponential smoothing, ARIMA, hierarchical forecasting, with chapters on [accuracy measures](https://otexts.com/fpp3/accuracy.html) and [time series cross-validation](https://otexts.com/fpp3/tscv.html).
- Spyros Makridakis, Evangelos Spiliotis and Vassilios Assimakopoulos, [Statistical and Machine Learning forecasting methods: Concerns and ways forward](https://pmc.ncbi.nlm.nih.gov/articles/PMC5870978), PLoS ONE, 2018. The comparison on 1,045 monthly series.
- Spyros Makridakis, Fotios Petropoulos and Evangelos Spiliotis, [Introduction to the M5 forecasting competition Special Issue](https://pmc.ncbi.nlm.nih.gov/articles/PMC9232271), International Journal of Forecasting, 2022. Summary of the competition, its winners and the discussion papers.
- Casper Solheim Bojer and Jens Peder Meldgaard, [Learnings from Kaggle's Forecasting Competitions](https://arxiv.org/pdf/2009.07701.pdf), 2020. What won six business forecasting competitions and why.
- David Salinas, Valentin Flunkert and Jan Gasthaus, [DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks](https://arxiv.org/abs/1704.04110), 2017.
- Boris Oreshkin, Dmitri Carpov, Nicolas Chapados and Yoshua Bengio, [N-BEATS: Neural basis expansion analysis for interpretable time series forecasting](https://arxiv.org/abs/1905.10437), 2019.
- Bryan Lim, Sercan Arik, Nicolas Loeff and Tomas Pfister, [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363), 2019.
- Ailing Zeng, Muxi Chen, Lei Zhang and Qiang Xu, [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504v3), 2022. The linear baseline that beat the transformer forecasters of its day.
- Yuqi Nie, Nam Nguyen, Phanwadee Sinthong and Jayant Kalagnanam, [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730v2), 2022. PatchTST.
- Abdul Fatir Ansari and colleagues, [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815v2), 2024.
- Abhimanyu Das, Weihao Kong, Rajat Sen and Yichen Zhou, [A decoder-only foundation model for time-series forecasting](https://arxiv.org/abs/2310.10688v1), 2023. TimesFM.
