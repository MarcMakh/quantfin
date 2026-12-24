import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import OLS

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/"
TICKER = "SP500"
MA_WINDOW = 50
VOL_WINDOW = 50
ROLLING_WINDOW = 252  # 1-year rolling estimation

# ============================================================
# FUNCTION: Robust Price Loader
# ============================================================

def load_price_series(file_path, ticker):

    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    if "Date" not in df.columns:
        raise ValueError(f"'Date' column missing in {ticker}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.set_index("Date")

    if "Close" in df.columns:
        price = df["Close"]
    elif "Close/Last" in df.columns:
        price = df["Close/Last"]
    elif "Adj Close" in df.columns:
        price = df["Adj Close"]
    else:
        raise ValueError(f"No recognized close column found in {ticker}")

    price = pd.to_numeric(price, errors="coerce")

    return price.dropna().sort_index()

# ============================================================
# FUNCTION: Rolling OU Half-Life Time Series
# ============================================================

def rolling_ou_time_series(series):

    dates = []
    half_lives = []

    for i in range(ROLLING_WINDOW, len(series)):

        window = series.iloc[i-ROLLING_WINDOW:i].values
        X_t = window[:-1]
        X_tp1 = window[1:]

        X_reg = np.column_stack([np.ones(len(X_t)), X_t])
        model = OLS(X_tp1, X_reg).fit()

        phi = model.params[1]

        if phi <= 0 or phi >= 1:
            continue

        theta = -np.log(phi)
        if theta <= 0:
            continue

        half_life = np.log(2) / theta

        dates.append(series.index[i])
        half_lives.append(half_life)

    return pd.Series(half_lives, index=dates)

# ============================================================
# MAIN
# ============================================================

file_path = os.path.join(DATA_PATH, f"{TICKER}.csv")

price = load_price_series(file_path, TICKER)

# Z-score normalization
ma = price.rolling(MA_WINDOW).mean()
vol = price.rolling(VOL_WINDOW).std()
z = (price - ma) / vol
z = z.dropna()

hl_series = rolling_ou_time_series(z)

print("\n========== HALF-LIFE SUMMARY ==========")
print(hl_series.describe())

# ============================================================
# PLOT
# ============================================================

plt.figure(figsize=(12,6))
plt.plot(hl_series.index, hl_series.values)
plt.axhline(hl_series.median(), linestyle="--")
plt.title(f"Rolling OU Half-Life — {TICKER}")
plt.ylabel("Half-Life (Days)")
plt.xlabel("Date")
plt.show()
