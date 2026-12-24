import pandas as pd
import numpy as np
from pathlib import Path

# =========================
# PATH HANDLING (ROBUST)
# =========================
BASE_DIR = Path(__file__).resolve().parents[1]   # points to 9.5/
DATA_PATH = BASE_DIR / "data" / "raw" / "SP500.csv"

# =========================
# LOAD DATA
# =========================
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data = data.sort_values("Date").reset_index(drop=True)

# =========================
# RETURNS
# =========================
data["Daily_Return"] = data["Close"].pct_change()

# =========================
# TREND FILTER (200D SMA)
# =========================
data["SMA_200"] = data["Close"].rolling(200).mean()
data["Trend"] = (data["Close"] > data["SMA_200"]).astype(int)

# =========================
# VOLATILITY ESTIMATION
# =========================
data["Vol_30"] = data["Daily_Return"].rolling(30).std()
data["Vol_252"] = data["Daily_Return"].rolling(252).std()
data["Vol_Ratio"] = data["Vol_30"] / data["Vol_252"]

# =========================
# VOLATILITY SCALING
# =========================
TARGET_VOL = 0.10 / np.sqrt(252)

def clamp(x, lo, hi):
    return max(lo, min(x, hi))

data["Vol_Scale"] = data["Vol_30"].apply(
    lambda v: clamp(TARGET_VOL / v if v > 0 else 0, 0.0, 1.5)
)

# =========================
# TAIL RISK (VaR / ES)
# =========================
WINDOW = 252
ALPHA = 0.05

def var_es(returns):
    r = returns.dropna()
    if len(r) < WINDOW:
        return np.nan, np.nan
    var = np.percentile(r, 100 * ALPHA)
    es = r[r <= var].mean()
    return var, es

vars_, ess_ = [], []
for i in range(len(data)):
    v, e = var_es(data["Daily_Return"].iloc[i-WINDOW:i])
    vars_.append(v)
    ess_.append(e)

data["VaR"] = vars_
data["ES"] = ess_
data["Tail_Ratio"] = abs(data["ES"] / data["VaR"])

# =========================
# TAIL PENALTY
# =========================
data["Tail_Penalty"] = np.where(data["Tail_Ratio"] > 1.5, 0.7, 1.0)

# =========================
# STABILITY PENALTY
# =========================
data["Vol_Trend"] = data["Vol_30"].diff()
data["Stability_Penalty"] = np.where(data["Vol_Trend"] > 0, 0.8, 1.0)

# =========================
# FINAL EXPOSURE
# =========================
data["Exposure"] = (
    data["Trend"]
    * data["Vol_Scale"]
    * data["Tail_Penalty"]
    * data["Stability_Penalty"]
)

data["Exposure"] = data["Exposure"].clip(0, 1)

# =========================
# STRATEGY RETURNS
# =========================
data["Strategy_Return"] = data["Exposure"].shift(1) * data["Daily_Return"]
data["Strategy_Equity"] = (1 + data["Strategy_Return"]).cumprod()
data["BuyHold_Equity"] = (1 + data["Daily_Return"]).cumprod()

# =========================
# OUTPUT SUMMARY
# =========================
latest = data.iloc[-1]

print("\n===== UNIFIED EXPOSURE ENGINE =====\n")
print(f"Trend Signal:        {latest['Trend']}")
print(f"Vol Ratio:           {latest['Vol_Ratio']:.2f}")
print(f"Vol Scale:           {latest['Vol_Scale']:.2f}")
print(f"Tail Ratio (ES/VaR): {latest['Tail_Ratio']:.2f}")
print(f"Final Exposure:      {latest['Exposure']:.2f}")

print("\nFinal Equity Levels")
print("-------------------")
print(f"Strategy:  {data['Strategy_Equity'].iloc[-1]:.2f}")
print(f"Buy & Hold:{data['BuyHold_Equity'].iloc[-1]:.2f}")
