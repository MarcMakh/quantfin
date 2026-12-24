import pandas as pd
import numpy as np
from pathlib import Path

# ==========================
# Paths
# ==========================
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "SP500.csv"

# ==========================
# Load Data
# ==========================
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data.sort_values("Date", inplace=True)
data.set_index("Date", inplace=True)

data["Return"] = data["Close"].pct_change()

# ==========================
# Trend Signal
# ==========================
data["SMA_200"] = data["Close"].rolling(200).mean()
data["Trend"] = np.where(data["Close"] > data["SMA_200"], 1, 0)

# ==========================
# Volatility Regime
# ==========================
data["Vol_30"] = data["Return"].rolling(30).std()
data["Vol_252"] = data["Return"].rolling(252).std()
data["Vol_Ratio"] = data["Vol_30"] / data["Vol_252"]

def vol_regime(x):
    if x < 0.75:
        return "Calm"
    elif x < 1.25:
        return "Normal"
    else:
        return "Stressed"

data["Vol_Regime"] = data["Vol_Ratio"].apply(vol_regime)

# ==========================
# Tail Risk
# ==========================
returns = data["Return"].dropna()
var_95 = np.percentile(returns, 5)
es_95 = returns[returns <= var_95].mean()
tail_ratio = abs(es_95 / var_95)

if tail_ratio < 1.3:
    tail_state = "Stable"
elif tail_ratio < 1.5:
    tail_state = "Fragile"
else:
    tail_state = "Crisis"

# ==========================
# Current State
# ==========================
latest = data.iloc[-1]

trend_state = "Uptrend" if latest["Trend"] == 1 else "Downtrend"

print("\n===== CURRENT MARKET REGIME =====")
print(f"Trend:          {trend_state}")
print(f"Volatility:     {latest['Vol_Regime']}")
print(f"Tail Risk:      {tail_state}")
print(f"Vol Ratio:      {latest['Vol_Ratio']:.2f}")
print(f"Tail Ratio:     {tail_ratio:.2f}")
