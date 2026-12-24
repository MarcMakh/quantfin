import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# Resolve paths robustly
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "SP500.csv"

# --------------------------------------------------
# Load data
# --------------------------------------------------
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data = data.sort_values("Date").reset_index(drop=True)

# --------------------------------------------------
# Compute returns
# --------------------------------------------------
data["Return"] = data["Close"].pct_change()

# --------------------------------------------------
# Moving averages
# --------------------------------------------------
SHORT_WINDOW = 50
LONG_WINDOW = 200

data["MA_Short"] = data["Close"].rolling(SHORT_WINDOW).mean()
data["MA_Long"] = data["Close"].rolling(LONG_WINDOW).mean()

# --------------------------------------------------
# Regime labeling
# --------------------------------------------------
def label_regime(row):
    if row["MA_Short"] > row["MA_Long"]:
        return "Uptrend"
    elif row["MA_Short"] < row["MA_Long"]:
        return "Downtrend"
    else:
        return "Sideways"

data["Regime"] = data.apply(label_regime, axis=1)

# Remove early NaNs
data = data.dropna().reset_index(drop=True)

# --------------------------------------------------
# Regime statistics (NO CHAINING)
# --------------------------------------------------
grouped = data.groupby("Regime")

summary = grouped.agg({
    "Return": ["count", "mean", "std"]
})

summary.columns = ["Days", "Avg_Daily_Return", "Volatility"]

summary["Total_Return"] = grouped["Return"].apply(
    lambda x: (1 + x).prod() - 1
)

print("\nMarket Regime Summary")
print("----------------------------------------")
print(summary)

# --------------------------------------------------
# Total market return
# --------------------------------------------------
total_return = (1 + data["Return"]).prod() - 1

print("\nTotal Market Return (entire sample)")
print("----------------------------------------")
print(f"{total_return:.2%}")
