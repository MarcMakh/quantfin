from pathlib import Path
import pandas as pd
import numpy as np

# -----------------------------
# Load Data
# -----------------------------
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "SP500.csv"

data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data.set_index("Date", inplace=True)

# -----------------------------
# Returns
# -----------------------------
data["Daily_Return"] = data["Close"].pct_change()

# -----------------------------
# Volatility Measures
# -----------------------------
SHORT_WINDOW = 30     # recent behavior
LONG_WINDOW = 252     # long-term baseline

data["Vol_Short"] = (
    data["Daily_Return"]
    .rolling(SHORT_WINDOW)
    .std()
)

data["Vol_Long"] = (
    data["Daily_Return"]
    .rolling(LONG_WINDOW)
    .std()
)

# -----------------------------
# Volatility Ratio
# -----------------------------
data["Vol_Ratio"] = data["Vol_Short"] / data["Vol_Long"]

# -----------------------------
# Volatility Regime
# -----------------------------
data["High_Vol_Regime"] = (data["Vol_Ratio"] > 1.0).astype(int)

# -----------------------------
# Summary Output
# -----------------------------
latest = data.dropna().iloc[-1]

print("\n===== VOLATILITY REGIME ANALYSIS =====\n")
print(f"Recent Volatility (30d):   {latest['Vol_Short']:.4f}")
print(f"Long-Term Volatility:      {latest['Vol_Long']:.4f}")
print(f"Volatility Ratio:          {latest['Vol_Ratio']:.2f}x")
print(f"High Volatility Regime:    {latest['High_Vol_Regime']}")
