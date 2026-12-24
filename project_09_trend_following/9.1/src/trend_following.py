import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# Paths (robust, independent of where script is run)
# --------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "../data/raw/SP500.csv"

# --------------------------------------------------
# Load data
# --------------------------------------------------
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data = data.sort_values("Date").reset_index(drop=True)

# --------------------------------------------------
# Returns
# --------------------------------------------------
data["Daily_Return"] = data["Close"].pct_change()

# --------------------------------------------------
# Trend-following signal (200-day SMA)
# --------------------------------------------------
WINDOW = 200
data["SMA"] = data["Close"].rolling(WINDOW).mean()

data["Signal"] = np.where(
    data["Close"] > data["SMA"], 1, 0
)

# Shift signal to avoid look-ahead bias
data["Strategy_Return"] = data["Signal"].shift(1) * data["Daily_Return"]

data = data.dropna()

# --------------------------------------------------
# Performance statistics
# --------------------------------------------------
def performance_stats(returns):
    mean_daily = returns.mean()
    vol_daily = returns.std()
    total_return = (1 + returns).prod() - 1

    mean_annual = mean_daily * 252
    vol_annual = vol_daily * np.sqrt(252)

    return mean_annual, vol_annual, total_return

# Buy & Hold
bh_mean, bh_vol, bh_total = performance_stats(data["Daily_Return"])

# Strategy
tf_mean, tf_vol, tf_total = performance_stats(data["Strategy_Return"])

# --------------------------------------------------
# Results
# --------------------------------------------------
print("\n===== PERFORMANCE COMPARISON =====\n")

print("Buy & Hold:")
print(f" Annual Return: {bh_mean:.2%}")
print(f" Annual Vol:    {bh_vol:.2%}")
print(f" Total Return:  {bh_total:.2%}\n")

print("Trend Following (200-day SMA):")
print(f" Annual Return: {tf_mean:.2%}")
print(f" Annual Vol:    {tf_vol:.2%}")
print(f" Total Return:  {tf_total:.2%}")
