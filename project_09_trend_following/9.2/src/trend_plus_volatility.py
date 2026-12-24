import pandas as pd
import numpy as np

# --------------------------------------------------
# Load data
# --------------------------------------------------

DATA_PATH = r"9.1\data\raw\SP500.csv"

data = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

data = data.sort_values("Date").reset_index(drop=True)

# --------------------------------------------------
# Returns
# --------------------------------------------------

data["Daily_Return"] = data["Close"].pct_change()

# --------------------------------------------------
# Trend signal (200-day SMA)
# --------------------------------------------------

data["SMA_200"] = data["Close"].rolling(200).mean()

data["Trend_Signal"] = np.where(
    data["Close"] > data["SMA_200"], 1, 0
)

# --------------------------------------------------
# Volatility regime
# --------------------------------------------------

long_term_vol = data["Daily_Return"].std()

data["Rolling_Vol_30"] = data["Daily_Return"].rolling(30).std()
data["Vol_Ratio"] = data["Rolling_Vol_30"] / long_term_vol

data["Vol_Signal"] = np.where(
    data["Vol_Ratio"] <= 1.0, 1, 0
)

# --------------------------------------------------
# Combined strategy signal
# --------------------------------------------------

data["Strategy_Signal"] = data["Trend_Signal"] * data["Vol_Signal"]

# --------------------------------------------------
# Strategy returns
# --------------------------------------------------

data["Strategy_Return"] = (
    data["Strategy_Signal"].shift(1) * data["Daily_Return"]
)

# --------------------------------------------------
# Performance statistics
# --------------------------------------------------

def performance_stats(returns):
    returns = returns.dropna()
    mean = returns.mean() * 252
    vol = returns.std() * np.sqrt(252)
    total = (1 + returns).prod() - 1
    return mean, vol, total

bh_mean, bh_vol, bh_total = performance_stats(data["Daily_Return"])
tf_mean, tf_vol, tf_total = performance_stats(data["Strategy_Return"])

# --------------------------------------------------
# Output
# --------------------------------------------------

print("\n===== PERFORMANCE COMPARISON =====\n")

print("Buy & Hold:")
print(f" Annual Return: {bh_mean:.2%}")
print(f" Annual Vol:    {bh_vol:.2%}")
print(f" Total Return:  {bh_total:.2%}\n")

print("Trend + Volatility Filter:")
print(f" Annual Return: {tf_mean:.2%}")
print(f" Annual Vol:    {tf_vol:.2%}")
print(f" Total Return:  {tf_total:.2%}")

print("\nCurrent State")
print("--------------------------------")
print(f" Trend Signal: {data['Trend_Signal'].iloc[-1]}")
print(f" Vol Regime:   {data['Vol_Signal'].iloc[-1]}")
print(f" Exposure:     {data['Strategy_Signal'].iloc[-1]}")
