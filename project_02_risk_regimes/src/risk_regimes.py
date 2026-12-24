from pathlib import Path
import pandas as pd

# --------------------------------------------------
# Load historical S&P 500 data
# --------------------------------------------------
data = pd.read_csv(
    Path(__file__).resolve().parents[1] / "data" / "raw" / "SP500.csv",
    parse_dates=["Date"]
)

# Keep relevant columns
data = data[["Date", "Close"]]

# Sort chronologically
data = data.sort_values("Date").reset_index(drop=True)

# --------------------------------------------------
# Compute daily returns
# --------------------------------------------------
data["Daily Return"] = data["Close"].pct_change()

# Drop first NaN
returns = data["Daily Return"].dropna()

# --------------------------------------------------
# Long-term (historical) volatility
# --------------------------------------------------
long_term_vol = returns.std()

print("\nLong-Term Volatility")
print("----------------------------------------")
print(f"Historical daily volatility: {long_term_vol:.6f}")

# --------------------------------------------------
# NEW: Rolling volatility (risk over time)
# --------------------------------------------------
rolling_window = 30  # 30 trading days ≈ 1 month

data["Rolling Volatility"] = (
    data["Daily Return"]
    .rolling(window=rolling_window)
    .std()
)

# Get most recent rolling volatility
latest_rolling_vol = data["Rolling Volatility"].iloc[-1]

print("\nRolling Volatility (Last 30 Trading Days)")
print("----------------------------------------")
print(f"Recent daily volatility: {latest_rolling_vol:.6f}")

# --------------------------------------------------
# Compare recent risk to history
# --------------------------------------------------
vol_ratio = latest_rolling_vol / long_term_vol

print("\nRisk Regime Comparison")
print("----------------------------------------")
print(f"Volatility ratio (recent / historical): {vol_ratio:.2f}x")
