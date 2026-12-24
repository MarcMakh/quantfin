from pathlib import Path
import pandas as pd

# --------------------------------------------------
# Load historical S&P 500 data from CSV
# --------------------------------------------------
data = pd.read_csv(
    Path(__file__).resolve().parents[1] / "data" / "raw" / "SP500.csv",
    parse_dates=["Date"]
)

# Keep only needed columns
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
# Basic return statistics
# --------------------------------------------------
mean_return = returns.mean()
median_return = returns.median()
volatility = returns.std()
worst_day = returns.min()
best_day = returns.max()

print("\nS&P 500 Daily Return Statistics")
print("----------------------------------------")
print(f"Mean daily return:    {mean_return:.6f}")
print(f"Median daily return:  {median_return:.6f}")
print(f"Daily volatility:     {volatility:.6f}")
print(f"Worst day:            {worst_day:.6f}")
print(f"Best day:             {best_day:.6f}")

# --------------------------------------------------
# Up / Down / Flat day analysis
# --------------------------------------------------
up_days = (returns > 0).sum()
down_days = (returns < 0).sum()
flat_days = (returns == 0).sum()
total_days = len(returns)

print("\nMarket Direction Breakdown")
print("----------------------------------------")
print(f"Up days:   {up_days} ({up_days / total_days:.2%})")
print(f"Down days: {down_days} ({down_days / total_days:.2%})")
print(f"Flat days: {flat_days} ({flat_days / total_days:.2%})")

# --------------------------------------------------
# NEW: Drawdown analysis (core concept)
# --------------------------------------------------
# Growth of $1 invested
data["Cumulative Return"] = (1 + data["Daily Return"]).cumprod()

# Running peak of cumulative returns
data["Running Peak"] = data["Cumulative Return"].cummax()

# Drawdown from peak
data["Drawdown"] = (data["Cumulative Return"] - data["Running Peak"]) / data["Running Peak"]

max_drawdown = data["Drawdown"].min()

print("\nDrawdown Analysis")
print("----------------------------------------")
print(f"Maximum drawdown: {max_drawdown:.2%}")
