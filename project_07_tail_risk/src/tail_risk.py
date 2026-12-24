import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis, norm
from pathlib import Path

# -----------------------------
# Resolve project root safely
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "SP500.csv"

# -----------------------------
# Load data
# -----------------------------
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])

data = data.sort_values("Date")
data["Return"] = data["Close"].pct_change()
returns = data["Return"].dropna()

# -----------------------------
# Distribution statistics
# -----------------------------
mean_return = returns.mean()
volatility = returns.std()

skewness = skew(returns)
kurt = kurtosis(returns, fisher=False)

# -----------------------------
# Value at Risk (95%)
# -----------------------------
confidence = 0.95

var_empirical = np.percentile(returns, (1 - confidence) * 100)
var_normal = norm.ppf(1 - confidence, mean_return, volatility)

# -----------------------------
# Expected Shortfall
# -----------------------------
es_empirical = returns[returns <= var_empirical].mean()

# -----------------------------
# Output
# -----------------------------
print("\nTail Risk Analysis")
print("----------------------------------------")

print(f"Mean daily return:      {mean_return:.6f}")
print(f"Daily volatility:       {volatility:.6f}")

print("\nDistribution Shape")
print("----------------------------------------")
print(f"Skewness:               {skewness:.2f}")
print(f"Kurtosis:               {kurt:.2f}")

print("\nValue at Risk (95%)")
print("----------------------------------------")
print(f"Empirical VaR:           {var_empirical:.2%}")
print(f"Normal VaR:              {var_normal:.2%}")

print("\nExpected Shortfall (95%)")
print("----------------------------------------")
print(f"Empirical ES:            {es_empirical:.2%}")
