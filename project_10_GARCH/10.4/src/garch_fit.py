import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from arch import arch_model
from pathlib import Path

# ======================================
# Robust data path discovery
# ======================================
CURRENT_FILE = Path(__file__).resolve()

DATA_PATH = None
for parent in CURRENT_FILE.parents:
    candidate = parent / "data" / "raw" / "SP500.csv"
    if candidate.exists():
        DATA_PATH = candidate
        break

if DATA_PATH is None:
    raise FileNotFoundError(
        "Could not find SP500.csv in any parent/data/raw directory"
    )

print(f"Using data file at: {DATA_PATH}")

# ======================================
# Load data
# ======================================
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data = data.sort_values("Date")

# ======================================
# Auto-detect price column
# ======================================
possible_price_cols = [
    "Adj Close",
    "Adj_Close",
    "Close",
    "Price",
    "SP500"
]

price_col = next((c for c in possible_price_cols if c in data.columns), None)

if price_col is None:
    raise ValueError(f"No price column found. Columns: {list(data.columns)}")

print(f"Using price column: {price_col}")

# ======================================
# Returns
# ======================================
data["Return"] = data[price_col].pct_change()
data = data.dropna()

returns = data["Return"] * 100  # percent returns (GARCH standard)

# ======================================
# GARCH(1,1) Fit
# ======================================
model = arch_model(
    returns,
    mean="Zero",
    vol="GARCH",
    p=1,
    q=1,
    dist="normal"
)

res = model.fit(disp="off")

# ======================================
# Results
# ======================================
print("\n===== GARCH PARAMETERS =====")
print(res.params)

data["GARCH_Vol"] = res.conditional_volatility / 100

# ======================================
# Visualization
# ======================================
plt.figure(figsize=(12, 6))
plt.plot(data["Date"], np.abs(data["Return"]), alpha=0.4, label="Absolute Returns")
plt.plot(data["Date"], data["GARCH_Vol"], linewidth=2, label="GARCH Volatility")
plt.title("Volatility Clustering & GARCH Fit")
plt.legend()
plt.tight_layout()
plt.show()
