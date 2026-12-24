import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# Robust data discovery (NO hard-coded paths)
# =====================================================
def find_data_file(filename="SP500.csv"):
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "data" / "raw" / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename} in any parent directory")

DATA_PATH = find_data_file()

# =====================================================
# Load data
# =====================================================
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data = data.sort_values("Date").reset_index(drop=True)

# =====================================================
# Returns
# =====================================================
data["Return"] = data["Close"].pct_change()

# =====================================================
# Trend regime (200-day SMA)
# =====================================================
data["SMA_200"] = data["Close"].rolling(200).mean()
data["Trend"] = (data["Close"] > data["SMA_200"]).astype(int)

# =====================================================
# Volatility (30-day realized)
# =====================================================
data["Vol_30"] = data["Return"].rolling(30).std() * np.sqrt(252)

vol_mean = data["Vol_30"].mean()
vol_std = data["Vol_30"].std()

data["Vol_Z"] = (data["Vol_30"] - vol_mean) / vol_std

def classify_vol(z):
    if z >= 2:
        return "Crisis"
    elif z >= 1:
        return "Stress"
    elif z >= 0:
        return "Normal"
    else:
        return "Calm"

data["Vol_Regime"] = data["Vol_Z"].apply(classify_vol)

# =====================================================
# Volatility scaling
# =====================================================
TARGET_VOL = 0.10

data["Vol_Scale"] = np.clip(
    TARGET_VOL / data["Vol_30"],
    0,
    1.5
)

# =====================================================
# Tail risk proxy (drawdown-based)
# =====================================================
rolling_max = data["Close"].cummax()
drawdown = data["Close"] / rolling_max - 1

data["Tail_Penalty"] = np.where(drawdown < -0.15, 0.7, 1.0)

# =====================================================
# Unified exposure
# =====================================================
data["Exposure"] = (
    data["Trend"]
    * data["Vol_Scale"]
    * data["Tail_Penalty"]
)

# =====================================================
# Latest state
# =====================================================
latest = data.iloc[-1]

print("\n===== REGIME DECISION ENGINE =====\n")
print(f"Trend:           {'Uptrend' if latest['Trend'] else 'Downtrend'}")
print(f"Volatility:      {latest['Vol_Regime']}")
print(f"Vol Scale:       {latest['Vol_Scale']:.2f}")
print(f"Tail Penalty:    {latest['Tail_Penalty']}")
print(f"\nFinal Exposure:  {latest['Exposure']:.2f}")
