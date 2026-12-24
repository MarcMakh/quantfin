import pandas as pd
import numpy as np
from pathlib import Path

# -------------------------------------------------
# 🔍 Robust data discovery (NEVER breaks again)
# -------------------------------------------------
def find_data_file(filename="SP500.csv"):
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "data" / "raw" / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find data/raw/SP500.csv")

DATA_PATH = find_data_file()

# -------------------------------------------------
# Load data
# -------------------------------------------------
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data.set_index("Date", inplace=True)

price_col = "Adj Close" if "Adj Close" in data.columns else "Close"

# -------------------------------------------------
# Returns & volatility
# -------------------------------------------------
data["Return"] = data[price_col].pct_change()

data["Vol_30"] = data["Return"].rolling(30).std() * np.sqrt(252)
data["Vol_LT"] = data["Return"].rolling(252).std() * np.sqrt(252)

# -------------------------------------------------
# Regime classification
# -------------------------------------------------
data["Vol_Ratio"] = data["Vol_30"] / data["Vol_LT"]
data["Vol_Regime"] = (data["Vol_Ratio"] > 1.2).astype(int)  # 1 = crisis

# -------------------------------------------------
# Trend signal
# -------------------------------------------------
data["SMA_200"] = data[price_col].rolling(200).mean()
data["Trend"] = (data[price_col] > data["SMA_200"]).astype(int)

# -------------------------------------------------
# Exposure logic (stress-test version)
# -------------------------------------------------
TARGET_VOL = 0.10

data["Vol_Scale"] = np.clip(TARGET_VOL / data["Vol_30"], 0, 1.5)
data["Exposure"] = data["Trend"] * data["Vol_Scale"]
data.loc[data["Vol_Regime"] == 1, "Exposure"] *= 0.5

# -------------------------------------------------
# Drop warmup
# -------------------------------------------------
data = data.dropna()

# -------------------------------------------------
# Stress-test summaries
# -------------------------------------------------
crisis_exposure = data.loc[data["Vol_Regime"] == 1, "Exposure"].mean()
calm_exposure = data.loc[data["Vol_Regime"] == 0, "Exposure"].mean()

print("\n===== HISTORICAL STRESS TEST =====\n")
print(f"Average Exposure during CRISIS regimes: {crisis_exposure:.2f}")
print(f"Average Exposure during CALM regimes:   {calm_exposure:.2f}")

# -------------------------------------------------
# Known crisis windows
# -------------------------------------------------
windows = {
    "Dot-com Bust": ("2000-03-01", "2002-10-01"),
    "GFC": ("2008-09-01", "2009-06-01"),
    "COVID Crash": ("2020-02-15", "2020-04-30"),
}

print("\nExposure During Known Crises")
print("--------------------------------")
for name, (start, end) in windows.items():
    avg_exp = data.loc[start:end, "Exposure"].mean()
    print(f"{name:<15}: Avg Exposure = {avg_exp:.2f}")
