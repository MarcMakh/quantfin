import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# Robust path handling (NEVER breaks)
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "data" / "raw" / "SP500.csv"

# --------------------------------------------------
# Load data
# --------------------------------------------------
data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
data = data.sort_values("Date").set_index("Date")

# --------------------------------------------------
# Returns
# --------------------------------------------------
data["Return"] = data["Close"].pct_change()

# --------------------------------------------------
# Rolling volatility
# --------------------------------------------------
WINDOW = 30
data["Rolling_Vol"] = data["Return"].rolling(WINDOW).std()

# --------------------------------------------------
# Plot returns
# --------------------------------------------------
plt.figure()
plt.plot(data.index, data["Return"])
plt.title("Daily Returns (Look Random)")
plt.show()

# --------------------------------------------------
# Plot volatility
# --------------------------------------------------
plt.figure()
plt.plot(data.index, data["Rolling_Vol"])
plt.title("Rolling Volatility (Clusters)")
plt.show()

# --------------------------------------------------
# Volatility clustering test
# --------------------------------------------------
data["Abs_Return"] = data["Return"].abs()

print("===== VOLATILITY CLUSTERING =====")
print(f"Abs Return Autocorr (1 day):  {data['Abs_Return'].autocorr(1):.3f}")
print(f"Abs Return Autocorr (5 days): {data['Abs_Return'].autocorr(5):.3f}")
print(f"Abs Return Autocorr (10 days):{data['Abs_Return'].autocorr(10):.3f}")
