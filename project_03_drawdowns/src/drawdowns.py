from pathlib import Path
import pandas as pd
import numpy as np

# -----------------------------
# Load data
# -----------------------------
data = pd.read_csv(
    Path(__file__).resolve().parents[1] / "data" / "raw" / "SP500.csv",
    parse_dates=["Date"]
)

data = data.sort_values("Date").reset_index(drop=True)

# -----------------------------
# Compute returns
# -----------------------------
data["Daily Return"] = data["Close"].pct_change()

# -----------------------------
# Build equity curve
# -----------------------------
data["Equity Curve"] = (1 + data["Daily Return"]).cumprod()

# -----------------------------
# Rolling peak
# -----------------------------
data["Rolling Peak"] = data["Equity Curve"].cummax()

# -----------------------------
# Drawdown calculation
# -----------------------------
data["Drawdown"] = data["Equity Curve"] / data["Rolling Peak"] - 1

# -----------------------------
# Maximum drawdown
# -----------------------------
max_drawdown = data["Drawdown"].min()

# -----------------------------
# Correct drawdown duration logic
# -----------------------------
drawdown_durations = []
in_drawdown = False
current_duration = 0

for i in range(len(data)):
    if data.loc[i, "Equity Curve"] < data.loc[i, "Rolling Peak"]:
        in_drawdown = True
        current_duration += 1
    else:
        if in_drawdown:
            drawdown_durations.append(current_duration)
            current_duration = 0
            in_drawdown = False

# Catch drawdown still active at end of data
if in_drawdown:
    drawdown_durations.append(current_duration)

max_duration = max(drawdown_durations)

# -----------------------------
# Output results
# -----------------------------
print("\nDrawdown Analysis")
print("----------------------------------------")
print(f"Maximum drawdown: {max_drawdown:.2%}")
print(f"Longest drawdown duration: {max_duration} trading days")

print("\nWorst drawdown point:")
print(
    data.loc[data["Drawdown"].idxmin(),
    ["Date", "Drawdown"]]
)
