import pandas as pd

df = pd.read_csv(
    "data/raw/train_FD001.txt",
    sep=r"\s+",
    header=None
)
# Create column names
columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Assign column names
df.columns = columns

# Find final cycle of each engine
df["max_cycle"] = df.groupby("engine_id")["cycle"].transform("max")

# Calculate Remaining Useful Life
df["RUL"] = df["max_cycle"] - df["cycle"]

df.drop(columns=["max_cycle"], inplace=True)
