import pandas as pd
import matplotlib.pyplot as plt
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

# Remove temporary max_cycle column
df.drop(columns=["max_cycle"], inplace=True)

# Find columns containing only one unique value
constant_cols = df.columns[df.nunique() == 1]

# Create cleaned DataFrame
model_df = df.drop(columns=constant_cols)

# from here use of matplotlib is started

engine = model_df[model_df["engine_id"] == 1]
# plt.figure(figsize=(10, 5))

# plt.plot(
#     engine["cycle"],
#     engine["sensor_2"],
#     alpha=0.4,
#     label="Original readings"
# )

# plt.plot(
#     engine["cycle"],
#     engine["sensor_2"].rolling(window=10).mean(),
#     linewidth=2,
#     label="10-cycle rolling average"
# )

# plt.xlabel("Cycle")
# plt.ylabel("Sensor 2 reading")
# plt.title("Engine 1 - Sensor 2 trend")
# plt.legend()
# plt.show()
sensor_cols = [
    col for col in model_df.columns
    if col.startswith("sensor_")
]

print(sensor_cols)
print("Total sensors:", len(sensor_cols))
fig, axes = plt.subplots(
    5, 3,
    figsize=(16, 22),
    constrained_layout=True
)
for i, sensor in enumerate(sensor_cols):
    ax = axes[i // 3, i % 3]

    ax.plot(
        engine["cycle"],
        engine[sensor],
        alpha=0.3
    )

    ax.plot(
        engine["cycle"],
        engine[sensor].rolling(window=10).mean()
    )

    ax.set_title(sensor)
    ax.set_xlabel("Cycle")

plt.show()
