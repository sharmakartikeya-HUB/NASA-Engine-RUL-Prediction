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
# `fig, axes = plt.subplots(
#     5, 3,
#     figsize=(16, 22),
#     constrained_layout=True
# )
# for i, sensor in enumerate(sensor_cols):
#     ax = axes[i // 3, i % 3]

#     ax.plot(
#         engine["cycle"],
#         engine[sensor],
#         alpha=0.3
#     )

#     ax.plot(
#         engine["cycle"],
#         engine[sensor].rolling(window=10).mean()
#     )

#     ax.set_title(sensor)
#     ax.set_xlabel("Cycle")

# plt.show()



# Investigate sensor 6

# print("\nUnique values of sensor 6:")
# print(model_df["sensor_6"].value_counts())

# Check variation across engines
sensor6_variation = model_df.groupby("engine_id")["sensor_6"].nunique()

# print("\nVariation across engines:")
# print(sensor6_variation.value_counts())

# Find engines where sensor 6 changes
# print("\nEngines where sensor 6 changes:")
# print(sensor6_variation[sensor6_variation > 1])

# Compare sensor 6 across selected engines

# plt.figure(figsize=(12, 6))

# for engine_id in [2, 3, 4, 5, 7]:
#     temp = model_df[model_df["engine_id"] == engine_id]

#     plt.step(
#         temp["cycle"],
#         temp["sensor_6"],
#         where="post",
#         label=f"Engine {engine_id}"
#     )

# plt.xlabel("Cycle")
# plt.ylabel("Sensor 6 reading")
# plt.title("Sensor 6 variation across engines")
# plt.legend()
# plt.show()

# sensor6_changes = (
#     model_df.groupby("engine_id")["sensor_6"]
#     .nunique()
# )

# print(sensor6_changes.value_counts())
# for engine_id in [2, 3, 4, 5, 7]:
#     temp = model_df[model_df["engine_id"] == engine_id]

#     print(f"\nEngine {engine_id}")
#     print(temp[temp["sensor_6"].diff() != 0][["cycle", "sensor_6"]])


# print("Sensor 6 vs RUL correlation:",
#       model_df["sensor_6"].corr(model_df["RUL"]))


sensor_corr = model_df[sensor_cols].corrwith(model_df["RUL"])

# print(sensor_corr.sort_values())

sensor_corr.sort_values().plot(
    kind="barh",
    figsize=(10, 7),
    title="Correlation of Sensors with RUL"
)

plt.xlabel("Correlation with RUL")
plt.ylabel("Sensors")
plt.axvline(x=0, linestyle="--")
plt.tight_layout()
plt.show()