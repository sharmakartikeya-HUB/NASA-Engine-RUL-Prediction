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

# sensor_corr.sort_values().plot(
#     kind="barh",
#     figsize=(10, 7),
#     title="Correlation of Sensors with RUL"
# )

# plt.xlabel("Correlation with RUL")
# plt.ylabel("Sensors")
# plt.axvline(x=0, linestyle="--")
# plt.tight_layout()
# plt.show()


# for sensor in ["sensor_11", "sensor_12"]:
#     engine_corr = model_df.groupby("engine_id").apply(
#         lambda x: x[sensor].corr(x["RUL"])
#     )

#     print(f"\n{sensor}")
#     print(engine_corr.describe())

# this is for sensor 11 and 12 
# fig, axes = plt.subplots(2, 1, figsize=(12, 9))

# for sensor, ax in zip(["sensor_11", "sensor_12"], axes):

#     for engine_id in [1, 2, 3, 4, 5]:
#         temp = model_df[model_df["engine_id"] == engine_id]

#         ax.plot(
#             temp["cycle"],
#             temp[sensor],
#             label=f"Engine {engine_id}"
#         )

#     ax.set_title(f"{sensor} across different engines")
#     ax.set_xlabel("Cycle")
#     ax.set_ylabel("Sensor reading")
#     ax.legend()

# plt.tight_layout()
# plt.show()

# for 4 and 20
# fig, axes = plt.subplots(2, 1, figsize=(12, 9))

# for sensor, ax in zip(["sensor_4", "sensor_20"], axes):

#     for engine_id in [1, 2, 3, 4, 5]:
#         temp = model_df[model_df["engine_id"] == engine_id]

#         ax.plot(
#             temp["cycle"],
#             temp[sensor],
#             label=f"Engine {engine_id}"
#         )

#     ax.set_title(f"{sensor} across different engines")
#     ax.set_xlabel("Cycle")
#     ax.set_ylabel("Sensor reading")
#     ax.legend()

# plt.tight_layout()
# plt.show()


# for 7 and 21
# fig, axes = plt.subplots(2, 1, figsize=(12, 9))

# for sensor, ax in zip(["sensor_7", "sensor_21"], axes):

#     for engine_id in [1, 2, 3, 4, 5]:
#         temp = model_df[model_df["engine_id"] == engine_id]

#         ax.plot(
#             temp["cycle"],
#             temp[sensor],
#             label=f"Engine {engine_id}"
#         )

#     ax.set_title(f"{sensor} across different engines")
#     ax.set_xlabel("Cycle")
#     ax.set_ylabel("Sensor reading")
#     ax.legend()

# plt.tight_layout()
# plt.show()

#now for 2 and 15
# fig, axes = plt.subplots(2, 1, figsize=(12, 9))

# for sensor, ax in zip(["sensor_2", "sensor_15"], axes):

#     for engine_id in [1, 2, 3, 4, 5]:
#         temp = model_df[model_df["engine_id"] == engine_id]

#         ax.plot(
#             temp["cycle"],
#             temp[sensor],
#             label=f"Engine {engine_id}"
#         )

#     ax.set_title(f"{sensor} across different engines")
#     ax.set_xlabel("Cycle")
#     ax.set_ylabel("Sensor reading")
#     ax.legend()

# plt.tight_layout()
# plt.show()

# now 3,8,9,13,14,17
# remaining_sensors = [
#     "sensor_3",
#     "sensor_8",
#     "sensor_9",
#     "sensor_13",
#     "sensor_14",
#     "sensor_17"
# ]

# fig, axes = plt.subplots(3, 2, figsize=(16, 14))

# for i, sensor in enumerate(remaining_sensors):

#     ax = axes[i // 2, i % 2]

#     for engine_id in [1, 2, 3, 4, 5]:
#         temp = model_df[model_df["engine_id"] == engine_id]

#         ax.plot(
#             temp["cycle"],
#             temp[sensor],
#             label=f"Engine {engine_id}",
#             alpha=0.8
#         )

#     ax.set_title(f"{sensor} across different engines")
#     ax.set_xlabel("Cycle")
#     ax.set_ylabel("Sensor reading")
#     ax.legend()

# plt.tight_layout()
# plt.show() 

# now we will check for the senors 3,8,9,13,14,17 correlation with indivdual 100 engines
remaining_sensors = [
    "sensor_3",
    "sensor_8",
    "sensor_9",
    "sensor_13",
    "sensor_14",
    "sensor_17"
]

# for sensor in remaining_sensors:

#     engine_corr = model_df.groupby("engine_id").apply(
#         lambda x: x[sensor].corr(x["RUL"])
#     )

#     print(f"\n{sensor}")
#     print("Mean:", round(engine_corr.mean(), 3))
#     print("Std:", round(engine_corr.std(), 3))
#     print("Minimum:", round(engine_corr.min(), 3))
#     print("Maximum:", round(engine_corr.max(), 3))
#     print("Negative correlations:", (engine_corr < 0).sum())
#     print("Positive correlations:", (engine_corr > 0).sum())

#  now we are entering feature engineering
# rightnow we are getting rolling means and standard deviations
engine = model_df[model_df["engine_id"] == 1].copy()

engine["sensor_11_mean_10"] = (
    engine["sensor_11"]
    .rolling(window=10)
    .mean()
)

engine["sensor_11_std_10"] = (
    engine["sensor_11"]
    .rolling(window=10)
    .std()
)

print(
    engine[
        [
            "cycle",
            "sensor_11",
            "sensor_11_mean_10",
            "sensor_11_std_10"
        ]
    ].head(15)
)

# sensor readings with rolling means
# plt.figure(figsize=(12, 5))

# plt.plot(
#     engine["cycle"],
#     engine["sensor_11"],
#     label="Original Sensor 11",
#     alpha=0.5
# )
engine["sensor_11_mean_10"] = (
    engine["sensor_11"]
    .rolling(window=10, min_periods=1)
    .mean()
)

engine["sensor_11_std_10"] = (
    engine["sensor_11"]
    .rolling(window=10, min_periods=1)
    .std()
    .fillna(0)
)

print(engine[[
    "cycle",
    "sensor_11",
    "sensor_11_mean_10",
    "sensor_11_std_10"
]].head(15))