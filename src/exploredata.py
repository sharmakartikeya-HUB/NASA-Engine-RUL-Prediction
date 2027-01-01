from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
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
# df["RUL"] = df["max_cycle"] - df["cycle"]
df["RUL"] = (df["max_cycle"] - df["cycle"]).clip(upper=125)
# Remove temporary max_cycle column
df.drop(columns=["max_cycle"], inplace=True)

# Find columns containing only one unique value
constant_cols = df.columns[df.nunique() == 1]

# Create cleaned DataFrame
model_df = df.drop(columns=constant_cols)
sensor_cols = [
    col for col in model_df.columns
    if col.startswith("sensor_")
]

# print(sensor_cols)
# print("Total sensors:", len(sensor_cols))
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
# sensor readings with rolling means
# plt.figure(figsize=(12, 5))

# plt.plot(
#     engine["cycle"],
#     engine["sensor_11"],
#     label="Original Sensor 11",
#     alpha=0.5
# )
# engine["sensor_11_mean_10"] = (
#     engine["sensor_11"]
#     .rolling(window=10, min_periods=1)
#     .mean()
# )

# engine["sensor_11_std_10"] = (
#     engine["sensor_11"]
#     .rolling(window=10, min_periods=1)
#     .std()
#     .fillna(0)
# )

# print(engine[[
#     "cycle",
#     "sensor_11",
#     "sensor_11_mean_10",
#     "sensor_11_std_10"
# ]].head(15))

# to check if the engines are are sorted by engine_id and cycle or not
# print(model_df[["engine_id", "cycle"]].head(10))
# print(model_df[["engine_id", "cycle"]].tail(10))

# print(
#     model_df[model_df["engine_id"] == 2][
#         ["engine_id", "cycle"]
#     ].head(5)
# )

# Create rolling features for all 15 sensors
# Previously, you created 2 new features for only Sensor 11 of Engine 1.

# Now we will create them for every sensor and every engine.
feature_df = model_df.copy()

for sensor in sensor_cols:

    feature_df[f"{sensor}_mean_10"] = (
        feature_df.groupby("engine_id")[sensor]
        .transform(
            lambda x: x.rolling(
                window=10,
                min_periods=1
            ).mean()
        )
    )

    feature_df[f"{sensor}_std_10"] = (
        feature_df.groupby("engine_id")[sensor]
        .transform(
            lambda x: x.rolling(
                window=10,
                min_periods=1
            ).std()
        )
        .fillna(0)
    )

# print(feature_df.shape)
# print(feature_df.isnull().sum().sum())

# print(
#     feature_df[feature_df["engine_id"] == 2][
#         [
#             "engine_id",
#             "cycle",
#             "sensor_11",
#             "sensor_11_mean_10",
#             "sensor_11_std_10"
#         ]
#     ].head(12)
# )

# print(
#     feature_df[feature_df["engine_id"] == 2][
#         [
#             "engine_id",
#             "cycle",
#             "sensor_11",
#             "sensor_11_mean_10",
#             "sensor_11_std_10"
#         ]
#     ].head(12)
# )

X = feature_df.drop(columns=["engine_id", "RUL"])
y = feature_df["RUL"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(
        X,
        y,
        groups=feature_df["engine_id"]
    )
)

X_train = X.iloc[train_idx]
X_val = X.iloc[val_idx]

y_train = y.iloc[train_idx]
y_val = y.iloc[val_idx]

# print("Training shape:", X_train.shape)
# print("Validation shape:", X_val.shape)

print(
  "Training engines:",
   feature_df.iloc[train_idx]["engine_id"].nunique()
)

print(
    "Validation engines:",
    feature_df.iloc[val_idx]["engine_id"].nunique()
)

# from here we start training the model using Random Forest Regressor

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# print("Random Forest training completed!")
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Predict RUL for validation engines
y_pred = model.predict(X_val)

# Calculate evaluation metrics
mae = mean_absolute_error(y_val, y_pred)
rmse = np.sqrt(mean_squared_error(y_val, y_pred))
r2 = r2_score(y_val, y_pred)

# print("MAE:", mae)
# print("RMSE:", rmse)
# print("R2 Score:", r2)

plt.figure(figsize=(8, 6))

plt.scatter(y_val, y_pred, alpha=0.3)

plt.plot(
    [y_val.min(), y_val.max()],
    [y_val.min(), y_val.max()],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual RUL")
plt.ylabel("Predicted RUL")
plt.title("Actual vs Predicted RUL - Random Forest")

# plt.show()

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.head(15))

# Next step: Visualize feature importance
# Let's create a professional horizontal bar chart. This will be useful in your project report and final dashboard.
top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Top 15 Feature Importances - Random Forest")

plt.tight_layout()
# plt.show()

from sklearn.inspection import permutation_importance

# perm_result = permutation_importance(
#     model,
#     X_val,
#     y_val,
#     n_repeats=5,
#     random_state=42,
#     scoring="neg_mean_absolute_error",
#     n_jobs=-1
# )

# perm_df = pd.DataFrame({
#     "Feature": X_val.columns,
#     "Importance": perm_result.importances_mean
# })

# perm_df = perm_df.sort_values(
#     by="Importance",
#     ascending=False
# )

# # print("\nTop 15 Permutation Importances:")
# # print(perm_df.head(15))

# top_perm = perm_df.head(15).sort_values(
#     by="Importance",
#     ascending=True
# )

# plt.figure(figsize=(10, 7))

# plt.barh(
#     top_perm["Feature"],
#     top_perm["Importance"]
# )

# plt.xlabel("Increase in MAE (cycles)")
# plt.ylabel("Features")
# plt.title("Top 15 Permutation Feature Importances")

# plt.tight_layout()
# plt.show()

# param_grid = {
#     "n_estimators": [100, 200, 300],
#     "max_depth": [10, 20, 30, None],
#     "min_samples_split": [2, 5, 10],
#     "min_samples_leaf": [1, 2, 4]
# }

# group_kfold = GroupKFold(n_splits=5)
# groups = feature_df.iloc[train_idx]["engine_id"]

# random_search = RandomizedSearchCV(
#     estimator=RandomForestRegressor(
#         random_state=42,
#         n_jobs=1
#     ),
#     param_distributions=param_grid,
#     n_iter=20,
#     scoring="neg_mean_absolute_error",
#     cv=group_kfold,
#     random_state=42,
#     n_jobs=-1,
#     verbose=2
# )

# # STEP 1: Train and tune
# random_search.fit(X_train, y_train, groups=groups)

# # STEP 2: Best parameters
# print("Best Parameters:")
# print(random_search.best_params_)

# print("Best Cross-Validation MAE:")
# print(-random_search.best_score_)

# STEP 3: Evaluate tuned model
#  best_model = random_search.best_estimator_
# y_tuned_pred = best_model.predict(X_val)

# tuned_mae = mean_absolute_error(y_val, y_tuned_pred)
# tuned_rmse = np.sqrt(mean_squared_error(y_val, y_tuned_pred))
# tuned_r2 = r2_score(y_val, y_tuned_pred)

# print("\nTuned Model Results")
# print("MAE:", tuned_mae)
# print("RMSE:", tuned_rmse)
# print("R2 Score:", tuned_r2)

# STEP 4: Save model
# import joblib
# joblib.dump(best_model, "best_random_forest.pkl")
# print("Model saved successfully!")

# Load NASA official test dataset
# Load previously trained model
import joblib

best_model = joblib.load("best_random_forest.pkl")

print("Tuned model loaded successfully!")

test_df = pd.read_csv(
    "data/raw/test_FD001.txt",
    sep=r"\s+",
    header=None
)

# Assign column names
# Assign original NASA dataset column names
columns = (
    ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

test_df.columns = columns
print("Test dataset shape:", test_df.shape)
print(test_df.head())

# Step 1: Remove constant columns
constant_cols = [
    "setting_3",
    "sensor_1",
    "sensor_5",
    "sensor_10",
    "sensor_16",
    "sensor_18",
    "sensor_19"
]

test_model_df = test_df.drop(columns=constant_cols).copy()


# Step 2: Sort data by engine and cycle
test_model_df = test_model_df.sort_values(
    by=["engine_id", "cycle"]
).reset_index(drop=True)


# Step 3: Select remaining sensors
test_sensor_cols = [
    col for col in test_model_df.columns
    if col.startswith("sensor_")
]


# Step 4: Create rolling features
test_feature_df = test_model_df.copy()

for sensor in test_sensor_cols:

    test_feature_df[f"{sensor}_mean_10"] = (
        test_feature_df.groupby("engine_id")[sensor]
        .transform(lambda x: x.rolling(window=10, min_periods=1).mean())
    )

    test_feature_df[f"{sensor}_std_10"] = (
        test_feature_df.groupby("engine_id")[sensor]
        .transform(lambda x: x.rolling(window=10, min_periods=1).std())
        .fillna(0)
    )


# Step 5: Check results
print("Test model shape:", test_model_df.shape)
print("Test feature shape:", test_feature_df.shape)
print("Missing values:", test_feature_df.isnull().sum().sum())

# Get the last cycle of each engine
test_last = test_feature_df.groupby("engine_id").tail(1)

print("Last cycle data shape:", test_last.shape)
# Remove engine_id because it was not used during training
X_test = test_last.drop(columns=["engine_id"])

# Ensure exactly the same feature order as training
X_test = X_test[X_train.columns]

print("X_test shape:", X_test.shape)
# Predict remaining useful life
test_predictions = best_model.predict(X_test)

print("First 10 RUL Predictions:")
print(test_predictions[:10])
# Load actual RUL values
actual_rul = pd.read_csv(
    "data/raw/RUL_FD001.txt",
    sep=r"\s+",
    header=None
)

actual_rul = actual_rul.iloc[:, 0].values

print("Actual RUL shape:", actual_rul.shape)
print("First 10 actual RUL values:")
print(actual_rul[:10])

# Cap actual RUL to match our training target
actual_rul_capped = np.minimum(actual_rul, 125)

# Evaluate against capped target
test_mae = mean_absolute_error(
    actual_rul_capped,
    test_predictions
)

test_rmse = np.sqrt(mean_squared_error(
    actual_rul_capped,
    test_predictions
))

test_r2 = r2_score(
    actual_rul_capped,
    test_predictions
)

print("\nOfficial Test Results - Capped RUL")
print("MAE:", test_mae)
print("RMSE:", test_rmse)
print("R2 Score:", test_r2)
import matplotlib.pyplot as plt

# plt.figure(figsize=(8, 6))

# plt.scatter(
#     actual_rul_capped,
#     test_predictions,
#     alpha=0.7
# )

# plt.plot(
#     [0, 125],
#     [0, 125],
#     "r--"
# )

# plt.xlabel("Actual RUL")
# plt.ylabel("Predicted RUL")
# plt.title("NASA Official Test: Actual vs Predicted RUL")
# plt.grid(alpha=0.3)

# plt.show()

error_df = pd.DataFrame({
    "Engine_ID": test_last["engine_id"].values,
    "Actual_RUL": actual_rul_capped,
    "Predicted_RUL": test_predictions
})

error_df["Absolute_Error"] = abs(
    error_df["Actual_RUL"] - error_df["Predicted_RUL"]
)

error_df = error_df.sort_values(
    by="Absolute_Error",
    ascending=False
)

# print("Top 10 engines with highest prediction errors:")
# print(error_df.head(10))
# Save official test predictions

error_df.to_csv(
    "official_test_predictions.csv",
    index=False
)

print("Test predictions saved successfully!")
