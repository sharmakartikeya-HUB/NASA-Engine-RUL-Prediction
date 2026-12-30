# NASA Engine Remaining Useful Life (RUL) Prediction

A machine learning project to predict the **Remaining Useful Life (RUL)** of turbofan jet engines using NASA's C-MAPSS degradation dataset. The project explores sensor behaviour, engine degradation patterns, feature engineering, and predictive maintenance techniques.

## Project Progress

### Phase 1: Dataset Setup and Initial Exploration — Completed

Successfully loaded and explored the NASA C-MAPSS FD001 training dataset using Python and Pandas.

#### Dataset Overview

- **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Dataset
- **Subset:** FD001
- **Training observations:** 20,631
- **Original columns:** 26
- **Training engines:** 100
- **Sensors:** 21

#### Dataset Structure

| Columns | Description |
|---|---|
| 1 | Engine ID |
| 2 | Operational cycle |
| 3–5 | Operational settings |
| 6–26 | Sensor measurements |

Each row represents an observation of a turbofan engine at a particular operational cycle.

#### Work Completed

- Set up the project repository using Git and GitHub.
- Organized the dataset inside the `data/raw/` directory.
- Configured `.gitignore` to exclude raw dataset files.
- Created `src/exploredata.py` for data exploration.
- Loaded the whitespace-separated dataset using Pandas.
- Assigned meaningful column names to all 26 original columns.
- Inspected dataset structure, data types, and missing values.
- Calculated the Remaining Useful Life (RUL) for each training observation using:

  `RUL = Maximum Engine Cycle - Current Engine Cycle`

### Phase 2: Data Cleaning and Sensor Analysis — Completed

#### Data Cleaning

- Identified constant columns using Pandas `nunique()`.
- Found 7 constant columns: `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, and `sensor_19`.
- Removed these columns from the modelling DataFrame.
- Retained 15 sensor measurements for further analysis.

#### Sensor Analysis and Visualization

- Examined individual engine lifecycles.
- Visualized sensor readings against operational cycles.
- Used rolling averages to understand sensor trends and reduce short-term fluctuations.
- Compared sensor behaviour across multiple engines.
- Investigated relationships between individual sensor measurements and RUL.
- Calculated sensor-to-RUL correlations across the complete training dataset.
- Calculated per-engine correlations to investigate consistency across the 100 engines.

#### Sensor Correlation Analysis

The following table shows the correlation of the 15 retained sensors with RUL across the complete training dataset.

| Sensor | Correlation with RUL |
|---|---:|
| sensor_11 | -0.6962 |
| sensor_4 | -0.6789 |
| sensor_12 | +0.6720 |
| sensor_7 | +0.6572 |
| sensor_21 | +0.6357 |
| sensor_15 | -0.6427 |
| sensor_20 | +0.6294 |
| sensor_2 | -0.6065 |
| sensor_17 | -0.6062 |
| sensor_3 | -0.5845 |
| sensor_8 | -0.5640 |
| sensor_13 | -0.5626 |
| sensor_9 | -0.3901 |
| sensor_14 | -0.3068 |
| sensor_6 | -0.1283 |

**Key observations:**

- Several sensors show relatively strong relationships with RUL.
- Some sensors generally increase as RUL decreases, while others generally decrease.
- Sensors 11, 12, 3, and 17 showed particularly consistent correlation directions across individual engines.
- Sensors 9 and 14 showed more variation in their relationships across engines.
- Sensor readings contain fluctuations, making trend-based feature engineering worth investigating.

*Note: Correlation indicates linear association, not causation or guaranteed predictive importance.*

### Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- VS Code
- Git and GitHub

### Phase 3: Feature Engineering — Upcoming

- Calculate rolling mean features for sensor measurements.
- Calculate rolling standard deviation features.
- Explore additional degradation-related features.
- Prepare training and validation datasets while avoiding data leakage.

### Phase 4: Machine Learning Modelling — Upcoming

- Prepare features and target variables.
- Split data using engine-wise validation.
- Train a Random Forest regression model.
- Evaluate predictions using suitable regression metrics.
- Compare model performance and investigate improvements.

### Phase 5: Prediction and Deployment — Planned

- Predict RUL for unseen test engine observations.
- Compare predictions with actual RUL values.
- Build an interactive Streamlit application.
- Present engine health and remaining useful life predictions.

## Project Directory Structure

```text
NASA-Engine-RUL-Prediction/
├── data/
│   └── raw/                 # Raw dataset (excluded from Git)
├── src/
│   └── exploredata.py       # Dataset exploration and analysis
├── .gitignore
└── README.md
```

## Project Objective

The main objective is to understand how turbofan engine sensor measurements change over time and develop a machine learning model capable of estimating the remaining useful life of an engine.

This project focuses on learning the complete machine learning workflow, from raw data exploration and feature engineering to model development and deployment.

## Model Training and Evaluation

### Train-Validation Split

The training dataset was divided into training and validation sets using `GroupShuffleSplit` from Scikit-learn.

Instead of randomly splitting individual rows, the data was split according to engine IDs. This ensures that the model is evaluated on completely unseen engines.

- Training engines: 80
- Validation engines: 20
- Training samples: 16,561
- Validation samples: 4,070
- Input features: 48

Engine IDs were excluded from the model's input features to prevent the model from learning engine-specific identifiers.

### Machine Learning Model

Random Forest Regressor was selected as the baseline model for predicting Remaining Useful Life (RUL).

Model configuration:

- `n_estimators = 100`
- `random_state = 42`
- `n_jobs = -1`

Random Forest combines predictions from multiple decision trees and can capture complex, non-linear relationships between sensor readings and engine degradation.

### Evaluation Metrics

The model was evaluated using three regression metrics:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted RUL.
- **Root Mean Squared Error (RMSE):** Penalizes larger prediction errors more heavily.
- **R² Score:** Measures how well the model explains the variation in RUL.

### Experiment 1: Random Forest without RUL Capping

The first model was trained using the original RUL values calculated directly from the engine's maximum operating cycle.

```python
df["RUL"] = df["max_cycle"] - df["cycle"]
```

Validation results:

| Metric | Score |
|---|---:|
| MAE | 24.1171 |
| RMSE | 32.8744 |
| R² Score | 0.7493 |

The model captured engine degradation patterns reasonably well but showed larger prediction errors for engines with high remaining useful life.

### Experiment 2: Random Forest with RUL Capping

A second experiment was conducted by capping the maximum RUL value at 125 cycles.

```python
df["RUL"] = (df["max_cycle"] - df["cycle"]).clip(upper=125)
```

This approach treats engines with more than 125 cycles of remaining life as having an RUL of 125 cycles, allowing the model to focus on degradation during the later stages of engine operation.

Validation results:

| Metric | Score |
|---|---:|
| MAE | 10.1809 |
| RMSE | 15.3598 |
| R² Score | 0.8644 |

### Model Performance Comparison

| Metric | Without RUL Capping | With RUL Capping |
|---|---:|---:|
| MAE | 24.1171 | 10.1809 |
| RMSE | 32.8744 | 15.3598 |
| R² Score | 0.7493 | 0.8644 |

Both experiments used the same engine-wise training and validation split.

The capped RUL experiment achieved lower validation errors and a higher R² score. However, the target variable changed between experiments, so the metrics are not directly comparable as measurements of exact lifetime prediction.

### Prediction Visualization

An Actual vs. Predicted RUL scatter plot was generated using Matplotlib to analyze model performance.

The diagonal reference line represents perfect predictions. Observations closer to this line indicate smaller prediction errors.

The capped model demonstrated relatively accurate predictions near engine failure, although prediction errors remained noticeable for some engines with higher RUL values.

### Current Project Status

- [x] Data loading and inspection
- [x] Exploratory data analysis
- [x] Data preprocessing
- [x] Sensor selection
- [x] Rolling mean and standard deviation feature engineering
- [x] Engine-wise train-validation splitting
- [x] Random Forest baseline training
- [x] Model evaluation and visualization
- [x] RUL capping experiment
- [ ] Feature importance analysis
- [ ] Model hyperparameter tuning
- [ ] Evaluation on NASA's official test dataset
- [ ] Model serialization
- [ ] Streamlit deployment
