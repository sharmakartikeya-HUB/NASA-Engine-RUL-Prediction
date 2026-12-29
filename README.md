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
