# NASA-Engine-RUL-Prediction
A machine learning project that predicts the Remaining Useful Life (RUL) of turbofan jet engines using NASA's C-MAPSS dataset, sensor data analysis, and predictive maintenance techniques.
## Project Progress

### Phase 1: Dataset Setup and Initial Exploration — Completed

Successfully loaded and explored the NASA C-MAPSS FD001 training dataset using Python and Pandas.

#### Dataset Overview

- **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Dataset
- **Subset:** FD001
- **Total observations:** 20,631
- **Total columns:** 26
- **Training engines:** 100

#### Dataset Structure

| Column | Description |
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
- Created `src/exploredata.py` for initial data exploration.
- Loaded the whitespace-separated dataset using Pandas.
- Verified the dataset dimensions and inspected the first five observations.

#### Technologies Used

- Python
- Pandas
- VS Code
- Git and GitHub

#### Next Steps

- Assign meaningful column names.
- Check for missing values and duplicate observations.
- Analyze individual engine lifecycles.
- Create the Remaining Useful Life (RUL) target variable.
- Visualize sensor measurements over time.
- Prepare the dataset for machine learning model training.

### Project Directory Structure

```text
NASA-Engine-RUL-Prediction/
├── data/
│   └── raw/                 # Local dataset (excluded from Git)
├── src/
│   └── exploredata.py       # Initial dataset exploration
├── .gitignore
├── LICENSE
└── README.md
```
