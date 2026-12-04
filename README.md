# Road Accident Risk Prediction | Machine Learning

A machine learning regression project that predicts **road accident risk** based on road conditions, environmental factors, and accident-related characteristics.

The project focuses on building a structured machine learning workflow, from initial dataset exploration and validation to data cleaning, categorical encoding, model optimization, evaluation, and prediction submission.

## 🎯 Project Overview

The objective is to develop a regression model capable of predicting continuous accident risk values based on 12 input features.

**Target variable:** `accident_risk`

- Continuous numerical target representing road accident risk.

**Dataset:**

- Training samples (before duplicate removal): 517,754
- Training samples (after duplicate removal): 517,098
- Test samples: 172,585
- Input features: 12

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- LightGBM

## ⚙️ Project Workflow

### 1. Data Loading & Validation

- Loaded training and testing datasets.
- Inspected dataset dimensions and feature distributions.
- Examined numerical statistics using `describe()`.
- Validated column alignment between training and testing datasets.
- Checked for missing values and duplicate records.
- Inspected numerical distributions and potential outliers.
- Generated boxplots for numerical feature analysis.
- Checked categorical features for inconsistent values and potential issues.

### 2. Data Preprocessing

- **Duplicate handling:** Removed exact duplicate observations from the training dataset while preserving the first occurrence.
- **Outlier analysis:** Inspected numerical outliers using the IQR method.
- **Outlier treatment:** Retained potential outliers in `num_reported_accidents` because the observed values were considered plausible.
- **Categorical encoding:** Applied Label Encoding to categorical features:
  - `road_type`
  - `lighting`
  - `weather`
  - `time_of_day`
- **Feature alignment:** Fitted encoders on training data and applied the same mappings to corresponding test features.

**Important:** Potential numerical outliers were retained rather than automatically removed or capped. Extreme values can represent meaningful accident-related observations rather than data-entry errors.

### 3. Train-Validation Split & Cross-Validation

Implemented an **80/20 Train-Validation Split** to evaluate model performance on unseen observations.

- Training samples: 413,678
- Validation samples: 103,420
- Random state: 42

Additionally, implemented **5-Fold KFold Cross-Validation** for hyperparameter optimization.

Evaluation metrics:

- MAE
- RMSE
- R²

### 4. Model Training & Evaluation

Used **LightGBM Regressor** for accident risk prediction.

The initial model configuration included:

- `n_estimators`: 300
- `learning_rate`: 0.05
- `num_leaves`: 31
- `max_depth`: -1

**Initial Validation Results:**

| Metric | Score |
|---|---:|
| MAE | 0.0436 |
| RMSE | 0.0560 |
| R² | 0.8868 |

### 5. Hyperparameter Optimization

Implemented **GridSearchCV** to identify a better LightGBM configuration.

The search evaluated:

- `n_estimators`: [200, 300, 500]
- `learning_rate`: [0.03, 0.05]
- `num_leaves`: [15, 31, 50]
- `max_depth`: [-1, 10]

The search covered 36 hyperparameter combinations using 5-fold cross-validation, resulting in 180 model fits.

RMSE was selected as the primary optimization metric.

**Best hyperparameters:**

```python
{
    'learning_rate': 0.05,
    'max_depth': 10,
    'n_estimators': 500,
    'num_leaves': 50
}
```

### 6. Final Model Performance

**Validation Results After GridSearchCV:**

| Metric | Initial Model | Tuned Model |
|---|---:|---:|
| MAE | 0.0436 | 0.0435 |
| RMSE | 0.0560 | 0.0559 |
| R² | 0.8868 | 0.8870 |

The optimized model achieved slightly better performance across all three evaluation metrics.

### 7. Prediction & Submission

- Generated predictions on 172,585 unseen test samples.
- Used the optimized LightGBM model.
- Rounded predictions to three decimal places.
- Preserved the original test IDs.
- Created the final submission DataFrame.
- Validated submission dimensions and column names.
- Checked for missing values and duplicate IDs.
- Exported final predictions to CSV.

**Final submission validation:**

| Check | Result |
|---|---:|
| Submission rows | 172,585 |
| Submission columns | 2 |
| Missing values | 0 |
| Duplicate IDs | 0 |

## 📁 Project Structure

```text
SWYNEX-Dataset-Exploration-Preprocessing/
│
├── road_accident_risk_prediction.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

Dataset files and generated submissions can be excluded from the repository using `.gitignore`.

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/harutyun0avanesyan/SWYNEX_road_accident_risk_prediction
cd SWYNEX-Dataset-Exploration-Preprocessing
```

### 2. Install dependencies

Make sure Python is installed, then run:

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download the original dataset from its source.

Place the following files in the project root directory:

```text
train.csv
test.csv
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `road_accident_risk_prediction.ipynb` and run all cells.

The notebook will generate `submission.csv` containing the final accident risk predictions.

## 💡 Key Takeaways

This project provided practical experience with:

- Exploratory Data Analysis (EDA).
- Data validation and quality inspection.
- Numerical feature distribution analysis.
- Duplicate detection and removal.
- Outlier detection using the IQR method.
- Categorical encoding with LabelEncoder.
- Train-validation splitting.
- 5-Fold Cross-Validation.
- LightGBM regression.
- Hyperparameter optimization using GridSearchCV.
- Model evaluation using MAE, RMSE and R².
- Prediction generation and submission validation.

---

**Author:** Harutyun Avanesyan

**Project Type:** Supervised Machine Learning | Regression

**Internship:** SWYNEX Technologies | Task 1
