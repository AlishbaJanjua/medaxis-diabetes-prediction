# MedAxis: Clinical Diabetes Risk Assessment

A machine learning web application that predicts diabetes risk from patient clinical data using Logistic Regression with PCA dimensionality reduction. Built with Streamlit and trained on 100,000 patient records.

---

## Project Structure

```
medaxis-diabetes-prediction/
├── app.py                          # Streamlit web application
├── Diabetes_Prediction_Final.ipynb # Full ML pipeline notebook
├── diabetes_prediction_dataset.csv # Dataset (100,000 patient records)
└── README.md
```

---

## Dataset

**Source:** [Diabetes Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)

The dataset contains 100,000 patient records with the following features:

| Feature | Type | Description |
|---|---|---|
| `gender` | Categorical | Patient biological sex |
| `age` | Numeric | Patient age in years |
| `hypertension` | Binary | Hypertension diagnosis (0/1) |
| `heart_disease` | Binary | Cardiovascular disease diagnosis (0/1) |
| `smoking_history` | Categorical | Smoking status |
| `bmi` | Numeric | Body Mass Index |
| `HbA1c_level` | Numeric | Glycated hemoglobin percentage |
| `blood_glucose_level` | Numeric | Postprandial blood glucose (mg/dL) |
| `diabetes` | Binary | Target variable (0 = Healthy, 1 = Diabetic) |

---

## ML Pipeline

### 1. Data Preprocessing

- **Missing value handling:** `No Info` entries in `smoking_history` are replaced with the column mode (calculated from valid entries only)
- **Duplicate removal:** Exact duplicate rows are dropped
- **Label Encoding:** `gender` column converted to numeric (0/1)
- **One-Hot Encoding:** `smoking_history` encoded into binary columns using `pd.get_dummies` with `drop_first=True`

### 2. Feature Engineering

One interaction feature is created:

- **`Risk_Score`** = `HbA1c_level` x `blood_glucose_level`

This captures the combined clinical signal of glycated hemoglobin and blood glucose, two of the strongest diabetes indicators.

### 3. Dimensionality Reduction (PCA)

Four primary numeric columns (`age`, `bmi`, `HbA1c_level`, `blood_glucose_level`) are standardized using `StandardScaler` and then compressed into two principal components:

- **PCA1** (Physical Matrix): Primarily captures age and BMI variation
- **PCA2** (Clinical Sugar Matrix): Primarily captures glycemic variation

The original four columns are dropped and replaced by `PCA1` and `PCA2` in the final feature set.

### 4. Model

| Setting | Value |
|---|---|
| Algorithm | Logistic Regression |
| Train / Test Split | 80% / 20% |
| Stratified Split | Yes |
| Max Iterations | 1000 (app) / 2000 (notebook) |
| Random State | 42 (app) / 69 (notebook) |

### 5. Evaluation Metrics

The notebook evaluates the model on the held-out test set using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Baseline comparison (DummyClassifier with `most_frequent` strategy)

---

## Streamlit App (MedAxis)

The app provides a clinical-grade UI for real-time diabetes risk prediction.

### Input Fields

**Patient Profile**
- Biological Age (years)
- Biological Gender
- Body Mass Index (BMI)
- Smoking History

**Laboratory Results**
- Postprandial Blood Glucose (mg/dL)
- HbA1c Percentage (%)
- Hypertension Diagnosis
- Cardiovascular Disease

### Output

- **Clinical Status:** Healthy or Unhealthy
- **Risk Probability:** Logistic regression confidence score (%)
- **PCA Spatial Distribution Chart:** Patient plotted against 800 sampled records from the training database
- **Primary Biomarker Comparison Chart:** Patient glucose benchmarked against healthy and diabetic cohort averages

---

## Installation and Setup

### Prerequisites

- Python 3.8 or higher

### Install Dependencies

```bash
pip install streamlit pandas numpy matplotlib scikit-learn
```

### Run the App

```bash
streamlit run app.py
```

Make sure `diabetes_prediction_dataset.csv` is in the same directory as `app.py` before running.

---

## Exploratory Analysis (Notebook)

The Jupyter notebook covers the following beyond model training:

- **Variance and Standard Deviation** of key numeric columns
- **Simple Moving Average** of blood glucose over the first 100 patients
- **Bar Chart:** Target class distribution (Healthy vs Diabetic)
- **Scatter Plot:** BMI vs Blood Glucose colored by diabetes status
- **Line Graph:** Average blood glucose grouped by age
- **PCA Scatter Plot:** 2D visualization of compressed feature space

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, PCA, model training, evaluation |
| Matplotlib | Data visualization |
| Streamlit | Web application framework |

---

## Disclaimer

MedAxis is built for academic and educational purposes. It is not a substitute for professional clinical judgment. Predictions should not be used for actual medical diagnosis or treatment decisions.
