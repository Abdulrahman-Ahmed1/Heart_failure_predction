# ❤️ Heart Failure Prediction Using Machine Learning

<p align="center">

**An Intelligent Machine Learning System for Heart Disease Prediction**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red.svg)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

</p>

---

## 🚀 Live Demo

**Try the application online:**

### [❤️ Open HeartCare AI – Live Demo](https://heartfailurepredction-nfsnbvh4gtape6hswm3kw9.streamlit.app/Heart_Disease_Prediction)

The application is deployed using Streamlit Community Cloud.

### Application Features

- Interactive Home Dashboard.
- Heart Disease Prediction.
- Patient Clinical Information Input.
- Data Analysis and Visualization.
- Machine Learning Model Comparison.
- Prediction Probability Display.

---

## 1. Project Overview

Heart Failure Prediction is a Machine Learning classification project designed to analyze patient clinical data and predict the presence or absence of heart disease.

The project uses multiple classification algorithms to compare their performance and identify the most suitable model for prediction.

An interactive web application was developed using Streamlit, allowing users to enter clinical measurements and receive predictions from the trained Support Vector Machine (SVM) model.

### Project Objectives

- Analyze clinical data to identify patterns and relationships.
- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess the dataset.
- Train multiple Machine Learning classification models.
- Evaluate and compare model performance.
- Select the best-performing model according to evaluation metrics.
- Develop an interactive web application using Streamlit.

---

## 2. Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and preprocessing |
| XGBoost | Gradient Boosting classification |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive web application |
| Jupyter Notebook | Data analysis and model development |

---

## 3. Dataset Description

The project uses the `heart.csv` dataset containing clinical information about patients.

### Dataset Information

| Description | Value |
|---|---:|
| Total Records | 918 |
| Input Features | 11 |
| Target Variable | HeartDisease |
| Missing Values | 0 |
| Duplicate Records | 0 |
| Training Data | 80% |
| Testing Data | 20% |
| Random State | 42 |

### Dataset Features

| Feature | Description |
|---|---|
| Age | Patient's age in years |
| Sex | Patient's sex |
| ChestPainType | Type of chest pain |
| RestingBP | Resting blood pressure |
| Cholesterol | Serum cholesterol level |
| FastingBS | Fasting blood sugar indicator |
| RestingECG | Resting electrocardiogram results |
| MaxHR | Maximum heart rate achieved |
| ExerciseAngina | Exercise-induced angina |
| Oldpeak | ST depression measurement |
| ST_Slope | Slope of the ST segment |

### Target Variable

`HeartDisease` is the target column.

- `0` = No Heart Disease
- `1` = Heart Disease

---

## 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset, identify patterns, and discover relationships between clinical features and the target variable.

### Analysis Performed

1. Dataset inspection using `head()`, `info()`, and `describe()`.
2. Checking missing values and duplicate records.
3. Age distribution analysis.
4. Sex distribution analysis.
5. Chest pain type analysis.
6. Resting blood pressure analysis.
7. Cholesterol distribution analysis.
8. Fasting blood sugar analysis.
9. Resting ECG analysis.
10. Maximum heart rate analysis.
11. Exercise-induced angina analysis.
12. Oldpeak analysis.
13. ST Slope analysis.
14. Heart disease target distribution.

### Important EDA Observations

- The original dataset contains 918 patient records.
- Male records are more frequent than female records.
- ASY is the most frequent chest pain category, with 496 records.
- Cholesterol contains 171 zero values.
- RestingBP contains invalid zero values.
- Oldpeak contains negative values that require preprocessing.
- The target variable contains both positive and negative classes.

---

## 5. Data Cleaning & Preprocessing

Several preprocessing operations were applied before training the Machine Learning models.

### 5.1 Handling Invalid Values

| Feature | Issue | Applied Treatment |
|---|---|---|
| RestingBP | Zero values | Remove records where RestingBP = 0 |
| Cholesterol | Zero values | Replace zeros with the median |
| Oldpeak | Negative values | Replace negative values with the median of non-negative values |

### 5.2 Encoding Categorical Features

OneHotEncoder was used for categorical features:

- Sex
- ChestPainType
- RestingECG
- ExerciseAngina
- ST_Slope

The encoder uses `drop='first'`.

### 5.3 Feature Scaling

StandardScaler was applied to the following numerical features:

- Age
- RestingBP
- Cholesterol
- MaxHR

### 5.4 Train-Test Split

The dataset was divided into:

- Training Data: 80%
- Testing Data: 20%

The split uses `random_state=42` to support reproducibility.

---

## 6. Machine Learning Models

Seven classification algorithms were trained and evaluated.

### 1. Logistic Regression

A supervised classification algorithm that estimates the probability of a class using a logistic function.

**Purpose:** Establish a baseline classification model.

### 2. Support Vector Machine (SVM)

A classification algorithm that finds an optimal decision boundary separating different classes.

**Purpose:** Classify patients based on their clinical features.

### 3. Random Forest

An ensemble learning algorithm that combines multiple Decision Trees to improve classification performance.

**Purpose:** Improve prediction stability and classification accuracy.

### 4. XGBoost

An optimized gradient boosting algorithm that builds sequential decision trees to reduce prediction errors.

**Purpose:** Evaluate the performance of an advanced boosting model.

### 5. Decision Tree

A tree-based classification algorithm that makes predictions through a sequence of decision rules.

**Purpose:** Provide a simple and interpretable classification approach.

### 6. Gradient Boosting

An ensemble algorithm that builds models sequentially, with each new model attempting to correct previous errors.

**Purpose:** Improve predictive performance through boosting.

### 7. K-Nearest Neighbors (KNN)

A distance-based classification algorithm that predicts a class according to the nearest training observations.

**Purpose:** Classify patients based on similarities between their clinical measurements.

---

## 7. Model Evaluation Metrics

All models were evaluated using the same testing dataset.

| Metric | Description |
|---|---|
| Accuracy | Percentage of correctly classified records |
| Precision | Percentage of positive predictions that are correct |
| Recall | Percentage of actual positive cases correctly identified |
| F1-Score | Harmonic mean of Precision and Recall |
| ROC-AUC | Measures the model's ability to distinguish between classes |

### Additional Evaluation Tools

**Confusion Matrix**

Used to examine correct and incorrect predictions for both classes.

**Classification Report**

Provides detailed Precision, Recall, and F1-Score results for each class.

---

## 8. Model Comparison

The following table presents the evaluation results recorded in the project notebook.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| SVM | **87.50%** | 90.09% | **89.29%** | **89.69%** | 92.72% |
| Random Forest | 86.96% | 90.00% | 88.39% | 89.19% | **93.04%** |
| Logistic Regression | 86.41% | **91.43%** | 85.71% | 88.48% | 91.27% |
| Gradient Boosting | 84.78% | 88.18% | 86.61% | 87.39% | 91.96% |
| KNN | 83.70% | 89.42% | 83.04% | 86.11% | 90.36% |
| XGBoost | 83.15% | 89.32% | 82.14% | 85.58% | 92.00% |
| Decision Tree | 73.37% | 81.19% | 73.21% | 77.00% | 73.41% |

### Best Model: SVM

SVM was selected as the final prediction model used in the Streamlit application.

**SVM Performance:**

| Metric | Score |
|---|---:|
| Accuracy | 87.50% |
| Precision | 90.09% |
| Recall | 89.29% |
| F1-Score | 89.69% |
| ROC-AUC | 92.72% |

### Model Selection Explanation

SVM achieved the highest Accuracy, Recall, and F1-Score among the evaluated models.

However:

- Random Forest achieved the highest ROC-AUC at 93.04%.
- Logistic Regression achieved the highest Precision at 91.43%.

SVM was selected based on its overall performance and its strong balance between Accuracy, Recall, and F1-Score.

---

## 9. Streamlit Web Application

The project includes an interactive web application built using Streamlit.

### Application Pages

#### 1. Home Dashboard

- Project overview.
- Dataset statistics.
- Target distribution.
- Main project features.
- Machine Learning workflow.

#### 2. Heart Disease Prediction

- Enter patient clinical measurements.
- Submit patient information.
- Generate an SVM prediction.
- Display the predicted class.
- Display the model-estimated probability.
- View submitted patient information.

#### 3. Data Insights

- Dataset overview.
- Data quality information.
- Target distribution.
- Exploratory Data Analysis.
- Feature comparisons.
- Machine Learning model comparison.
- Key findings.

### Prediction Input Features

The application uses the following patient information:

1. Age
2. Sex
3. Chest Pain Type
4. Resting Blood Pressure
5. Cholesterol
6. Fasting Blood Sugar
7. Resting ECG
8. Maximum Heart Rate
9. Exercise-Induced Angina
10. Oldpeak
11. ST Slope

---

## 10. Project Structure

```text
heart-failure-prediction/
│
├── app/
│   ├── App.py
│   │
│   └── pages/
│       ├── 1_Heart_Disease_Prediction.py
│       └── 2_Data_Insights.py
│
├── models/
│   ├── heart_failure_pipeline.joblib
│   └── heart_failure_svm_notebook.joblib
│
├── NoteBook/
│   └── heart_failure_prediction.ipynb
│
├── RawData/
│   └── heart.csv
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   └── predict.py
│
├── requirements.txt
│
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `App.py` | Main Streamlit dashboard |
| `1_Heart_Disease_Prediction.py` | Patient prediction page |
| `2_Data_Insights.py` | Data analysis and visualization page |
| `heart_failure_prediction.ipynb` | EDA, preprocessing, training, and evaluation |
| `heart.csv` | Original dataset |
| `heart_failure_pipeline.joblib` | Model artifact loaded by the Streamlit application |
| `heart_failure_svm_notebook.joblib` | SVM model artifact saved by the notebook |
| `data_loader.py` | Dataset loading functions |
| `predict.py` | Model loading and prediction functions |
| `requirements.txt` | Project dependencies |

---

## 11. Installation & Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Abdulrahman-Ahmed1/Heart_failure_predction.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Heart_failure_predction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app/App.py
```

The application will open in your default browser.

---

## 12. Running the Jupyter Notebook

To reproduce the data analysis and model training:

1. Open the project folder in VS Code or Jupyter Notebook.
2. Open `NoteBook/heart_failure_prediction.ipynb`.
3. Make sure the dataset is available in `RawData/heart.csv`.
4. Run the notebook cells in order.
5. Review the EDA visualizations.
6. Execute the preprocessing and model training sections.
7. Compare the evaluation results.
8. Run the final model-saving cell.

The notebook saves its SVM artifact as:

```text
heart_failure_svm_notebook.joblib
```

The output location depends on the notebook's current working directory.

---

## 13. Project Limitations

- Model performance depends on the dataset and its quality.
- The dataset may not represent all patient populations.
- Evaluation results are based on one train-test split.
- The application uses a previously saved model artifact.
- Predictions are not guaranteed to be correct for individual patients.
- Further validation and preprocessing review are required before any real-world clinical application.

---

## 14. Future Improvements

Possible future development directions include:

- Hyperparameter tuning.
- Applying cross-validation.
- Improving categorical feature preprocessing.
- Adding feature importance analysis.
- Integrating Explainable AI (XAI) techniques.
- Improving model evaluation and validation.
- Adding more clinical data.
- Enhancing the user interface.
- Deploying additional model versions.

---

## 15. Medical Disclaimer

This project is developed for educational and academic purposes only.

It is a Machine Learning demonstration and is not intended to replace professional medical advice, diagnosis, or treatment.

The predictions generated by this application should not be used to make medical decisions.

---

## 16. Author

**Abdulrahman Ahmed Shaban Elsayed**

**GitHub Repository:**

[Heart Failure Prediction Project](https://github.com/Abdulrahman-Ahmed1/Heart_failure_predction.git)

**Live Application:**

[HeartCare AI – Streamlit Demo](https://heartfailurepredction-nfsnbvh4gtape6hswm3kw9.streamlit.app/Heart_Disease_Prediction)

**Project Category:** Data Science / Machine Learning

**Main Model:** Support Vector Machine (SVM)

**Application Framework:** Streamlit

---

<p align="center">

**Built with Python, Machine Learning & Streamlit ❤️**

</p>
