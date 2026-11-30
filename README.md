# Heart Failure / Heart Disease Prediction

A machine-learning classification project using `RawData/heart.csv`. It includes a notebook for training and evaluating models, plus a Streamlit app for interactive predictions.

> **Medical disclaimer:** This project is for educational demonstration only. Its output is not a medical diagnosis and should not guide treatment. Consult a qualified healthcare professional for medical concerns.

## Project workflow

1. Load and explore the dataset.
2. Prepare features and split the data into training and testing sets.
3. Train and evaluate classification models in the notebook.
4. Save the fitted model and preprocessing information.
5. Enter measurements in the Streamlit app and view the model's estimate.

The app's packaged model is a fitted SVM pipeline. It handles the preprocessing expected by that pipeline internally.

## Dataset

The dataset is `RawData/heart.csv`; the target column is `HeartDisease`.

| Feature | Description |
|---|---|
| `Age` | Age in years |
| `Sex` | Sex category recorded in the dataset |
| `ChestPainType` | Chest-pain category |
| `RestingBP` | Resting blood pressure |
| `Cholesterol` | Cholesterol measurement |
| `FastingBS` | Fasting blood sugar indicator |
| `RestingECG` | Resting ECG category |
| `MaxHR` | Maximum heart rate |
| `ExerciseAngina` | Exercise-induced angina indicator |
| `Oldpeak` | Oldpeak measurement |
| `ST_Slope` | ST-slope category |
| `HeartDisease` | Target label |

Refer to the CSV and notebook for the dataset's exact category values and encodings.

## Notebook preprocessing and models

The notebook includes model training and evaluation, including an SVM classifier. Its preprocessing includes one-hot encoding categorical columns and scaling `Age`, `RestingBP`, `Cholesterol`, and `MaxHR`. The notebook's final added cell saves the fitted SVM and preprocessing metadata.

The notebook model artifact and the app's pipeline are separate files. Do not substitute one for the other without updating the code that loads it.

## Project structure

```text
heart-failure-prediction/
├── app/
│   ├── Home.py
│   └── pages/                  # Prediction and data-insights pages
├── models/
│   ├── heart_failure_pipeline.joblib
│   └── heart_failure_svm_notebook.joblib  # Created by notebook save cell
├── NoteBook/
│   └── heart_failure_prediction.ipynb
├── RawData/
│   └── heart.csv
├── src/
│   ├── data_loader.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Install and run

Run commands from the project root (the folder containing `requirements.txt`).

Create and activate a virtual environment:

```bash
python -m venv .venv
```

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and launch the app:

```bash
pip install -r requirements.txt
streamlit run app/Home.py
```

Open the local URL printed by Streamlit in your browser.

## Run the notebook and save its model

1. Open `NoteBook/heart_failure_prediction.ipynb` in Jupyter or a compatible notebook environment.
2. Ensure `RawData/heart.csv` is available at the path expected by the notebook.
3. Run the notebook cells in order so the preprocessing and SVM fitting cells complete.
4. Run the final save cell.

The final cell saves the fitted notebook SVM, scaler, feature-column names, categorical-column names, and scaled numerical-column names to:

```text
models/heart_failure_svm_notebook.joblib
```

The save path depends on the notebook's current working directory. If the file is not created in the project folder, check the working directory and run the save cell from the project root.

## Model files

| File | Used for |
|---|---|
| `models/heart_failure_pipeline.joblib` | Streamlit app |
| `models/heart_failure_svm_notebook.joblib` | Notebook's saved SVM and preprocessing metadata |

A `.joblib` file contains serialized Python objects. Load it only from a trusted source and use compatible Python and library versions.

## App pages

- **Home:** project landing page.
- **Heart Disease Prediction:** enter the requested measurements and view the model's estimate.
- **Data Insights:** view the app's data-insights page.

## Troubleshooting

- **Model not found:** run Streamlit from the project root and verify `models/heart_failure_pipeline.joblib` exists.
- **Dataset not found:** verify `RawData/heart.csv` exists at the path expected by the notebook or app.
- **Notebook save fails:** run cells in order, confirm the fitted model and preprocessing variables exist, and check the notebook's working directory.
- **Dependency errors:** activate the virtual environment and install `requirements.txt`.

## Limitations

Model performance depends on the dataset and its coverage. Evaluation scores do not guarantee correct predictions for an individual. This project must not be used to diagnose, rule out, or treat heart disease.
