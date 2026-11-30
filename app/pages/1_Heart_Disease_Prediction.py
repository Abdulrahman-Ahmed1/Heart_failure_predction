
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.predict import load_model_bundle, predict_heart_disease
from src.data_loader import load_data

st.set_page_config(
    page_title="Heart Prediction",
    page_icon="🫀",
    layout="wide"
)

# ---------------- CSS ----------------
st.markdown("""
<style>
.stApp {background-color:#F4F7FB;}

[data-testid="stSidebar"] {
    background:#10243A;
}
[data-testid="stSidebar"] * {
    color:white !important;
}

.main-title {
    background:linear-gradient(120deg,#10243A,#176B75);
    padding:30px;
    border-radius:18px;
    color:white;
    margin-bottom:25px;
}
.main-title h1 {color:white;font-size:32px;}
.main-title p {color:#D4E8ED;}

div[data-testid="stForm"] {
    background:white;
    padding:25px;
    border-radius:18px;
    border:1px solid #E5ECF2;
}

.result-card {
    background:white;
    padding:25px;
    border-radius:18px;
    border:1px solid #E5ECF2;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_bundle():
    return load_model_bundle()


@st.cache_data
def get_data():
    return load_data()


bundle = get_bundle()
df = get_data()

with st.sidebar:
    st.markdown("# ❤️ HeartCare AI")
    st.divider()
    st.page_link("App.py", label="Home Dashboard", icon="🏠")
    st.page_link(
        "pages/1_Heart_Disease_Prediction.py",
        label="Heart Prediction",
        icon="🫀"
    )
    st.page_link(
        "pages/2_Data_Insights.py",
        label="Data Insights",
        icon="📊"
    )

st.markdown("""
<div class="main-title">
    <h1>🫀 Heart Disease Prediction</h1>
    <p>Enter patient measurements to generate a machine learning prediction.</p>
</div>
""", unsafe_allow_html=True)

st.info(
    "This application is an educational machine learning demonstration, "
    "not a medical diagnosis."
)

# Safe defaults from the dataset
valid_bp = df.loc[df.RestingBP > 0, "RestingBP"]
valid_chol = df.loc[df.Cholesterol > 0, "Cholesterol"]
valid_oldpeak = df.loc[df.Oldpeak >= 0, "Oldpeak"]

st.markdown("### Patient Clinical Information")

with st.form("prediction_form"):

    st.markdown("#### 👤 Personal Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input(
            "Age (years)", 1, 120,
            int(df.Age.median())
        )

    with c2:
        sex = st.selectbox(
            "Sex", sorted(df.Sex.unique())
        )

    with c3:
        fasting = st.selectbox(
            "Fasting Blood Sugar ≥ 120 mg/dl",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    st.divider()
    st.markdown("#### 🩺 Clinical Measurements")

    c1, c2, c3 = st.columns(3)

    with c1:
        resting_bp = st.number_input(
            "Resting Blood Pressure (mmHg)",
            min_value=1,
            max_value=300,
            value=int(valid_bp.median())
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dl)",
            min_value=1,
            max_value=1000,
            value=int(valid_chol.median())
        )

    with c2:
        max_hr = st.number_input(
            "Maximum Heart Rate (bpm)",
            min_value=1,
            max_value=250,
            value=int(df.MaxHR.median())
        )

        oldpeak = st.number_input(
            "Oldpeak",
            min_value=-5.0,
            max_value=10.0,
            value=float(valid_oldpeak.median()),
            step=0.1
        )

    with c3:
        chest = st.selectbox(
            "Chest Pain Type",
            sorted(df.ChestPainType.unique())
        )

        ecg = st.selectbox(
            "Resting ECG",
            sorted(df.RestingECG.unique())
        )

    st.divider()
    st.markdown("#### ❤️ Exercise Information")

    c1, c2 = st.columns(2)

    with c1:
        angina = st.selectbox(
            "Exercise-Induced Angina",
            sorted(df.ExerciseAngina.unique())
        )

    with c2:
        slope = st.selectbox(
            "ST Slope",
            sorted(df.ST_Slope.unique())
        )

    submitted = st.form_submit_button(
        "🔍 Generate Prediction",
        use_container_width=True
    )


if submitted:

    patient = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting,
        "RestingECG": ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": angina,
        "Oldpeak": oldpeak,
        "ST_Slope": slope
    }])

    try:
        prediction, probabilities, classes = predict_heart_disease(
            patient, bundle
        )

        classes = list(classes)

        if 1 in classes:
            positive_prob = float(
                probabilities[0][classes.index(1)]
            )
        else:
            positive_prob = 0.0

        st.divider()
        st.markdown("## Prediction Result")

        if int(prediction[0]) == 1:

            st.error(
                "❤️ Model Prediction: Heart Disease"
            )

        else:

            st.success(
                "💚 Model Prediction: No Heart Disease"
            )

        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        st.metric(
            "Estimated Heart Disease Probability",
            f"{positive_prob:.1%}"
        )

        st.progress(
            min(max(positive_prob, 0.0), 1.0)
        )

        st.caption(
            "This is the probability estimated by the trained model, "
            "not a clinically validated personal risk score."
        )

        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("View Submitted Patient Data"):
            st.dataframe(patient, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()

st.caption(
    "HeartCare AI | Educational Machine Learning Project"
)
