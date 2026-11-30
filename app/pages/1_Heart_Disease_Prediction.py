import sys
from pathlib import Path
import pandas as pd
import streamlit as st
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.predict import load_model_bundle, predict_heart_disease
from src.data_loader import load_data

st.set_page_config(page_title="Heart Disease Prediction", page_icon="🔮", layout="wide")
@st.cache_resource
def get_bundle():
    return load_model_bundle()
@st.cache_data
def get_data():
    return load_data()
bundle=get_bundle(); df=get_data()
st.title("🔮 Heart Disease Prediction")
st.write("Enter the requested values to receive a model estimate.")
st.warning("This result is not a diagnosis. Consult a qualified healthcare professional for medical decisions.")
st.divider()
with st.form("heart_disease_form"):
    st.header("Patient Measurements")
    c1,c2,c3=st.columns(3)
    with c1:
        age=st.number_input("Age (years)", min_value=1, max_value=120, value=int(df.Age.median()))
        sex=st.selectbox("Sex", sorted(df.Sex.unique()))
        chest=st.selectbox("Chest Pain Type", sorted(df.ChestPainType.unique()))
        resting_bp=st.number_input("Resting Blood Pressure (mmHg)", min_value=1, max_value=300, value=int(df.loc[df.RestingBP>0,'RestingBP'].median()))
    with c2:
        cholesterol=st.number_input("Cholesterol (mg/dl)", min_value=1, max_value=1000, value=int(df.loc[df.Cholesterol>0,'Cholesterol'].median()))
        fasting=st.selectbox("Fasting Blood Sugar ≥ 120 mg/dl", [0,1], format_func=lambda x: "Yes" if x else "No")
        ecg=st.selectbox("Resting ECG", sorted(df.RestingECG.unique()))
        max_hr=st.number_input("Maximum Heart Rate (bpm)", min_value=1, max_value=250, value=int(df.MaxHR.median()))
    with c3:
        angina=st.selectbox("Exercise-Induced Angina", sorted(df.ExerciseAngina.unique()))
        oldpeak=st.number_input("Oldpeak", min_value=0.0, max_value=10.0, value=float(df.loc[df.Oldpeak>=0,'Oldpeak'].median()), step=0.1)
        slope=st.selectbox("ST Slope", sorted(df.ST_Slope.unique()))
    submitted=st.form_submit_button("Predict", use_container_width=True)
if submitted:
    row=pd.DataFrame([{"Age":age,"Sex":sex,"ChestPainType":chest,"RestingBP":resting_bp,"Cholesterol":cholesterol,"FastingBS":fasting,"RestingECG":ecg,"MaxHR":max_hr,"ExerciseAngina":angina,"Oldpeak":oldpeak,"ST_Slope":slope}])
    prediction,probs,classes=predict_heart_disease(row,bundle)
    positive_prob=float(probs[0][list(classes).index(1)]) if 1 in classes else float(probs[0][-1])
    st.divider(); st.header("Prediction Result")
    if int(prediction[0])==1: st.error("Model Prediction: Heart Disease")
    else: st.success("Model Prediction: No Heart Disease")
    st.metric("Estimated Heart Disease Probability",f"{positive_prob:.1%}")
    st.progress(min(max(positive_prob,0.0),1.0))
    st.caption("Probability reflects the model output, not an individual's clinically validated risk.")
