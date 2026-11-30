import streamlit as st

st.set_page_config(page_title="Heart Failure Prediction", page_icon="❤️", layout="wide")
st.title("❤️ Heart Failure Prediction")
st.write("A machine-learning application that estimates the likelihood of heart disease from selected clinical measurements.")
st.divider()
st.header("Project Overview")
st.write("The project explores the Heart Failure / Heart Disease dataset, performs exploratory data analysis, compares classification models, and provides an interactive prediction interface.")
st.warning("This application is for educational purposes only. It is not a medical diagnosis or a substitute for professional medical advice.")
st.header("Application Features")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Heart Disease Prediction")
    st.write("Enter patient measurements and view the model prediction and estimated class probabilities.")
with col2:
    st.subheader("Data Insights")
    st.write("Explore dataset overview, target distribution, and feature patterns.")
st.divider()
st.header("Machine Learning Workflow")
st.markdown("1. Data understanding and exploratory analysis\n2. Cleaning and encoding\n3. Train/test split and scaling\n4. Classification model comparison\n5. SVM-based prediction application")
st.caption("Heart Failure Prediction | Machine Learning Classification Project")
