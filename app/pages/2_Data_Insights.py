
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_data

st.set_page_config(
    page_title="Data Insights",
    page_icon="📊",
    layout="wide"
)

# ---------------- CSS ----------------
st.markdown("""
<style>
.stApp {background:#F4F7FB;}

[data-testid="stSidebar"] {
    background:#10243A;
}
[data-testid="stSidebar"] * {
    color:white !important;
}

.header {
    background:linear-gradient(120deg,#10243A,#176B75);
    padding:30px;
    border-radius:18px;
    color:white;
    margin-bottom:25px;
}

.header h1 {color:white;}
.header p {color:#D4E8ED;}

.card {
    background:white;
    padding:20px;
    border-radius:15px;
    border:1px solid #E5ECF2;
}

.small-title {
    color:#718096;
    font-size:14px;
}

.big-number {
    color:#10243A;
    font-size:28px;
    font-weight:800;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_data():
    return load_data()


df = get_data()

# ---------------- SIDEBAR ----------------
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

# ---------------- HEADER ----------------
st.markdown("""
<div class="header">
    <h1>📊 Data Analysis & Insights</h1>
    <p>Exploratory Data Analysis and Machine Learning Results</p>
</div>
""", unsafe_allow_html=True)

# ---------------- DATASET OVERVIEW ----------------
st.header("1. Dataset Overview")

total = len(df)
features = len(df.columns) - 1
cases = int(df.HeartDisease.sum())
healthy = total - cases

c1, c2, c3, c4 = st.columns(4)

items = [
    ("Total Records", f"{total:,}"),
    ("Features", features),
    ("Heart Disease Cases", f"{cases:,}"),
    ("No Heart Disease", f"{healthy:,}")
]

for col, (name, value) in zip([c1, c2, c3, c4], items):
    with col:
        st.markdown(f"""
        <div class="card">
            <div class="small-title">{name}</div>
            <div class="big-number">{value}</div>
        </div>
        """, unsafe_allow_html=True)

st.write("")
st.write("**Dataset columns:**")
st.code(", ".join(df.columns), language="text")

# ---------------- DATA QUALITY ----------------
st.header("2. Data Quality")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Missing Values",
    int(df.isnull().sum().sum())
)

c2.metric(
    "Duplicate Rows",
    int(df.duplicated().sum())
)

c3.metric(
    "Zero Resting BP",
    int((df.RestingBP == 0).sum())
)

st.info("""
The notebook found no missing values and no duplicate records.
It also identified invalid zero values in RestingBP and Cholesterol,
and negative values in Oldpeak.
""")

# ---------------- TARGET DISTRIBUTION ----------------
st.header("3. Target Distribution")

target = df["HeartDisease"].value_counts().sort_index()
target.index = ["No Heart Disease", "Heart Disease"]

col1, col2 = st.columns(2)

with col1:
    st.bar_chart(target, color="#20A69A")

with col2:
    st.markdown("### Target Summary")
    st.metric("Heart Disease", f"{cases:,}")
    st.metric("No Heart Disease", f"{healthy:,}")
    st.metric("Positive Class Rate", f"{df.HeartDisease.mean():.1%}")

# ---------------- FEATURE ANALYSIS ----------------
st.header("4. Exploratory Data Analysis")

tab1, tab2, tab3, tab4 = st.tabs([
    "Age",
    "Sex",
    "Chest Pain",
    "Clinical Features"
])

with tab1:
    st.subheader("Age Distribution")

    st.bar_chart(
        df["Age"].value_counts().sort_index(),
        color="#20A69A"
    )

    st.write(
        f"Average age: **{df.Age.mean():.1f} years**"
    )

    st.write(
        f"Age range: **{df.Age.min()} – {df.Age.max()} years**"
    )

with tab2:
    st.subheader("Heart Disease by Sex")

    sex_data = pd.crosstab(
        df["Sex"],
        df["HeartDisease"]
    )

    sex_data.columns = [
        "No Heart Disease",
        "Heart Disease"
    ]

    st.bar_chart(sex_data, color=["#8CA8C8", "#20A69A"])

    st.write("Sex distribution:")
    st.dataframe(
        df["Sex"].value_counts().rename("Count"),
        use_container_width=True
    )

with tab3:
    st.subheader("Chest Pain Type Analysis")

    pain_data = pd.crosstab(
        df["ChestPainType"],
        df["HeartDisease"]
    )

    pain_data.columns = [
        "No Heart Disease",
        "Heart Disease"
    ]

    st.bar_chart(pain_data, color=["#8CA8C8", "#20A69A"])

    st.write("Chest Pain Distribution:")
    st.dataframe(
        df["ChestPainType"].value_counts().rename("Count"),
        use_container_width=True
    )

with tab4:
    st.subheader("Clinical Measurements")

    feature = st.selectbox(
        "Select a feature",
        ["RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
    )

    st.bar_chart(
        df.groupby("HeartDisease")[feature].mean()
        .rename(index={
            0: "No Heart Disease",
            1: "Heart Disease"
        }),
        color="#20A69A"
    )

    st.write("Average values by target:")
    st.dataframe(
        df.groupby("HeartDisease")[feature]
        .mean()
        .rename(index={
            0: "No Heart Disease",
            1: "Heart Disease"
        }).to_frame("Average"),
        use_container_width=True
    )

# ---------------- MODEL COMPARISON ----------------
st.header("5. Machine Learning Model Comparison")

results = pd.DataFrame([
    {
        "Model": "SVM",
        "Accuracy": 0.8750,
        "Precision": 0.9009,
        "Recall": 0.8929,
        "F1-Score": 0.8969,
        "ROC-AUC": 0.9272
    },
    {
        "Model": "Random Forest",
        "Accuracy": 0.8696,
        "Precision": 0.9000,
        "Recall": 0.8839,
        "F1-Score": 0.8919,
        "ROC-AUC": 0.9304
    },
    {
        "Model": "Gradient Boosting",
        "Accuracy": 0.8478,
        "Precision": 0.8818,
        "Recall": 0.8661,
        "F1-Score": 0.8739,
        "ROC-AUC": 0.9196
    },
    {
        "Model": "Logistic Regression",
        "Accuracy": 0.8641,
        "Precision": 0.9143,
        "Recall": 0.8571,
        "F1-Score": 0.8848,
        "ROC-AUC": 0.9127
    },
    {
        "Model": "KNN",
        "Accuracy": 0.8370,
        "Precision": 0.8942,
        "Recall": 0.8304,
        "F1-Score": 0.8611,
        "ROC-AUC": 0.9036
    },
    {
        "Model": "XGBoost",
        "Accuracy": 0.8315,
        "Precision": 0.8932,
        "Recall": 0.8214,
        "F1-Score": 0.8558,
        "ROC-AUC": 0.9200
    },
    {
        "Model": "Decision Tree",
        "Accuracy": 0.7337,
        "Precision": 0.8119,
        "Recall": 0.7321,
        "F1-Score": 0.7700,
        "ROC-AUC": 0.7341
    }
])

results = results.sort_values(
    "Recall",
    ascending=False
).reset_index(drop=True)

st.dataframe(
    results.style.format({
        "Accuracy": "{:.2%}",
        "Precision": "{:.2%}",
        "Recall": "{:.2%}",
        "F1-Score": "{:.2%}",
        "ROC-AUC": "{:.2%}"
    }).highlight_max(
        subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        color="#C8F0E6"
    ),
    use_container_width=True,
    hide_index=True
)

st.subheader("Model Accuracy Comparison")

accuracy_chart = results.set_index("Model")[["Accuracy"]]
st.bar_chart(accuracy_chart, color="#20A69A")

st.subheader("Model Recall Comparison")

recall_chart = results.set_index("Model")[["Recall"]]
st.bar_chart(recall_chart, color="#176B75")

# ---------------- KEY FINDINGS ----------------
st.header("6. Key Findings")

c1, c2 = st.columns(2)

with c1:
    st.markdown("""
    <div class="card">
        <h3>📌 Dataset Insights</h3>
        <ul>
            <li>918 original records.</li>
            <li>11 input features.</li>
            <li>No missing values.</li>
            <li>No duplicate records.</li>
            <li>Heart disease is the majority target class.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="card">
        <h3>🤖 Model Insights</h3>
        <ul>
            <li>SVM achieved the highest Accuracy.</li>
            <li>SVM achieved the highest Recall.</li>
            <li>Random Forest achieved the highest ROC-AUC.</li>
            <li>Decision Tree had the lowest overall performance.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.divider()

st.warning(
    "All charts describe associations in the dataset. "
    "They do not prove medical causation or establish clinical risk."
)

st.caption("HeartCare AI | Notebook-based Data Analysis")
