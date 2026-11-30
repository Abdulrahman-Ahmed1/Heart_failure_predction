
import streamlit as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_data

st.set_page_config(
    page_title="HeartCare AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4F7FB;
}

[data-testid="stSidebar"] {
    background: #10243A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #10243A, #176B75);
    padding: 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #D4E8ED;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 23px;
    border-radius: 16px;
    border: 1px solid #E7EDF3;
    box-shadow: 0 4px 15px rgba(16,36,58,0.04);
}

.metric-title {
    color: #718096;
    font-size: 14px;
}

.metric-value {
    color: #10243A;
    font-size: 29px;
    font-weight: 800;
}

.section-title {
    color: #10243A;
    font-size: 23px;
    font-weight: 700;
    margin-top: 25px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border-left: 5px solid #20A69A;
    min-height: 140px;
}

.stButton>button {
    background: #167E83;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: 600;
}

.stButton>button:hover {
    background: #10243A;
    color: white;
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
    st.caption("Machine Learning Project")
    st.divider()

    st.markdown("### Navigation")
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

    st.divider()
    st.caption("HeartCare AI | 2026")

# ---------------- HERO ----------------
st.markdown("""
<div class="hero">
    <h1>❤️ Heart Failure Prediction</h1>
    <p>
        Intelligent Machine Learning System for Heart Disease Prediction
        and Data Analysis.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- METRICS ----------------
total = len(df)
cases = int(df["HeartDisease"].sum())
healthy = total - cases
rate = df["HeartDisease"].mean() * 100

c1, c2, c3, c4 = st.columns(4)

metrics = [
    ("Total Records", f"{total:,}", "📁"),
    ("Heart Disease Cases", f"{cases:,}", "❤️"),
    ("No Heart Disease", f"{healthy:,}", "💚"),
    ("Positive Cases", f"{rate:.1f}%", "📈")
]

for col, (title, value, emoji) in zip(
    [c1, c2, c3, c4], metrics
):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">{emoji} {title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

# ---------------- PROJECT OVERVIEW ----------------
st.markdown(
    '<div class="section-title">Project Overview</div>',
    unsafe_allow_html=True
)

st.write("""
HeartCare AI is a Machine Learning classification project that
analyzes clinical measurements and predicts whether a patient
belongs to the heart disease or no heart disease class.

The project includes data exploration, preprocessing,
model comparison, evaluation, and an interactive prediction system.
""")

# ---------------- FEATURES ----------------
st.markdown(
    '<div class="section-title">Application Features</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🫀 Prediction</h3>
        <p>Enter clinical measurements and receive a prediction
        from the trained SVM model.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>📊 Data Analysis</h3>
        <p>Explore dataset distributions, patient characteristics,
        and target relationships.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>🤖 Model Evaluation</h3>
        <p>Review the performance of seven classification
        algorithms using evaluation metrics.</p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- TARGET DISTRIBUTION ----------------
st.markdown(
    '<div class="section-title">Dataset Target Distribution</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.4, 1])

with left:
    target = df["HeartDisease"].value_counts().sort_index()
    target.index = ["No Heart Disease", "Heart Disease"]

    st.bar_chart(target, color="#20A69A")

with right:
    st.markdown("### Dataset Summary")
    st.write(f"**Features:** {df.shape[1] - 1}")
    st.write(f"**Target:** HeartDisease")
    st.write(f"**Age Range:** {df['Age'].min()} – {df['Age'].max()}")
    st.write(f"**Average Age:** {df['Age'].mean():.1f} years")

# ---------------- WORKFLOW ----------------
st.markdown(
    '<div class="section-title">Machine Learning Workflow</div>',
    unsafe_allow_html=True
)

steps = [
    "01 — Data Collection",
    "02 — Exploratory Data Analysis",
    "03 — Data Cleaning & Preprocessing",
    "04 — Model Training",
    "05 — Model Evaluation",
    "06 — Prediction Application"
]

st.markdown(" → ".join(steps))

st.divider()

st.warning(
    "Educational project only. Model predictions are not medical "
    "diagnoses and must not be used for clinical decisions."
)

st.caption("HeartCare AI | Machine Learning Classification Project")
