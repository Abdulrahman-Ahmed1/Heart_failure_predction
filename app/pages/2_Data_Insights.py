import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
from src.data_loader import load_data
st.set_page_config(page_title="Data Insights",page_icon="📊",layout="wide")
@st.cache_data
def get_data(): return load_data()
df=get_data()
st.title("📊 Heart Disease Data Insights")
st.write("Explore the dataset and its main distributions.")
st.divider()
col1,col2,col3=st.columns(3)
col1.metric("Total Records",f"{len(df):,}")
col2.metric("Heart Disease Cases",f"{int(df.HeartDisease.sum()):,}")
col3.metric("Heart Disease Rate",f"{df.HeartDisease.mean():.1%}")
st.header("Target Distribution")
st.bar_chart(df.HeartDisease.value_counts().sort_index().rename(index={0:"No Heart Disease",1:"Heart Disease"}))
st.header("Heart Disease by Sex")
st.bar_chart(pd.crosstab(df.Sex,df.HeartDisease))
st.header("Heart Disease by Chest Pain Type")
st.bar_chart(pd.crosstab(df.ChestPainType,df.HeartDisease))
st.header("Age Distribution")
st.histogram_chart(df.Age)
st.header("Average Maximum Heart Rate by Target")
st.bar_chart(df.groupby("HeartDisease")["MaxHR"].mean())
st.caption("Charts are descriptive and do not establish medical causation.")
