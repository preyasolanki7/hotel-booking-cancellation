import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Cancellation Risk", layout="wide")
st.title("🏨 Hotel Booking Cancellation Risk")

@st.cache_resource
def load_model():
    return joblib.load("models/xgb_pipeline.joblib")

model = load_model()
st.success("Model loaded — pipeline ready.")