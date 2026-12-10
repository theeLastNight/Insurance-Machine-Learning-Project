from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "insurance_model.joblib"

model = joblib.load(MODEL_PATH)

# Page configuration
st.set_page_config(
    page_title="Insurance Cost Predictor",
    page_icon="🏥"
)

# Title
st.title("Insurance Cost Predictor")
st.write("Enter your information to predict insurance charges.")

# User inputs
age = st.number_input("Age", min_value=18, max_value=100, value=35)

sex = st.selectbox("Sex", ["male", "female"])

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=60.0,
    value=28.5
)

children = st.number_input(
    "Number of Children",
    min_value=0,
    max_value=10,
    value=2
)

smoker = st.selectbox("Smoker", ["yes", "no"])

region = st.selectbox(
    "Region",
    ["southeast", "southwest", "northeast", "northwest"]
)

# Prediction button
if st.button("Predict Insurance Cost"):

    new_person = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    prediction = model.predict(new_person)

    st.success(
        f"Predicted Insurance Charge: ${prediction[0]:,.2f}"
    )