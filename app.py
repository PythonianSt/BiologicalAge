import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------------------------------------
# Load trained model
# ---------------------------------------------

MODEL_PATH = r"C:\Users\kamth\NHANES\bio_age_model.pkl"

st.set_page_config(page_title="Biological Age Calculator", layout="wide")
st.title("🧬 NHANES-Based Biological Age Calculator")

st.write("""
This calculator uses your trained **NHANES 2021–2023 biological-age model**  
to estimate a patient's *biological age* from vitals and laboratory values.
""")

data = joblib.load(MODEL_PATH)
pipe = data["pipeline"]
FEATURES = data["features"]

st.sidebar.header("ℹ Model Info")
st.sidebar.write(f"**Features used:** {len(FEATURES)}")
st.sidebar.write(f"**MAE:** {data['metrics']['MAE']:.2f} years")
st.sidebar.write(f"**R²:** {data['metrics']['R2']:.3f}")


# ---------------------------------------------
# Helper: Build input row for model
# ---------------------------------------------

def build_input_row(values_dict):
    """
    Create a single-row DataFrame matching the model's training features.
    Missing features are filled with NaN automatically.
    """
    row = {f: np.nan for f in FEATURES}
    for key, value in values_dict.items():
        if key in row:
            row[key] = value
    return pd.DataFrame([row])


# ---------------------------------------------
# Patient Input Form
# ---------------------------------------------

st.markdown("## Patient Profile Input")

with st.form("patient_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        chronological_age = st.number_input("Chronological Age (years)", 18, 100, 50)
        riagendr = st.selectbox("Sex (RIAGENDR)", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
        ridreth = st.number_input("Ethnicity Code (RIDRETH1/3)", 1, 7, 3)

    with col2:
        # Body Measures
        bmxbmi = st.number_input("BMI (BMXBMI)", 10.0, 60.0, 25.0)
        bmxwaist = st.number_input("Waist Circumference (BMXWAIST)", 50.0, 180.0, 90.0)
        bmxwt = st.number_input("Weight (kg) (BMXWT)", 20.0, 200.0, 70.0)
        bmxht = st.number_input("Height (cm) (BMXHT)", 100.0, 210.0, 170.0)

    with col3:
        # Labs
        hba1c = st.number_input("HbA1c (LBXGH)", 3.0, 20.0, 5.5)
        creatinine = st.number_input("Creatinine (LBXSCR)", 0.2, 8.0, 1.0)
        chol = st.number_input("Total Cholesterol (LBXTC)", 80, 400, 180)
        hdl = st.number_input("HDL (LBDHDD)", 10, 120, 50)
        ldl = st.number_input("LDL (LBDLDL)", 20, 300, 110)
        trig = st.number_input("Triglycerides (LBXTR)", 20, 2000, 120)

    # Blood Pressure
    colbp1, colbp2 = st.columns(2)
    with colbp1:
        sbp = st.number_input("Systolic BP (BPXSY1)", 70, 240, 120)
    with colbp2:
        dbp = st.number_input("Diastolic BP (BPXDI1)", 40, 140, 80)

    submitted = st.form_submit_button("Calculate Biological Age")


# ---------------------------------------------
# Perform Prediction
# ---------------------------------------------

if submitted:
    input_data = {
        "RIAGENDR": riagendr,
        "RIDRETH1": ridreth,
        "RIDRETH3": ridreth,
        "BMXBMI": bmxbmi,
        "BMXWAIST": bmxwaist,
        "BMXWT": bmxwt,
        "BMXHT": bmxht,
        "LBXGH": hba1c,
        "LBXSCR": creatinine,
        "LBXTC": chol,
        "LBDHDD": hdl,
        "LBDLDL": ldl,
        "LBXTR": trig,
        "BPXSY1": sbp,
        "BPXDI1": dbp,
    }

    X_input = build_input_row(input_data)
    bio_age = float(pipe.predict(X_input)[0])
    delta = bio_age - chronological_age

    st.markdown("## 📊 Results")

    colA, colB, colC = st.columns(3)
    colA.metric("Chronological Age", f"{chronological_age:.1f} years")
    colB.metric("Biological Age", f"{bio_age:.1f} years")
    colC.metric("Δ Age (BA − CA)", f"{delta:+.1f} years")

    # Interpretation
    if delta > 5:
        st.error("🔴 **Accelerated aging (significant).**")
    elif delta > 2:
        st.warning("🟠 **Mild accelerated aging.**")
    elif delta > -2:
        st.info("🟢 **Age consistent with peers.**")
    else:
        st.success("🟢 **Younger biological age!**")

    st.caption("This is a research tool, not for clinical diagnosis.")
