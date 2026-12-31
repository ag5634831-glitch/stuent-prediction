import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(page_title="Student Stress Analyzer", page_icon="🎓", layout="wide")

st.title("🎓 Student Lifestyle & Stress Analyzer")
st.caption("Explore student lifestyle data and estimate stress level with a trained machine-learning model.")

DATA_PATH = Path("student-lifestyle-and-stress-dataset.csv")
MODEL_PATH = Path("student_stress_model.pkl")
SCALER_PATH = Path("scaler.pkl")

FEATURES = [
    "Student_Type",
    "Sleep_Hours",
    "Study_Hours",
    "Social_Media_Hours",
    "Attendance",
    "Exam_Pressure",
    "Family_Support",
]
TARGET = "Stress_Level"

# Sidebar: data source
st.sidebar.header("Data")
uploaded_file = st.sidebar.file_uploader("Upload your student dataset (CSV)", type=["csv"])
data = None

try:
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    elif DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
except Exception as exc:
    st.sidebar.error(f"Could not read dataset: {exc}")

if data is not None:
    data.columns = data.columns.str.strip()
    st.sidebar.success(f"Dataset loaded: {len(data):,} rows")

tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🔎 Explore Data", "🤖 Stress Prediction"])

with tab1:
    st.subheader("Dataset Overview")
    if data is None:
        st.info("Upload a CSV in the sidebar or place student-lifestyle-and-stress-dataset.csv beside app.py to see the dashboard.")
    else:
        missing_target = TARGET not in data.columns
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Students", f"{len(data):,}")
        c2.metric("Total Features", data.shape[1] - (1 if TARGET in data.columns else 0))
        c3.metric("Missing Values", int(data.isna().sum().sum()))

        if TARGET in data.columns:
            st.markdown("#### Stress Level Distribution")
            counts = data[TARGET].value_counts(dropna=False).sort_index()
            st.bar_chart(counts)
        numeric = data.select_dtypes(include=np.number)
        if not numeric.empty:
            st.markdown("#### Numeric Feature Correlation")
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
            st.pyplot(fig)
            plt.close(fig)

with tab2:
    st.subheader("Explore the Dataset")
    if data is None:
        st.warning("Please upload the dataset CSV from the sidebar.")
    else:
        st.write("Preview")
        st.dataframe(data.head(100), use_container_width=True)
        st.write("Summary statistics")
        st.dataframe(data.describe(include="all").T, use_container_width=True)
        col = st.selectbox("Choose a column to view its distribution", data.columns)
        if pd.api.types.is_numeric_dtype(data[col]):
            fig, ax = plt.subplots()
            sns.histplot(data[col].dropna(), kde=True, ax=ax)
            ax.set_title(f"Distribution of {col}")
            st.pyplot(fig)
            plt.close(fig)
        else:
            fig, ax = plt.subplots()
            data[col].fillna("Missing").value_counts().plot(kind="bar", ax=ax)
            ax.set_title(f"Counts for {col}")
            ax.tick_params(axis="x", rotation=45)
            st.pyplot(fig)
            plt.close(fig)

with tab3:
    st.subheader("Predict Student Stress Level")
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        st.warning("Model files are not found. Run the notebook's model-training and save steps first, so student_stress_model.pkl and scaler.pkl are created in this folder.")
    else:
        st.write("Enter the student's lifestyle and study details. The app uses the saved model and scaler from your notebook.")
        with st.form("prediction_form"):
            student_type = st.selectbox("Student Type", ["school", "college", "working_student"])
            sleep = st.slider("Sleep Hours per Day", 0.0, 24.0, 7.0, 0.5)
            study = st.slider("Study Hours per Day", 0.0, 24.0, 4.0, 0.5)
            social = st.slider("Social Media Hours per Day", 0.0, 24.0, 2.0, 0.5)
            attendance = st.slider("Attendance (%)", 0.0, 100.0, 80.0, 1.0)
            exam_pressure = st.slider("Exam Pressure (dataset scale)", 0.0, 10.0, 5.0, 0.5)
            family_support = st.slider("Family Support (dataset scale)", 0.0, 10.0, 5.0, 0.5)
            submitted = st.form_submit_button("Predict Stress Level")

        if submitted:
            try:
                model = joblib.load(MODEL_PATH)
                scaler = joblib.load(SCALER_PATH)
                student_type_code = {"school": 0, "college": 1, "working_student": 2}[student_type]
                new_student = pd.DataFrame([{
                    "Student_Type": student_type_code,
                    "Sleep_Hours": sleep,
                    "Study_Hours": study,
                    "Social_Media_Hours": social,
                    "Attendance": attendance,
                    "Exam_Pressure": exam_pressure,
                    "Family_Support": family_support,
                }], columns=FEATURES)
                scaled = scaler.transform(new_student)
                prediction = model.predict(scaled)[0]
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(scaled)[0]
                    st.write("Model probability scores:", probabilities)
                label_map = {0: "Low Stress", 1: "High Stress"}
                result = label_map.get(int(prediction), f"Predicted class: {prediction}")
                if int(prediction) == 1:
                    st.error(f"Prediction: {result}")
                else:
                    st.success(f"Prediction: {result}")
                st.caption("This is a machine-learning estimate, not a clinical assessment.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.info("Check that the model and scaler were saved from the same notebook features and encoding.")

st.sidebar.markdown("---")
st.sidebar.caption("Student Stress ML project • Streamlit")
