import os
import pandas as pd
import streamlit as st
import joblib
from tensorflow import keras
from train import (train_and_save, preprocess, METHODS, REAL_DATA,
                   MODEL_PATH, SCALER_PATH)

st.set_page_config(page_title="Study Method Predictor", layout="wide")

# Make sure a model exists the first time the app runs
if not os.path.exists(MODEL_PATH):
    with st.spinner("Training the first model..."):
        train_and_save()


@st.cache_resource
def load_artifacts():
    return keras.models.load_model(MODEL_PATH), joblib.load(SCALER_PATH)


model, scaler = load_artifacts()

# Slider defaults live in session_state so the UI keeps the user's values
DEFAULTS = {"study_hours": 10.0, "sleep_hours": 7.0, "attendance": 80,
            "prev_gpa": 3.0, "distraction": 5}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

st.title("Study Method Predictor")

col1, col2 = st.columns(2)
with col1:
    st.slider("Study hours per week", 2.0, 30.0, key="study_hours")
    st.slider("Sleep hours per night", 4.0, 10.0, key="sleep_hours")
    st.slider("Attendance (%)", 50, 100, key="attendance")
with col2:
    st.slider("Previous GPA", 1.5, 4.0, step=0.01, key="prev_gpa")
    st.slider("Distraction level (0 = none, 10 = very high)", 0, 10, key="distraction")

student = {k: st.session_state[k] for k in DEFAULTS}

if st.button("Recommend a study method"):
    rows = pd.DataFrame([{**student, "method": m} for m in METHODS])
    rows["predicted_marks"] = model.predict(preprocess(rows, scaler), verbose=0).flatten().round(1)
    rows = rows.sort_values("predicted_marks", ascending=False)
    best = rows.iloc[0]
    st.success(f"Best method: {best['method'].replace('_', ' ').title()} "
               f"(predicted {best['predicted_marks']} marks)")
    st.dataframe(rows[["method", "predicted_marks"]], hide_index=True)

st.divider()
st.header("Help improve the model")
st.write("Tell us what you studied with and what you scored. Your entry is added "
         "to the training data and the model is retrained.")

with st.form("feedback_form"):
    method_used = st.selectbox("Study method you used", METHODS)
    actual_marks = st.number_input("Your actual marks", 0.0, 100.0, 60.0, step=0.5)
    submitted = st.form_submit_button("Save and retrain")

if submitted:
    new_row = {**student, "method": method_used, "marks": actual_marks}
    os.makedirs("data", exist_ok=True)
    header = not os.path.exists(REAL_DATA)
    pd.DataFrame([new_row]).to_csv(REAL_DATA, mode="a", header=header, index=False)

    with st.spinner("Retraining the model..."):
        metrics = train_and_save()
    st.cache_resource.clear()  # force the app to load the new model
    st.success(f"Saved. Model retrained on {metrics['rows']} rows "
               f"({metrics['real_rows']} from users). MAE: {metrics['mae']}, R²: {metrics['r2']}")
