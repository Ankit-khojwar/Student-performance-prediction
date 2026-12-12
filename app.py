
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Loading the trained model
model = joblib.load(
    Path(__file__).with_name("student_performance_model.pkl")
)

# Application title
st.title("Student Performance Predictor")
st.subheader("Early Academic Risk Detection System")

st.write("Enter student details to predict final marks.")

# Input fields
g1 = st.slider("First Examination Marks (G1)", 0, 20, 10)

study_options = {
    "Less than 2 hours": 1,
    "2 to 5 hours": 2,
    "5 to 10 hours": 3,
    "More than 10 hours": 4
}

studytime = st.selectbox(
    "Weekly Study Time", list(study_options.keys())
)

failures = st.selectbox(
    "Previous Academic Failures", [0, 1, 2, 3]
)

travel_options = {
    "Less than 15 minutes": 1,
    "15 to 30 minutes": 2,
    "30 to 60 minutes": 3,
    "More than 60 minutes": 4
}

traveltime = st.selectbox(
    "School Travel Time", list(travel_options.keys())
)

# Prediction
if st.button("Predict Student Performance"):

    input_data = pd.DataFrame({
        "G1": [g1],
        "studytime": [study_options[studytime]],
        "failures": [failures],
        "traveltime": [travel_options[traveltime]]
    })

    prediction = model.predict(input_data)[0]

    display_marks = max(0, min(20, prediction))

    st.metric(
        "Estimated Final Marks",
        f"{display_marks:.2f} / 20"
    )

    # Academic risk detection
    if prediction < 10:
        st.warning("At Academic Risk")
        st.write("Additional academic support is recommended.")

    else:
        st.success("Not Flagged as At Risk")
        st.write("Continue regular study and practice.")

    st.caption("This is an estimated result, not a guaranteed academic outcome.")

st.divider()
st.caption("BCA Final Year Project | Machine Learning")
