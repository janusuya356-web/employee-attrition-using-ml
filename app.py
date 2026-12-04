
import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# 1. Load trained model
# -------------------------------

model_data = joblib.load("employee_attrition_model.pkl")

model = model_data["model"]
columns = list(model_data["columns"])
defaults = model_data["defaults"]

# -------------------------------
# 2. Streamlit page
# -------------------------------

st.title("Employee Attrition Prediction")
st.write("Predict whether an employee may leave the company.")

st.subheader("Enter Employee Details")

age = st.number_input("Age", 18, 65, 30)

income = st.number_input(
    "Monthly Income", 1000, 200000, 20000
)

years = st.number_input(
    "Years at Company", 0, 40, 3
)

satisfaction = st.selectbox(
    "Job Satisfaction", [1, 2, 3, 4]
)

overtime = st.selectbox(
    "OverTime", ["No", "Yes"]
)

gender = st.selectbox(
    "Gender", ["Female", "Male"]
)

# -------------------------------
# 3. Prediction
# -------------------------------

if st.button("Predict Attrition"):

    # Copy default feature values
    input_data = dict(defaults)

    # User input values
    updates = {
        "Age": age,
        "MonthlyIncome": income,
        "YearsAtCompany": years,
        "JobSatisfaction": satisfaction,
        "OverTime_Yes": 1 if overtime == "Yes" else 0,
        "Gender_Male": 1 if gender == "Male" else 0
    }

    # Check feature matching
    matched_features = []
    unmatched_features = []

    for feature, value in updates.items():

        if feature in input_data:
            input_data[feature] = value
            matched_features.append(feature)

        else:
            unmatched_features.append(feature)

    # Show matching information
    st.subheader("Feature Matching")

    st.write("Matched Features:", matched_features)
    st.write("Unmatched Features:", unmatched_features)

    if unmatched_features:
        st.error(
            "Some input features do not match the model columns. "
            "Please check the feature names."
        )
        st.write("Available Model Columns:", columns)
        st.stop()

    # Create input DataFrame
    input_df = pd.DataFrame([input_data])

    # Maintain training column order
    input_df = input_df[columns]

    # Show input data
    st.subheader("Input Data")
    st.dataframe(input_df)

    # Predict
    prediction = model.predict(input_df)[0]

    st.subheader("Prediction Details")
    st.write("Raw Prediction:", prediction)

    # Display result
    if prediction == 1:
        st.error("Employee may leave the company.")

    elif prediction == 0:
        st.success("Employee may stay in the company.")

    else:
        st.warning(f"Unexpected prediction value: {prediction}")
