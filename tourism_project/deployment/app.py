
# ============================================================
# TOURISM PACKAGE PREDICTION - STREAMLIT DEPLOYMENT
# ============================================================

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ------------------------------------------------------------
# 1. Configure the Streamlit application
# ------------------------------------------------------------

st.set_page_config(
    page_title="Tourism Package Prediction",
    page_icon="✈️",
    layout="centered"
)

st.title("✈️ Tourism Package Prediction")
st.write(
    "Predict whether a customer is likely to purchase "
    "the Wellness Tourism Package."
)

# ------------------------------------------------------------
# 2. Load the trained machine learning pipeline
# ------------------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent /
    "best_tourism_model.pkl"
)

@st.cache_resource
def load_model():
    """Load and cache the trained prediction pipeline."""
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Trained model not found. Please run the "
        "GitHub Actions model training pipeline first."
    )
    st.stop()

# ------------------------------------------------------------
# 3. Collect customer information
# ------------------------------------------------------------

st.subheader("Customer Information")

with st.form("customer_input_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=61,
            value=30
        )

        city_tier = st.selectbox(
            "City Tier",
            [1, 2, 3]
        )

        occupation = st.selectbox(
            "Occupation",
            [
                "Salaried",
                "Small Business",
                "Large Business",
                "Freelancer"
            ]
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        marital_status = st.selectbox(
            "Marital Status",
            ["Single", "Married", "Divorced"]
        )

        designation = st.selectbox(
            "Designation",
            [
                "Executive",
                "Manager",
                "Senior Manager",
                "AVP",
                "VP"
            ]
        )

    with col2:
        visitors = st.number_input(
            "Number of Persons Visiting",
            min_value=1,
            max_value=5,
            value=2
        )

        property_star = st.selectbox(
            "Preferred Property Star",
            [3, 4, 5]
        )

        trips = st.number_input(
            "Number of Trips",
            min_value=1,
            max_value=22,
            value=3
        )

        passport = st.selectbox(
            "Has Passport?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        own_car = st.selectbox(
            "Owns a Car?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        children = st.number_input(
            "Number of Children Visiting",
            min_value=0,
            max_value=3,
            value=0
        )

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=1000,
            max_value=98678,
            value=25000
        )

    # Submit customer details for prediction
    submitted = st.form_submit_button(
        "Predict Purchase Likelihood"
    )

# ------------------------------------------------------------
# 4. Generate the prediction
# ------------------------------------------------------------

if submitted:

    # Create the input DataFrame using the exact
    # feature names and structure used during training.
    customer_data = pd.DataFrame([{
        "Age": age,
        "CityTier": city_tier,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": visitors,
        "PreferredPropertyStar": property_star,
        "MaritalStatus": marital_status,
        "NumberOfTrips": trips,
        "Passport": passport,
        "OwnCar": own_car,
        "NumberOfChildrenVisiting": children,
        "Designation": designation,
        "MonthlyIncome": monthly_income
    }])

    # Generate the predicted class
    prediction = model.predict(customer_data)[0]

    # Generate the predicted probability for class 1
    probability = model.predict_proba(customer_data)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Purchase Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.success(
            "The customer is predicted to purchase "
            "the Wellness Tourism Package."
        )
    else:
        st.info(
            "The customer is predicted not to purchase "
            "the Wellness Tourism Package."
        )

    st.caption(
        "Prediction generated using the trained "
        "machine learning pipeline."
    )
