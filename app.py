
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("house_price_model.pkl")
feature_names = joblib.load("feature_names.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="centered"
)

# Application title
st.title("🏡 House Price Prediction System")

st.write(
    "Enter your house details below "
    "to predict the estimated price."
)

st.divider()

# User inputs
st.subheader("Property Details")

area = st.number_input(
    "Area (Square Feet)",
    min_value=100,
    max_value=10000,
    value=1500
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

stories = st.number_input(
    "Number of Stories",
    min_value=1,
    max_value=5,
    value=2
)

parking = st.number_input(
    "Number of Parking Spaces",
    min_value=0,
    max_value=5,
    value=1
)

mainroad = st.selectbox(
    "Main Road Access",
    ["yes", "no"]
)

guestroom = st.selectbox(
    "Guest Room",
    ["yes", "no"]
)

basement = st.selectbox(
    "Basement",
    ["yes", "no"]
)

hotwaterheating = st.selectbox(
    "Hot Water Heating",
    ["yes", "no"]
)

airconditioning = st.selectbox(
    "Air Conditioning",
    ["yes", "no"]
)

prefarea = st.selectbox(
    "Preferred Area",
    ["yes", "no"]
)

furnishingstatus = st.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)

# Prediction button
if st.button("Predict House Price", type="primary"):

    # Create input dataframe
    input_data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }])

    # Encode categorical features
    input_data = pd.get_dummies(
        input_data,
        drop_first=True,
        dtype=int
    )

    # Match training columns
    input_data = input_data.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Predict
    prediction = model.predict(input_data)

    # Display result
    st.success("Prediction Completed!")

    st.subheader("Estimated House Price")

    st.metric(
        label="Predicted Price",
        value=f"{prediction[0]:,.2f}"
    )

    st.info(
        "This is an estimated price generated "
        "by the Machine Learning model."
    )
