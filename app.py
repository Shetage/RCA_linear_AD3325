import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered",
)

@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")

model = load_model()

st.title("🏠 House Price Prediction")
st.write("Enter the property details below to estimate the house price.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area (sq ft)", min_value=500, max_value=20000, value=5000, step=100)
        bedrooms = st.selectbox("Bedrooms", options=[1, 2, 3, 4, 5, 6], index=2)
        bathrooms = st.selectbox("Bathrooms", options=[1, 2, 3, 4], index=0)
        stories = st.selectbox("Stories", options=[1, 2, 3, 4], index=1)
        parking = st.selectbox("Parking Spaces", options=[0, 1, 2, 3], index=1)
        furnishing = st.selectbox(
            "Furnishing Status",
            options=["furnished", "semi-furnished", "unfurnished"],
            index=1,
        )

    with col2:
        mainroad = st.selectbox("Main Road Access", options=["yes", "no"], index=0)
        guestroom = st.selectbox("Guest Room", options=["no", "yes"], index=0)
        basement = st.selectbox("Basement", options=["no", "yes"], index=0)
        hotwaterheating = st.selectbox("Hot Water Heating", options=["no", "yes"], index=0)
        airconditioning = st.selectbox("Air Conditioning", options=["no", "yes"], index=0)
        prefarea = st.selectbox("Preferred Area", options=["no", "yes"], index=0)

    submitted = st.form_submit_button("Predict Price")

if submitted:
    binary_map = {"yes": 1, "no": 0}
    furnishing_map = {"furnished": 2, "semi-furnished": 1, "unfurnished": 0}

    input_data = pd.DataFrame(
        [
            {
                "area": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "stories": stories,
                "mainroad": binary_map[mainroad],
                "guestroom": binary_map[guestroom],
                "basement": binary_map[basement],
                "hotwaterheating": binary_map[hotwaterheating],
                "airconditioning": binary_map[airconditioning],
                "parking": parking,
                "prefarea": binary_map[prefarea],
                "furnishingstatus": furnishing_map[furnishing],
            }
        ]
    )

    prediction = model.predict(input_data)[0]
    predicted_price = max(0, prediction)

    st.success(f"Estimated House Price: **₹ {predicted_price:,.2f}**")
