import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json

# -------------------------------------------------
# Load Model, Scaler & Feature Columns
# -------------------------------------------------
model = pickle.load(open("RF_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Crop Price Prediction",
    page_icon="🌾",
    layout="wide"
)

# -------------------------------------------------
# Green Farmer Theme (NO IMAGE)
# -------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #e8f5e9, #c8e6c9);
}
.title-text {
    font-size: 42px;
    font-weight: bold;
    color: #1b5e20;
}
.subtitle-text {
    font-size: 18px;
    color: #2e7d32;
}
.card {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
}
.result-box {
    background-color: #2e7d32;
    color: white;
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    font-size: 26px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Header
# -------------------------------------------------
st.markdown('<div class="title-text">🌾 Crop Price Prediction System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle-text">'
    'AI-based system to predict crop prices and help farmers make better decisions.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# -------------------------------------------------
# Dropdown Mappings
# (Make sure these match your training label encoding)
# -------------------------------------------------
crop_map = {
    "Rice": 0,
    "Wheat": 1,
    "Maize": 2,
    "Cotton": 3,
    "Sugarcane": 4
}

state_map = {
    "Andhra Pradesh": 0,
    "Telangana": 1,
    "Tamil Nadu": 2,
    "Karnataka": 3,
    "Maharashtra": 4
}

market_map = {
    "Local Market": 0,
    "APMC": 1,
    "Wholesale": 2
}

# -------------------------------------------------
# Input Section
# -------------------------------------------------
st.subheader("📌 Enter Crop Details")

input_data = {}

with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)

    for col in feature_columns:

        if col.lower() == "year":
            input_data[col] = st.number_input(
                "📅 Select Year",
                min_value=2000,
                max_value=2050,
                value=2024
            )

        elif col.lower() == "month":
            input_data[col] = st.selectbox(
                "📆 Select Month",
                list(range(1, 13))
            )

        elif col.lower() in ["commodity_name", "commodity", "crop"]:
            crop = st.selectbox("🌱 Select Crop", list(crop_map.keys()))
            input_data[col] = crop_map[crop]

        elif col.lower() == "state":
            state = st.selectbox("📍 Select State", list(state_map.keys()))
            input_data[col] = state_map[state]

        elif col.lower() == "market":
            market = st.selectbox("🏪 Select Market", list(market_map.keys()))
            input_data[col] = market_map[market]

        elif "min_price" in col.lower():
            input_data[col] = st.number_input("💰 Minimum Price", value=1000.0)

        elif "max_price" in col.lower():
            input_data[col] = st.number_input("💰 Maximum Price", value=1200.0)

        else:
            input_data[col] = st.number_input(
                f"🔢 {col}",
                value=1.0
            )

    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------
# Prediction Button
# -------------------------------------------------
st.markdown("###")

if st.button("🔮 Predict Crop Price", use_container_width=True):
    try:
        # Convert input to DataFrame
        input_df = pd.DataFrame([input_data])

        # Ensure correct column order
        input_df = input_df[feature_columns]

        # Scale input (use values to avoid feature-name mismatch)
        input_scaled = scaler.transform(input_df.values)

        # Prediction
        prediction = model.predict(input_scaled)

        # Display Result
        st.markdown(
            f"""
            <div class="result-box">
                🌾 Predicted Average Crop Price <br><br>
                ₹ {round(prediction[0], 2)}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.balloons()

    except Exception as e:
        st.error("⚠️ Prediction Error")
        st.write(e)

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.divider()
st.markdown(
    "👩‍💻 **Developed by Deepika | B.Tech Machine Learning Project**  \n"
    "🌱 *Helping Farmers with AI & Data Science*"
)
