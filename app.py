
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model and preprocessing tools
import os
import joblib
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="anaselremaly2006/Global-AutoValue-Model",
    filename="global_autovalue_model.pkl"
)

artifacts = joblib.load(model_path)

model = artifacts["model"]

numerical_imputer = artifacts["numerical_imputer"]
categorical_imputer = artifacts["categorical_imputer"]

onehot_encoder = artifacts["onehot_encoder"]
frequency_maps = artifacts["frequency_maps"]

scaler = artifacts["scaler"]

features = artifacts["features"]
numerical_features = artifacts["numerical_features"]
onehot_features = artifacts["onehot_features"]
frequency_features = artifacts["frequency_features"]

# Page Configuration
st.set_page_config(
    page_title="Global AutoValue",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Global AutoValue")
st.subheader("Used Car Price Prediction")
st.write("Predict the estimated market price of a used car in Euros.")


# Extract available categories from OneHotEncoder

categories = {}

for feature, values in zip(onehot_features, onehot_encoder.categories_):
    categories[feature] = sorted(
        [str(value) for value in values]
    )

# Display available categories


for feature, values in zip(onehot_features, onehot_encoder.categories_):
    print(f"\n{feature}:")
    print(values[:15])

st.write("Predict the estimated market price of a used car in Euros.")



st.divider()

st.header("🚘 Enter Car Details")

col1, col2 = st.columns(2)

with col1:
    make_options = [x for x in categories["make"] if x != "1.5"]

    make = st.selectbox("Car Brand", make_options)

    model_name = st.text_input(
        "Car Model",
        placeholder="e.g. Golf, Corolla, BMW 320"
    )

    version = st.text_input(
        "Car Version",
        placeholder="Enter car version"
    )

    mileage_km = st.number_input(
        "Mileage (KM)",
        min_value=0,
        value=50000,
        step=1000
    )

    registration_year = st.number_input(
        "First Registration Year",
        min_value=1990,
        max_value=2026,
        value=2020
    )

    power_hp = st.number_input(
        "Engine Power (HP)",
        min_value=1,
        value=150
    )

with col2:
    invalid_fuel_types = ["", "2", "3", "b", "d", "e", "l", "o"]

    fuel_options = [
    x for x in categories["fuel_type"]
    if x not in invalid_fuel_types
    ]

    fuel_type = st.selectbox("Fuel Type", fuel_options)

    transmission = st.selectbox(
        "Transmission",
        categories["transmission"]
    )

    body_type = st.selectbox(
        "Body Type",
        categories["body_type"]
    )

    color = st.selectbox(
        "Color",
        categories["color"]
    )

    seller_type = st.selectbox(
        "Seller Type",
        categories["seller_type"]
    )

    seller_country = st.selectbox(
        "Seller Country",
        categories["seller_country"]
    )



st.divider()


if st.button("Predict Car Price"):

    # 1. Create input data
    input_data = pd.DataFrame([{
        "make": make,
        "model": model_name,
        "version": version,
        "mileage_km": mileage_km,
        "first_registration_year": registration_year,
        "power_hp": power_hp,
        "fuel_type": fuel_type,
        "transmission": transmission,
        "body_type": body_type,
        "color": color,
        "seller_type": seller_type,
        "seller_country": seller_country
    }])



    # 2. Numerical imputation
    input_numerical = numerical_imputer.transform(
        input_data[numerical_features]
    )

    # 3. Categorical imputation
    unknown_features = ["color", "body_type"]

    most_frequent_features = [
        col for col in [
            "make", "model", "version", "fuel_type",
            "transmission", "body_type", "color",
            "seller_type", "seller_country"
        ]
        if col not in unknown_features
    ]

    input_data[most_frequent_features] = categorical_imputer.transform(
        input_data[most_frequent_features]
    )

    input_data["color"] = input_data["color"].fillna("Unknown")
    input_data["body_type"] = input_data["body_type"].fillna("Unknown")


    # 4. One-Hot Encoding
    input_encoded = onehot_encoder.transform(
        input_data[onehot_features]
    )

    st.write("Car Details:")
    st.dataframe(input_data)


    # 5. Frequency Encoding
    input_frequency = np.array([
        [
            frequency_maps["model"].get(input_data["model"].iloc[0], 0),
            frequency_maps["version"].get(input_data["version"].iloc[0], 0)
        ]
    ])




    # 6. Combine all features
    input_final = np.hstack([
        input_numerical,
        input_encoded,
        input_frequency
    ])

    # 7. Scaling
    input_scaled = scaler.transform(input_final)

    # 8. Prediction
    prediction = model.predict(input_scaled)[0]

    st.success(f"Estimated Car Price: €{prediction:,.2f}")






