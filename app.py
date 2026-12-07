
import streamlit as st
import pandas as pd
import joblib


model = joblib.load('customer_knn_model.pkl')

# Application title
st.title("Customer Spending Category Prediction")

st.write(
    "Predict the spending category of a customer "
    "using the KNN Machine Learning Algorithm."
)

# Customer input
income = st.number_input(
    "Annual Income (Lakhs)",
    min_value=1,
    max_value=200,
    value=40
)

score = st.number_input(
    "Spending Score (1-100)",
    min_value=1,
    max_value=100,
    value=50
)

# Prediction button
if st.button("Predict Category"):

    # Create input DataFrame
    input_data = pd.DataFrame({
        'Annual_Income': [income],
        'Spending_Score': [score]
    })

    # Make prediction
    prediction = model.predict(input_data)

    # Display result
    st.success(
        f"Predicted Spending Category: {prediction[0]}"
    )
