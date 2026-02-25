import streamlit as st
import numpy as np
import pickle

# Load trained model
with open("house_model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="House Price Predictor")

st.title("🏠 California House Price Prediction")
st.write("Enter details below to predict house price")

st.markdown("---")

# User Inputs
MedInc = st.number_input("Median Income", min_value=0.0)
HouseAge = st.number_input("House Age", min_value=0.0)
AveRooms = st.number_input("Average Rooms", min_value=0.0)
AveBedrms = st.number_input("Average Bedrooms", min_value=0.0)
Population = st.number_input("Population", min_value=0.0)
AveOccup = st.number_input("Average Occupancy", min_value=0.0)
Latitude = st.number_input("Latitude")
Longitude = st.number_input("Longitude")

if st.button("Predict Price"):
    
    input_data = np.array([[MedInc, HouseAge, AveRooms,
                            AveBedrms, Population,
                            AveOccup, Latitude, Longitude]])
    
    prediction = model.predict(input_data)
    
    st.success(f"Predicted House Price: ${prediction[0]*100000:,.2f}")