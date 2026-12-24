import joblib
import pandas as pd
import streamlit as st

st.title("Will it rain tomorrow in Islamabad?")
model = joblib.load("model.joblib")

values = {
    "month": st.slider("Month", 1, 12, 7),
    "tmin": st.slider("Minimum temperature (°C)", -5.0, 35.0, 16.0),
    "tmax": st.slider("Maximum temperature (°C)", 5.0, 45.0, 28.0),
    "tavg": st.slider("Average temperature (°C)", 0.0, 40.0, 22.0),
    "prcp": st.number_input("Rain today (mm)", 0.0, 210.0, 0.0),
    "wspd": st.slider("Wind speed", 0.0, 45.0, 11.0),
    "humidity": st.slider("Humidity (%)", 0, 100, 60),
    "pressure": st.slider("Pressure (hPa)", 985.0, 1035.0, 1009.0),
    "dew_point": st.slider("Dew point (°C)", -10.0, 30.0, 13.0),
    "cloud_cover": st.slider("Cloud cover (%)", 0, 100, 30),
}

if st.button("Predict"):
    score = model.predict_proba(pd.DataFrame([values]))[0, 1]
    st.metric("Model's rain score", f"{score:.2f}")
    if score >= 0.5:
        st.warning("Rain likely tomorrow")
    else:
        st.success("Rain unlikely tomorrow")

st.caption("Student project trained on past data. Not an official forecast.")
