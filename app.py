import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load Model
model = joblib.load('iris_model.pkl')

# Judul
st.title("🌸 Prediksi Spesies Bunga Iris")
st.write("Masukkan ukuran bunga di bawah ini untuk memprediksi spesiesnya.")

# Input User (Slider)
sepal_length = st.slider('Panjang Sepal (cm)', 4.0, 8.0, 5.0)
sepal_width = st.slider('Lebar Sepal (cm)', 2.0, 4.5, 3.0)
petal_length = st.slider('Panjang Petal (cm)', 1.0, 7.0, 1.5)
petal_width = st.slider('Lebar Petal (cm)', 0.1, 2.5, 0.2)

# Tombol Prediksi
if st.button('Prediksi'):
    # Buat data input
    input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
    
    # Prediksi
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)
    
    # Mapping hasil (0,1,2) ke nama bunga
    species_names = ['Setosa', 'Versicolor', 'Virginica']
    hasil_bunga = species_names[prediction[0]]
    
    # Tampilkan Hasil
    st.success(f"Hasil Prediksi: Bunga Iris **{hasil_bunga}**")
    st.write(f"Confidence: {np.max(prediction_proba)*100:.2f}%")