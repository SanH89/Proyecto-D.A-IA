import streamlit as st
import numpy as np
import joblib
import os

# Define the path to the model relative to the app.py location
model_path = 'best_knn_model.joblib'

# Check if the model file exists
if not os.path.exists(model_path):
    st.error(f"Model file not found at: {model_path}")
    st.stop()

# Load the model
try:
    model = joblib.load(model_path);
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Define the species mapping
species_map = {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}

# --- Streamlit UI Design ---
st.set_page_config(
    page_title="🌺 Iris Species Predictor",
    page_icon="🌸",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a touch of elegance (simple changes)
st.markdown("""
    <style>
    .main {
        background-color: rgba(255, 255, 255, 0.85); /* Slightly transparent white for content */
        padding: 20px;
        border-radius: 10px;
    }
    .stButton>button {
        background-color: #4CAF50; /* Green button */
        color: white;
        padding: 10px 24px;
        border-radius: 8px;
        border: none;
        font-size: 16px;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049; /* Darker green on hover */
    }
    .stSlider>div>div>div>div {
        background-color: #90EE90; /* Light green for slider track */
    }
    .stSlider>div>div>div>div>div {
        background-color: #2E8B57; /* Sea green for slider thumb */
    }
    .stSuccess {
        background-color: #e6ffe6; /* Very light green for success background */
        color: #006400; /* Dark green for success text */
        border-left: 5px solid #4CAF50;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
    """, unsafe_allow_html=True)


st.title("🌸 Iris Species Prediction App")
st.markdown("--- ") # Visual separator

st.write("✨ **Bienvenido al Predictor de Especies de Iris.**")
st.write("Ajusta los valores de las características de la flor para obtener una predicción instantánea de su especie. ¡Vamos a descubrirlo!")

# Input fields for features with enhanced descriptions
st.subheader("📏 Ingresa las Medidas de la Flor:")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider('Longitud del Sépalo (cm)', 4.0, 8.0, 5.4, 0.1, help="Longitud de la hoja exterior de la flor.")
    sepal_width = st.slider('Ancho del Sépalo (cm)', 2.0, 4.5, 3.4, 0.1, help="Ancho de la hoja exterior de la flor.")
with col2:
    petal_length = st.slider('Longitud del Pétalo (cm)', 1.0, 7.0, 1.3, 0.1, help="Longitud de la hoja interior (pétalo) de la flor.")
    petal_width = st.slider('Ancho del Pétalo (cm)', 0.1, 2.5, 0.2, 0.1, help="Ancho de la hoja interior (pétalo) de la flor.")

st.markdown("--- ") # Another separator

# Make prediction when button is clicked
if st.button('🔮 Predecir Especie'):
    # Prepare the input features as a numpy array
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Make prediction
    prediction_numeric = model.predict(features)[0]
    predicted_species = species_map.get(prediction_numeric, "Desconocida")

    st.success(f"🎉 ¡La especie de Iris predicha es: **{predicted_species}**!")
    st.balloons() # A little celebration!

st.markdown("--- ")
st.caption("🛠️ Esta aplicación utiliza un modelo K-Nearest Neighbors (KNN) pre-entrenado para clasificar las flores de Iris. Desarrollado con 💖 y Streamlit.")
