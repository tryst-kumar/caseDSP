import streamlit as st
import pandas as pd
import joblib
from statistics import mode

# --- 1. Load the Models and Data ---
# @st.cache_resource ensures these only load once when the app starts, speeding up performance
@st.cache_resource
def load_artifacts():
    rf_model = joblib.load('random_forest_model.joblib')
    svm_model = joblib.load('svm_model.joblib')
    nb_model = joblib.load('naive_bayes_model.joblib')
    encoder = joblib.load('label_encoder.joblib')
    symptoms = joblib.load('symptoms_list.joblib')
    return rf_model, svm_model, nb_model, encoder, symptoms

# Load artifacts with basic error handling
try:
    rf_model, svm_model, nb_model, encoder, symptoms = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Missing file: {e}. Please ensure all 5 .joblib files are in your repository.")
    st.stop()
except Exception as e:
    st.error(f"An error occurred while loading the models: {e}")
    st.stop()

# --- 2. Streamlit UI ---
st.set_page_config(page_title="Disease Predictor", page_icon="🩺")
st.title("🩺 Disease Prediction System")
st.write("Select your symptoms from the dropdown below to predict the potential disease.")

# Using a multiselect box for a better user experience
selected_symptoms = st.multiselect("Select Symptoms", symptoms)

if st.button("Predict Disease"):
    if not selected_symptoms:
        st.warning("Please select at least one symptom.")
    else:
        # --- 3. Process Input ---
        # Create a zero-filled array of the correct length
        input_data = [0] * len(symptoms)
        symptom_list = list(symptoms)

        # Set the selected symptoms to 1
        for symptom in selected_symptoms:
            if symptom in symptom_list:
                input_data[symptom_list.index(symptom)] = 1

        # Convert to DataFrame with the exact column names the model was trained on
        input_df = pd.DataFrame([input_data], columns=symptoms)

        # --- 4. Make Predictions ---
        # Get numerical predictions
        rf_pred_idx = rf_model.predict(input_df)[0]
        svm_pred_idx = svm_model.predict(input_df)[0]
        nb_pred_idx = nb_model.predict(input_df)[0]

        # Decode the numerical predictions back to readable disease names
        rf_pred = encoder.classes_[rf_pred_idx]
        svm_pred = encoder.classes_[svm_pred_idx]
        nb_pred = encoder.classes_[nb_pred_idx]

        # Calculate the ensemble (majority rules) prediction
        final_pred = mode([rf_pred, svm_pred, nb_pred])

        # --- 5. Display Results ---
        st.success(f"### 🧠 Final Prediction: **{final_pred}**")

        st.write("---")
        st.write("#### Individual Model Breakdown")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info(f"**Random Forest**\n\n{rf_pred}")
        with col2:
            st.info(f"**SVM**\n\n{svm_pred}")
        with col3:
            st.info(f"**Naive Bayes**\n\n{nb_pred}")