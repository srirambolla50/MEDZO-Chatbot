# app.py (Simple NLP + Best UI Version)

import streamlit as st
import pickle
import numpy as np
import spacy
import warnings

# Suppress warnings for a cleaner output
warnings.filterwarnings("ignore", category=UserWarning, module='sklearn')

# Load the spaCy English model once at the start
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    st.error("SpaCy model 'en_core_web_sm' not found. Please run 'python -m spacy download en_core_web_sm' in your terminal.")
    st.stop()

# --- KNOWLEDGE BASE DICTIONARY ---
disease_info = {
    'Fungal infection': {
        'description': "A common skin disease caused by a fungus. It often appears as a red, itchy rash.",
        'remedies': ["Keep the affected skin clean and dry.", "Use over-the-counter antifungal creams.", "Avoid sharing personal items."]
    },
    'Migraine': {
        'description': "A type of headache that can cause severe throbbing pain, often accompanied by nausea and sensitivity to light.",
        'remedies': ["Rest in a quiet, dark room.", "Apply a cold pack to your forehead.", "Stay hydrated."]
    },
    'Common Cold': {
        'description': "A viral infectious disease of the upper respiratory tract that primarily affects the nose.",
        'remedies': ["Get plenty of rest.", "Drink warm fluids like soup or tea.", "Gargle with salt water for a sore throat."]
    },
    'Jaundice': {
        'description': "A condition where the skin and whites of the eyes turn yellow due to a high level of bilirubin.",
        'remedies': ["Requires immediate medical attention to treat the underlying cause.", "Stay hydrated.", "Follow the diet recommended by your doctor."]
    }
}

# --- Page Configuration ---
st.set_page_config(
    page_title="MEDZO - AI Health Companion",
    page_icon="🤖",
    layout="wide",
)

# --- Load Model and Symptoms ---
try:
    with open('disease_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('symptoms.pkl', 'rb') as symptoms_file:
        all_symptoms = pickle.load(symptoms_file)
except FileNotFoundError:
    st.error("Model or symptoms file not found. Please run 'train_model.py' first.")
    st.stop()

# --- Custom CSS for Styling ---
st.markdown("""
<style>
/* Main app background */
.stApp {
    background-color: #F0F2F6;
}
/* Big, colorful title for MEDZO */
.main-title {
    font-size: 85px;
    font-weight: bold;
    text-align: center;
    background: -webkit-linear-gradient(45deg, #FF4B4B, #4B4BFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    padding: 20px 0;
}
/* Sub-header style */
.sub-header {
    font-size: 24px;
    font-style: italic;
    color: #4A4A4A;
    text-align: center;
}
/* Styling the text input box */
.stTextArea > div > div > textarea {
    background-color: #FFFFFF;
    color: #333333;
    font-size: 18px;
    border: 2px solid #4B4BFF;
    border-radius: 10px;
}
/* Styling the button */
.stButton > button {
    background-image: linear-gradient(45deg, #FF4B4B 0%, #4B4BFF 100%);
    color: white;
    font-size: 20px;
    font-weight: bold;
    border-radius: 10px;
    border: none;
    padding: 15px 30px;
    width: 100%;
    box-shadow: 0 4px 15px 0 rgba(255, 75, 75, 0.5);
}
</style>
""", unsafe_allow_html=True)

# --- Header Section ---
st.markdown('<p class="main-title">MEDZO</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Your Smart AI Health Companion 🤖</p>', unsafe_allow_html=True)
st.markdown("---")

# --- Main Application ---
st.header("Describe Your Symptoms")
user_input = st.text_area("For a better prediction, please enter at least 2 symptoms...", height=120, label_visibility="collapsed")

if st.button('Analyze Symptoms'):
    if user_input:
        with st.spinner('MEDZO is analyzing...'):
            
            # --- Reverted to Simpler NLP Logic ---
            doc = nlp(user_input.lower())
            user_lemmas = [token.lemma_ for token in doc]
            
            detected_symptoms = []
            for symptom in all_symptoms:
                symptom_text = symptom.replace('_', ' ')
                for lemma in user_lemmas:
                    if lemma in symptom_text and symptom not in detected_symptoms:
                        detected_symptoms.append(symptom)
            # --- End of NLP Logic ---
            
            if len(detected_symptoms) < 2:
                st.error("Please enter at least two distinct symptoms for a more accurate prediction.")
            else:
                st.info(f"**Detected Symptoms:** `{', '.join(detected_symptoms)}`")

                # Prepare input data and predict
                input_data = np.zeros(len(all_symptoms))
                for symptom in detected_symptoms:
                    index = all_symptoms.index(symptom)
                    input_data[index] = 1

                input_data = input_data.reshape(1, -1)
                prediction = model.predict(input_data)
                predicted_disease = prediction[0]

                st.success(f"**Potential Condition:** `{predicted_disease}`")
                
                if predicted_disease in disease_info:
                    info = disease_info[predicted_disease]
                    st.markdown(f"### About {predicted_disease}")
                    st.write(info['description'])
                    st.markdown("#### General Remedies & Advice")
                    for remedy in info['remedies']:
                        st.markdown(f"- {remedy}")
                
                st.warning("""
                **Disclaimer:** MEDZO provides AI-based predictions for informational purposes only. It is not a substitute for professional medical advice. Please consult a qualified doctor for an accurate diagnosis and treatment.
                """)
    else:
        st.error('Please describe your symptoms in the text box.')

# --- Footer ---
st.markdown("---")
st.markdown("<div style='text-align: center; color: grey;'>© MEDZO | Powered by spaCy & Streamlit</div>", unsafe_allow_html=True)