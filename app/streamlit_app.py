import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Weather-Based Disease Prognosis Predictor", layout="centered")
st.title("🩺 Weather-Based Disease Prognosis Prediction (Single Input)")
st.write("Upload your dataset and provide details to get an AI-based prognosis prediction.")

# --- Upload Dataset ---
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success("✅ Dataset uploaded successfully!")
        st.write("**Dataset Preview:**")
    except Exception as e:
        st.error(f"❌ Error reading file: {e}")
        st.stop()

    # --- Train Model Automatically ---
    with st.spinner("Training model... Please wait."):
        if 'prognosis' not in df.columns:
            st.error("❌ The dataset must contain a column named 'prognosis'.")
        else:
            X = df.drop(columns=['prognosis'])
            y = df['prognosis']

            le = LabelEncoder()
            y_encoded = le.fit_transform(y)

            model = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=8,
                random_state=42
            )
            model.fit(X, y_encoded)

            st.success("✅ Model trained successfully!")

            # --- Collect User Input ---
            st.markdown("### 🔧 Provide Your Details")

            temperature = st.number_input("🌡️ Temperature (°C)", min_value=0.0, max_value=50.0, value=28.0)
            humidity = st.slider("💧 Humidity (%)", 0, 100, 60)
            wind_speed = st.number_input("🌬️ Wind Speed (km/h)", min_value=0.0, max_value=100.0, value=10.0)

            # Age group input
            age_group = st.selectbox(
                "👤 Age Group (Select your range)",
                ["Baby (0–2 years)", "Child (3–12 years)", "Teen (13–19 years)",
                 "Adult (20–60 years)", "Elderly (60+ years)"]
            )
            age_map = {
                "Baby (0–2 years)": 0,
                "Child (3–12 years)": 1,
                "Teen (13–19 years)": 2,
                "Adult (20–60 years)": 3,
                "Elderly (60+ years)": 4
            }
            age_val = age_map[age_group]

            # Symptoms input
            st.markdown("### 🤒 Select Symptoms You Are Experiencing:")

            symptoms = [
                'nausea', 'joint_pain', 'abdominal_pain', 'high_fever', 'chills', 'fatigue', 'runny_nose',
                'pain_behind_the_eyes', 'dizziness', 'headache', 'chest_pain', 'vomiting', 'cough', 'shivering',
                'asthma_history', 'high_cholesterol', 'diabetes', 'obesity', 'hiv_aids', 'nasal_polyps', 'asthma',
                'high_blood_pressure', 'severe_headache', 'weakness', 'trouble_seeing', 'fever', 'body_aches',
                'sore_throat', 'sneezing', 'diarrhea', 'rapid_breathing', 'rapid_heart_rate', 'pain_behind_eyes',
                'swollen_glands', 'rashes', 'sinus_headache', 'facial_pain', 'shortness_of_breath',
                'reduced_smell_and_taste', 'skin_irritation', 'itchiness', 'throbbing_headache', 'confusion',
                'back_pain', 'knee_ache'
            ]

            symptom_inputs = {}
            cols = st.columns(3)
            for i, symptom in enumerate(symptoms):
                with cols[i % 3]:
                    symptom_inputs[symptom] = st.checkbox(symptom.replace("_", " ").capitalize(), value=False)

            # --- Build input dictionary ---
            input_dict = {
                "Temperature (C)": temperature,
                "Humidity": humidity,
                "Wind Speed (km/h)": wind_speed,
                "Age_group": age_val,
            }

            for s in symptoms:
                input_dict[s] = 1 if symptom_inputs.get(s, False) else 0

            input_dict["total_symptoms"] = sum(input_dict[s] for s in symptoms)
            input_df = pd.DataFrame([input_dict])

            # --- Predict Button ---
            if st.button("🔍 Predict Prognosis"):
                try:
                    pred_encoded = model.predict(input_df)[0]
                    pred_label = le.inverse_transform([pred_encoded])[0]
                    st.success(f"🧾 **Predicted Prognosis:** {pred_label}")

                    # Show probabilities
                    proba = model.predict_proba(input_df)[0]
                    labels = le.inverse_transform(np.arange(len(proba)))
                    prob_df = pd.DataFrame({
                        "Prognosis": labels,
                        "Probability (%)": (proba * 100).round(2)
                    }).sort_values(by="Probability (%)", ascending=False)

                    st.markdown("### 📊 Prediction Probabilities")
                    st.dataframe(prob_df.reset_index(drop=True), use_container_width=True)

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
else:
    st.info("👆 Please upload a CSV dataset to begin.")
