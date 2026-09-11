import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Health Prediction AI",
    page_icon="🩺",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

def load_model(filename):
    path = MODEL_DIR / filename
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        st.error(f"Could not load {filename}: {e}")
        return None

def get_model(bundle):
    if bundle is None:
        return None
    if isinstance(bundle, dict):
        return bundle.get("model")
    return bundle

def get_features(bundle, default):
    if isinstance(bundle, dict):
        features = bundle.get("features")
        if features:
            return list(features)
    model = get_model(bundle)
    if model is not None and hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return default

def get_probability(model, data):
    if model is not None and hasattr(model, "predict_proba"):
        try:
            p = model.predict_proba(data)[0]
            if len(p) == 2:
                return float(p[1])
        except Exception:
            pass
    return None

def predict_and_show(bundle, values, default_features, title):
    model = get_model(bundle)
    features = get_features(bundle, default_features)

    if model is None:
        st.error(f"{title} model is not available.")
        return

    missing = [f for f in features if f not in values]
    if missing:
        st.error("Missing model features: " + ", ".join(missing))
        return

    data = pd.DataFrame([[values[f] for f in features]], columns=features)

    if st.button(f"🔍 Predict {title}", use_container_width=True, key=f"predict_{title}"):
        try:
            prediction = model.predict(data)[0]
            probability = get_probability(model, data)

            target_encoder = bundle.get("target_encoder") if isinstance(bundle, dict) else None

            if target_encoder is not None:
                try:
                    label = target_encoder.inverse_transform([prediction])[0]
                except Exception:
                    label = prediction
            else:
                label = prediction

            if int(prediction) == 1:
                st.error(f"⚠️ {title}: Possible positive prediction")
            else:
                st.success(f"✅ {title}: No positive prediction")

            st.write(f"Predicted class: {label}")

            if probability is not None:
                st.write(f"Class 1 probability: {probability:.2%}")
                st.progress(min(max(probability, 0.0), 1.0))

        except Exception as e:
            st.error(f"Prediction error: {e}")

diabetes_bundle = load_model("diabetes_model.pkl")
heart_bundle = load_model("heart_model.pkl")
liver_bundle = load_model("liver_model.pkl")
kidney_bundle = load_model("kidney_model.pkl")

st.title("🩺 Health Prediction AI")
st.subheader("Machine Learning Based Multi-Disease Prediction")
st.write("Educational machine-learning application for disease prediction.")

st.divider()

with st.sidebar:
    st.title("🩺 Health AI")
    st.write("Model Status")

    if diabetes_bundle is not None:
        st.success("🩸 Diabetes: Ready")
    else:
        st.error("🩸 Diabetes: Missing")

    if heart_bundle is not None:
        st.success("❤️ Heart: Ready")
    else:
        st.error("❤️ Heart: Missing")

    if liver_bundle is not None:
        st.success("🫀 Liver: Ready")
    else:
        st.error("🫀 Liver: Missing")

    if kidney_bundle is not None:
        st.success("🫘 Kidney: Ready")
    else:
        st.error("🫘 Kidney: Missing")

    st.info("This project is for educational purposes only and is not a medical diagnosis.")

diabetes_tab, heart_tab, liver_tab, kidney_tab, about_tab = st.tabs(
    ["🩸 Diabetes", "❤️ Heart", "🫀 Liver", "🫘 Kidney", "ℹ️ About"]
)

with diabetes_tab:
    st.header("🩸 Diabetes Prediction")
    st.write("Enter the required measurements.")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 1, 1, key="d_preg")
    with c2:
        glucose = st.number_input("Glucose", 0, 300, 120, 1, key="d_glucose")
    with c3:
        blood_pressure = st.number_input("Blood Pressure", 0, 200, 70, 1, key="d_bp")
    with c4:
        skin_thickness = st.number_input("Skin Thickness", 0, 100, 20, 1, key="d_skin")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        insulin = st.number_input("Insulin", 0, 1000, 80, 1, key="d_insulin")
    with c2:
        bmi = st.number_input("BMI", 0.0, 80.0, 25.0, 0.1, key="d_bmi")
    with c3:
        pedigree = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5, 0.001, key="d_pedigree")
    with c4:
        age = st.number_input("Age", 1, 120, 30, 1, key="d_age")

    diabetes_values = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age": age
    }

    predict_and_show(
        diabetes_bundle,
        diabetes_values,
        [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ],
        "Diabetes"
    )

with heart_tab:
    st.header("❤️ Heart Disease Prediction")
    st.write("Enter the required heart health measurements.")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        age = st.number_input("Age", 1, 120, 45, 1, key="h_age")
    with c2:
        sex = st.selectbox("Sex", ["Female", "Male"], key="h_sex")
        sex = 0 if sex == "Female" else 1
    with c3:
        cp = st.selectbox(
            "Chest Pain Type",
            [
                "Typical Angina",
                "Atypical Angina",
                "Non-Anginal Pain",
                "Asymptomatic"
            ],
            key="h_cp"
        )
        cp = {
            "Typical Angina": 0,
            "Atypical Angina": 1,
            "Non-Anginal Pain": 2,
            "Asymptomatic": 3
        }[cp]
    with c4:
        trestbps = st.number_input("Resting Blood Pressure", 50, 250, 120, 1, key="h_trestbps")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        chol = st.number_input("Cholesterol", 50, 600, 200, 1, key="h_chol")
    with c2:
        fbs = st.selectbox("Fasting Blood Sugar", ["≤ 120 mg/dL", "> 120 mg/dL"], key="h_fbs")
        fbs = 0 if fbs == "≤ 120 mg/dL" else 1
    with c3:
        restecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"],
            key="h_restecg"
        )
        restecg = {
            "Normal": 0,
            "ST-T Wave Abnormality": 1,
            "Left Ventricular Hypertrophy": 2
        }[restecg]
    with c4:
        thalach = st.number_input("Maximum Heart Rate", 50, 250, 150, 1, key="h_thalach")

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        exang = st.selectbox("Exercise Angina", ["No", "Yes"], key="h_exang")
        exang = 0 if exang == "No" else 1
    with c2:
        oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0, 0.1, key="h_oldpeak")
    with c3:
        slope = st.selectbox("ST Segment Slope", ["Upsloping", "Flat", "Downsloping"], key="h_slope")
        slope = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}[slope]
    with c4:
        ca = st.selectbox("Major Vessels", [0, 1, 2, 3, 4], key="h_ca")
    with c5:
        thal = st.selectbox("Thalassemia Category", [0, 1, 2, 3], key="h_thal")

    heart_values = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    predict_and_show(
        heart_bundle,
        heart_values,
        [
            "age",
            "sex",
            "cp",
            "trestbps",
            "chol",
            "fbs",
            "restecg",
            "thalach",
            "exang",
            "oldpeak",
            "slope",
            "ca",
            "thal"
        ],
        "Heart Disease"
    )

with liver_tab:
    st.header("🫀 Liver Disease Prediction")
    st.write("Enter the required liver health measurements.")

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        age = st.number_input("Age", 1, 120, 40, 1, key="l_age")

    with c2:
        gender_name = st.selectbox("Gender", ["Female", "Male"], key="l_gender")

        gender_encoder = liver_bundle.get("gender_encoder") if isinstance(liver_bundle, dict) else None

        if gender_encoder is not None:
            try:
                gender = int(gender_encoder.transform([gender_name])[0])
            except Exception:
                gender = 0 if gender_name == "Female" else 1
        else:
            gender = 0 if gender_name == "Female" else 1

    with c3:
        total_bilirubin = st.number_input("Total Bilirubin", 0.0, 50.0, 1.0, 0.1, key="l_bilirubin")
    with c4:
        direct_bilirubin = st.number_input("Direct Bilirubin", 0.0, 30.0, 0.3, 0.1, key="l_direct")
    with c5:
        alkaline = st.number_input("Alkaline Phosphotase", 0, 3000, 200, 1, key="l_alkaline")

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        alt = st.number_input("Alamine Aminotransferase", 0, 3000, 30, 1, key="l_alt")
    with c2:
        ast = st.number_input("Aspartate Aminotransferase", 0, 5000, 35, 1, key="l_ast")
    with c3:
        proteins = st.number_input("Total Proteins", 0.0, 15.0, 6.5, 0.1, key="l_proteins")
    with c4:
        albumin = st.number_input("Albumin", 0.0, 10.0, 3.0, 0.1, key="l_albumin")
    with c5:
        ag_ratio = st.number_input("Albumin / Globulin Ratio", 0.0, 5.0, 1.0, 0.01, key="l_ag")

    liver_values = {
        "Age": age,
        "Gender": gender,
        "Total_Bilirubin": total_bilirubin,
        "Direct_Bilirubin": direct_bilirubin,
        "Alkaline_Phosphotase": alkaline,
        "Alamine_Aminotransferase": alt,
        "Aspartate_Aminotransferase": ast,
        "Total_Protiens": proteins,
        "Albumin": albumin,
        "Albumin_and_Globulin_Ratio": ag_ratio
    }

    predict_and_show(
        liver_bundle,
        liver_values,
        [
            "Age",
            "Gender",
            "Total_Bilirubin",
            "Direct_Bilirubin",
            "Alkaline_Phosphotase",
            "Alamine_Aminotransferase",
            "Aspartate_Aminotransferase",
            "Total_Protiens",
            "Albumin",
            "Albumin_and_Globulin_Ratio"
        ],
        "Liver Disease"
    )

with kidney_tab:
    st.header("🫘 Kidney Disease Prediction")
    st.write("Enter the kidney health parameters.")

    model = get_model(kidney_bundle)
    kidney_features = get_features(
        kidney_bundle,
        [
            "age",
            "bp",
            "sg",
            "al",
            "su",
            "bgr",
            "bu",
            "sc",
            "sod",
            "pot",
            "hemo",
            "pcv",
            "wc",
            "rc",
            "htn",
            "dm",
            "cad",
            "ane"
        ]
    )

    if model is None:
        st.error("Kidney model is not available.")
    else:
        encoders = kidney_bundle.get("encoders", {}) if isinstance(kidney_bundle, dict) else {}

        kidney_values = {}

        numeric_defaults = {
            "age": 40,
            "bp": 80,
            "sg": 1.020,
            "al": 0,
            "su": 0,
            "bgr": 120,
            "bu": 40,
            "sc": 1.2,
            "sod": 140,
            "pot": 4.5,
            "hemo": 13,
            "pcv": 40,
            "wc": 8000,
            "rc": 4.5
        }

        for start in range(0, len(kidney_features), 4):
            row_features = kidney_features[start:start + 4]
            cols = st.columns(len(row_features))

            for col, feature in zip(cols, row_features):
                with col:
                    label = feature.replace("_", " ").title()

                    if feature in encoders:
                        encoder = encoders[feature]
                        classes = list(encoder.classes_)
                        selected = st.selectbox(
                            label,
                            classes,
                            key=f"k_{feature}"
                        )
                        kidney_values[feature] = encoder.transform([selected])[0]
                    else:
                        default = numeric_defaults.get(feature, 0.0)
                        kidney_values[feature] = st.number_input(
                            label,
                            min_value=0.0,
                            max_value=50000.0,
                            value=float(default),
                            step=0.1,
                            key=f"k_{feature}"
                        )

        if st.button("🔍 Predict Kidney Disease", use_container_width=True, key="predict_kidney"):
            try:
                missing = [f for f in kidney_features if f not in kidney_values]

                if missing:
                    st.error("Missing model features: " + ", ".join(missing))
                else:
                    data = pd.DataFrame(
                        [[kidney_values[f] for f in kidney_features]],
                        columns=kidney_features
                    )

                    prediction = model.predict(data)[0]
                    probability = get_probability(model, data)

                    target_encoder = kidney_bundle.get("target_encoder") if isinstance(kidney_bundle, dict) else None

                    if target_encoder is not None:
                        try:
                            label = target_encoder.inverse_transform([prediction])[0]
                        except Exception:
                            label = prediction
                    else:
                        label = prediction

                    if int(prediction) == 1:
                        st.error("⚠️ Kidney Disease: Possible positive prediction")
                    else:
                        st.success("✅ Kidney Disease: No positive prediction")

                    st.write(f"Predicted class: {label}")

                    if probability is not None:
                        st.write(f"Class 1 probability: {probability:.2%}")
                        st.progress(min(max(probability, 0.0), 1.0))

            except Exception as e:
                st.error(f"Prediction error: {e}")

with about_tab:
    st.header("ℹ️ About Health Prediction AI")

    st.write(
        "Health Prediction AI is an educational machine-learning application "
        "containing four disease prediction models."
    )

    st.divider()

    status = pd.DataFrame({
        "Model": ["Diabetes", "Heart", "Liver", "Kidney"],
        "Status": [
            "Ready" if diabetes_bundle is not None else "Missing",
            "Ready" if heart_bundle is not None else "Missing",
            "Ready" if liver_bundle is not None else "Missing",
            "Ready" if kidney_bundle is not None else "Missing"
        ]
    })

    st.dataframe(status, use_container_width=True, hide_index=True)

    st.divider()

    st.write("Python | Scikit-learn | Pandas | Streamlit")

    st.warning(
        "Medical Disclaimer: This application is for educational and "
        "machine-learning demonstration purposes only. It is not a medical diagnosis."
    )

st.divider()
st.caption("Health Prediction AI • Machine Learning Project")
