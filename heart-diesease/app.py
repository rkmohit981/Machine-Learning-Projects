import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Page Configuration
st.set_page_config(
    page_title="Heart Disease AI App",
    page_icon="❤️",
    layout="wide"
)

# 1. DATA & MODEL LOADING HELPERS
@st.cache_data
def load_dataset():
    csv_path = os.path.join(BASE_DIR, "heart.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Ensure fbs is dropped if present in heart.csv
        if 'fbs' in df.columns:
            df = df.drop(columns=['fbs'])
        return df
    else:
        st.error("⚠️ 'heart.csv' not found in current directory.")
        return None

def train_and_save_pipeline(df):
    """
    Trains and serializes the model matching heart_model.ipynb pipeline.
    """
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = ['trestbps', 'chol', 'oldpeak', 'ca', 'thal']
    categorical_features = ['age', 'sex', 'cp', 'restecg', 'thalach', 'exang', 'slope']

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', MinMaxScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', MinMaxScaler())
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numeric_features),
        ('cat', cat_pipeline, categorical_features)
    ])

    full_pipeline = Pipeline([
        ('preprocessing', preprocessor),
        ('model', RandomForestClassifier(random_state=42))
    ])

    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__max_depth': [None, 5, 10],
        'model__min_samples_split': [2, 5]
    }

    grid_search = GridSearchCV(
        estimator=full_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)
    
    pkl_path = os.path.join(BASE_DIR, "grid.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(grid_search, f)
        
    return grid_search, X_test, y_test

@st.cache_resource
def load_saved_model():
    pkl_path = os.path.join(BASE_DIR, "grid.pkl")
    if os.path.exists(pkl_path):
        try:
            with open(pkl_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None

# APP NAVIGATION & MAIN INTERFACE
df = load_dataset()

st.sidebar.title("❤️ Navigation")
page = st.sidebar.radio(
    "Select Page:",
    ["📊 Patient Risk Assessment", "📈 Dataset Analysis (EDA)", "⚙️ Model Training & Validation"]
)

# ----------------------------------------------------
# PAGE 1: PATIENT RISK PREDICTION
# ----------------------------------------------------
if page == "📊 Patient Risk Assessment":
    st.title("❤️ Heart Disease Prediction Tool")
    st.write("Enter patient metrics (excluding removed `fbs` parameter) to calculate risk probability.")

    model = load_saved_model()
    if model is None and df is not None:
        st.info("No saved model found (`grid.pkl`). Training model automatically...")
        with st.spinner("Training model..."):
            model, _, _ = train_and_save_pipeline(df)
            st.success("Model initialized successfully!")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Demographics & Symptoms")
        age = st.number_input("Age", min_value=1, max_value=120, value=52)
        sex = st.selectbox("Sex", options=[(1, "Male"), (0, "Female")], format_func=lambda x: x[1])[0]
        cp = st.selectbox(
            "Chest Pain Type (cp)",
            options=[
                (0, "Typical Angina (0)"),
                (1, "Atypical Angina (1)"),
                (2, "Non-anginal Pain (2)"),
                (3, "Asymptomatic (3)")
            ],
            format_func=lambda x: x[1]
        )[0]

    with col2:
        st.subheader("Vitals & Lab Metrics")
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=125)
        chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=212)
        restecg = st.selectbox(
            "Resting ECG Results",
            options=[
                (0, "Normal (0)"),
                (1, "ST-T Wave Abnormality (1)"),
                (2, "Left Ventricular Hypertrophy (2)")
            ],
            format_func=lambda x: x[1]
        )[0]

    with col3:
        st.subheader("Cardiac Exercise Tests")
        thalach = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=230, value=168)
        exang = st.selectbox("Exercise Induced Angina", options=[(1, "Yes"), (0, "No")], format_func=lambda x: x[1])[0]
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            options=[(0, "Upsloping (0)"), (1, "Flat (1)"), (2, "Downsloping (2)")],
            format_func=lambda x: x[1]
        )[0]
        ca = st.selectbox("Major Vessels (0-4)", options=[0, 1, 2, 3, 4], index=2)
        thal = st.selectbox(
            "Thalassemia (thal)",
            options=[(0, "Unknown (0)"), (1, "Fixed Defect (1)"), (2, "Normal (2)"), (3, "Reversable Defect (3)")],
            format_func=lambda x: x[1]
        )[0]

    st.markdown("---")

    # Construct feature frame matching the exact 12 input features
    input_df = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'cp': cp,
        'trestbps': trestbps,
        'chol': chol,
        'restecg': restecg,
        'thalach': thalach,
        'exang': exang,
        'oldpeak': oldpeak,
        'slope': slope,
        'ca': ca,
        'thal': thal
    }])

    c1, c2, c3 = st.columns([1, 1, 1])
    with c2:
        btn_predict = st.button("🔍 Run Heart Disease Assessment", use_container_width=True)

    if btn_predict:
        if model is not None:
            pred = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0][1]

            st.subheader("Diagnostic Assessment Result")
            res1, res2 = st.columns(2)

            with res1:
                if pred == 1:
                    st.error("⚠️ **High Risk:** Indicators suggest high likelihood of Heart Disease.")
                else:
                    st.success("✅ **Low Risk:** Indicators suggest low risk of Heart Disease.")

            with res2:
                st.metric("Predicted Probability", f"{prob * 100:.2f}%")
                st.progress(float(prob))

# ----------------------------------------------------
# PAGE 2: DATASET EXPLORATION (EDA)
# ----------------------------------------------------
elif page == "📈 Dataset Analysis (EDA)":
    st.title("📈 Exploratory Data Analysis")
    if df is not None:
        st.dataframe(df.head(10), use_container_width=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="vlag", ax=ax)
            st.pyplot(fig)

        with col_right:
            st.subheader("Feature Distributions")
            feature = st.selectbox("Select Feature:", options=[c for c in df.columns if c != 'target'])
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            sns.histplot(data=df, x=feature, hue='target', kde=True, ax=ax2, palette="crest")
            st.pyplot(fig2)

# ----------------------------------------------------
# PAGE 3: MODEL TRAINING & METRICS
# ----------------------------------------------------
elif page == "⚙️ Model Training & Validation":
    st.title("⚙️ Model Configuration & Performance")
    if df is not None:
        if st.button("🚀 Re-train Model & Update grid.pkl"):
            with st.spinner("Executing GridSearch Cross-Validation..."):
                train_and_save_pipeline(df)
                st.cache_resource.clear()
                st.success("Model updated successfully!")

        model = load_saved_model()
        if model is not None:
            st.write(f"**Best Estimator Parameters:** `{model.best_params_}`")
            st.write(f"**Cross-Validation Score:** `{model.best_score_ * 100:.2f}%`")

            # Evaluation on test split
            X = df.drop(columns=['target'])
            y = df['target']
            _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)

            st.metric("Test Set Accuracy", f"{acc * 100:.2f}%")

            col_cm, col_rep = st.columns(2)
            with col_cm:
                st.write("**Confusion Matrix**")
                fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
                sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt='d', cmap='Blues', ax=ax_cm)
                st.pyplot(fig_cm)

            with col_rep:
                st.write("**Classification Report**")
                st.dataframe(pd.DataFrame(classification_report(y_test, preds, output_dict=True)).T)
