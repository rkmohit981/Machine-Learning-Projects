import streamlit as st
import pandas as pd
import pickle
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------------
# Load model artifacts
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("pipeline.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return model, label_encoder


model, label_encoder = load_artifacts()

# If a RandomizedSearchCV/GridSearchCV object was pickled, pull out the fitted pipeline
if hasattr(model, "best_estimator_"):
    model = model.best_estimator_

# ---------------------------------------------------------
# Title
# ---------------------------------------------------------
st.title("📊 Employee Attrition Predictor")
st.markdown(
    "Predict whether an employee is likely to **leave (Attrition = Yes)** "
    "or **stay**, based on HR profile details. Built on the IBM HR "
    "Analytics Attrition dataset using an XGBoost pipeline."
)
st.divider()

# ---------------------------------------------------------
# Sidebar - decision threshold control
# ---------------------------------------------------------
st.sidebar.header("⚙️ Model Settings")
threshold = st.sidebar.slider(
    "Decision threshold (probability cutoff for 'Will Leave')",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help=(
        "Lower threshold → model flags more employees as at-risk "
        "(higher recall, lower precision). Higher threshold → fewer, "
        "more confident flags (higher precision, lower recall)."
    ),
)
st.sidebar.caption(
    "Tip: this model was tuned with `scale_pos_weight` to handle class "
    "imbalance. Adjust the threshold above to trade off precision vs. recall "
    "without retraining."
)

# ---------------------------------------------------------
# Input form
# ---------------------------------------------------------
st.subheader("Employee Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Personal**")
    age = st.slider("Age", 18, 60, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    distance_from_home = st.slider("Distance From Home (km)", 1, 29, 5)
    education = st.selectbox(
        "Education Level",
        options=[1, 2, 3, 4, 5],
        format_func=lambda x: {
            1: "1 - Below College",
            2: "2 - College",
            3: "3 - Bachelor",
            4: "4 - Master",
            5: "5 - Doctor",
        }[x],
        index=2,
    )
    education_field = st.selectbox(
        "Education Field",
        ["Life Sciences", "Medical", "Marketing", "Technical Degree",
         "Human Resources", "Other"],
    )

with col2:
    st.markdown("**Job**")
    department = st.selectbox(
        "Department", ["Sales", "Research & Development", "Human Resources"]
    )
    job_role = st.selectbox(
        "Job Role",
        ["Sales Executive", "Research Scientist", "Laboratory Technician",
         "Manufacturing Director", "Healthcare Representative", "Manager",
         "Sales Representative", "Research Director", "Human Resources"],
    )
    job_level = st.slider("Job Level", 1, 5, 2)
    business_travel = st.selectbox(
        "Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
    )
    over_time = st.selectbox("OverTime", ["Yes", "No"])
    num_companies_worked = st.slider("Number of Companies Worked", 0, 9, 2)

with col3:
    st.markdown("**Compensation & Tenure**")
    monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000, step=100)
    daily_rate = st.slider("Daily Rate", 100, 1500, 800)
    hourly_rate = st.slider("Hourly Rate", 30, 100, 65)
    monthly_rate = st.number_input("Monthly Rate", 2000, 27000, 14000, step=100)
    percent_salary_hike = st.slider("Percent Salary Hike (%)", 11, 25, 15)
    stock_option_level = st.selectbox("Stock Option Level", [0, 1, 2, 3])

st.divider()

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("**Satisfaction Scores** (1 = Low, 4 = High)")
    job_satisfaction = st.select_slider("Job Satisfaction", [1, 2, 3, 4], value=3)
    environment_satisfaction = st.select_slider(
        "Environment Satisfaction", [1, 2, 3, 4], value=3
    )
    relationship_satisfaction = st.select_slider(
        "Relationship Satisfaction", [1, 2, 3, 4], value=3
    )
    work_life_balance = st.select_slider("Work Life Balance", [1, 2, 3, 4], value=3)
    job_involvement = st.select_slider("Job Involvement", [1, 2, 3, 4], value=3)

with col5:
    st.markdown("**Tenure (years)**")
    total_working_years = st.slider("Total Working Years", 0, 40, 8)
    years_at_company = st.slider("Years At Company", 0, 40, 5)
    years_in_current_role = st.slider("Years In Current Role", 0, 18, 3)
    years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 1)
    years_with_curr_manager = st.slider("Years With Current Manager", 0, 17, 3)

with col6:
    st.markdown("**Other**")
    performance_rating = st.selectbox("Performance Rating", [3, 4])
    training_times_last_year = st.slider("Training Times Last Year", 0, 6, 2)

st.divider()

# ---------------------------------------------------------
# Build input dataframe (column names must match training data)
# ---------------------------------------------------------
input_dict = {
    # numerical
    "Age": age,
    "DailyRate": daily_rate,
    "DistanceFromHome": distance_from_home,
    "Education": education,
    "EnvironmentSatisfaction": environment_satisfaction,
    "HourlyRate": hourly_rate,
    "JobInvolvement": job_involvement,
    "JobLevel": job_level,
    "JobSatisfaction": job_satisfaction,
    "MonthlyIncome": monthly_income,
    "MonthlyRate": monthly_rate,
    "NumCompaniesWorked": num_companies_worked,
    "PercentSalaryHike": percent_salary_hike,
    "PerformanceRating": performance_rating,
    "RelationshipSatisfaction": relationship_satisfaction,
    "StockOptionLevel": stock_option_level,
    "TotalWorkingYears": total_working_years,
    "TrainingTimesLastYear": training_times_last_year,
    "WorkLifeBalance": work_life_balance,
    "YearsAtCompany": years_at_company,
    "YearsInCurrentRole": years_in_current_role,
    "YearsSinceLastPromotion": years_since_last_promotion,
    "YearsWithCurrManager": years_with_curr_manager,
    # categorical
    "BusinessTravel": business_travel,
    "Department": department,
    "EducationField": education_field,
    "Gender": gender,
    "JobRole": job_role,
    "MaritalStatus": marital_status,
    "OverTime": over_time,
}

input_df = pd.DataFrame([input_dict])

# ---------------------------------------------------------
# Predict
# ---------------------------------------------------------
if st.button("🔍 Predict Attrition Risk", type="primary", use_container_width=True):
    try:
        proba = float(model.predict_proba(input_df)[:, 1][0])
        prediction = "Yes" if proba >= threshold else "No"
        label = label_encoder.inverse_transform([1])[0] if prediction == "Yes" else \
            label_encoder.inverse_transform([0])[0]

        st.subheader("Result")
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if prediction == "Yes":
                st.error(f"⚠️ Prediction: **{label}** (Will Leave)")
            else:
                st.success(f"✅ Prediction: **{label}** (Will Stay)")

        with res_col2:
            st.metric("Attrition Probability", f"{proba * 100:.1f}%")
            st.progress(min(max(proba, 0.0), 1.0))
            st.caption(
                f"Decision threshold currently set to {threshold:.2f} "
                f"(sidebar). Probability ≥ threshold → predicted 'Will Leave'."
            )

        st.divider()
        with st.expander("See input data sent to model"):
            st.dataframe(input_df.T.rename(columns={0: "Value"}))

    except Exception as e:
        st.error(f"Something went wrong while predicting: {e}")

st.divider()
st.caption(
    "Model: XGBoost classifier (imbalance handled via `scale_pos_weight`) "
    "inside a scikit-learn pipeline with RobustScaler + OneHotEncoder + "
    "feature selection. Trained on the IBM HR Analytics Employee Attrition dataset."
)
