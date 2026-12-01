import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1 {
    color: #2563eb;
    font-weight: 800;
}
.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 3rem;
    font-weight: bold;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "student_performance_model.pkl"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()

    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"]


final_model, feature_columns = load_model()

categorical_columns = [
    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian", "schoolsup",
    "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic"
]


def encode_student(student_data):
    encoded = {}

    for feature in feature_columns:
        matched = False

        for column in categorical_columns:
            prefix = column + "_"

            if feature.startswith(prefix):
                category = feature[len(prefix):]
                encoded[feature] = int(
                    student_data[column] == category
                )
                matched = True
                break

        if not matched:
            if feature not in student_data:
                raise ValueError(
                    f"Missing feature: {feature}"
                )

            encoded[feature] = student_data[feature]

    return pd.DataFrame([encoded], columns=feature_columns)


st.sidebar.title("🎓 Student ML Dashboard")
st.sidebar.write("Academic Performance Prediction")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "About Project"]
)

st.sidebar.divider()
st.sidebar.info("Student Academic Performance Prediction")

if page == "Home":

    st.title("🎓 Student Academic Performance Prediction")

    st.subheader(
        "Predict student final grades using Machine Learning."
    )

    st.write("""
    This application uses student academic, family,
    social and lifestyle information to estimate
    the final grade (G3).
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Model", "Trained Model")
    col2.metric("Target Variable", "G3")
    col3.metric("Technology", "Python + ML")

    st.divider()

    st.subheader("🚀 Application Features")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        - 🎯 Final grade prediction
        - 📊 Academic performance visualization
        - 📈 Grade comparison
        """)

    with col2:
        st.markdown("""
        - 🤖 Machine Learning integration
        - 📥 Download prediction reports
        - 🎓 Student information analysis
        """)

    st.info(
        "Select Prediction from the sidebar to start."
    )


elif page == "Prediction":

    st.title("🎯 Student Grade Prediction")

    st.write("Enter the student's information below.")
    st.divider()

    with st.form("student_prediction_form"):

        st.subheader("👤 Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            school = st.selectbox("School", ["GP", "MS"])
            sex = st.selectbox("Sex", ["F", "M"])
            age = st.number_input("Age", 15, 22, 17)

        with col2:
            address = st.selectbox("Address", ["R", "U"])
            famsize = st.selectbox("Family Size", ["GT3", "LE3"])
            Pstatus = st.selectbox("Parent Status", ["A", "T"])

        with col3:
            Medu = st.selectbox("Mother Education", [0, 1, 2, 3, 4])
            Fedu = st.selectbox("Father Education", [0, 1, 2, 3, 4])

        st.divider()

        st.subheader("👨‍👩‍👦 Family Information")

        col1, col2 = st.columns(2)

        with col1:
            Mjob = st.selectbox(
                "Mother Job",
                ["teacher", "health", "services", "at_home", "other"]
            )

            Fjob = st.selectbox(
                "Father Job",
                ["teacher", "health", "services", "at_home", "other"]
            )

            guardian = st.selectbox(
                "Guardian",
                ["mother", "father", "other"]
            )

        with col2:
            famrel = st.slider("Family Relationship", 1, 5, 4)
            famsup = st.selectbox("Family Support", ["yes", "no"])

        st.divider()

        st.subheader("📚 Academic Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            reason = st.selectbox(
                "Reason for Choosing School",
                ["course", "home", "reputation", "other"]
            )

            traveltime = st.selectbox(
                "Travel Time",
                [1, 2, 3, 4]
            )

            studytime = st.selectbox(
                "Study Time",
                [1, 2, 3, 4]
            )

        with col2:
            failures = st.number_input(
                "Past Class Failures",
                0, 4, 0
            )

            schoolsup = st.selectbox(
                "School Support",
                ["yes", "no"]
            )

            paid = st.selectbox(
                "Extra Classes",
                ["yes", "no"]
            )

        with col3:
            higher = st.selectbox(
                "Wants Higher Education",
                ["yes", "no"]
            )

            nursery = st.selectbox(
                "Attended Nursery",
                ["yes", "no"]
            )

            activities = st.selectbox(
                "Extracurricular Activities",
                ["yes", "no"]
            )

        st.divider()

        st.subheader("🌍 Social and Lifestyle Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            internet = st.selectbox(
                "Internet Access",
                ["yes", "no"]
            )

            romantic = st.selectbox(
                "Romantic Relationship",
                ["yes", "no"]
            )

            freetime = st.slider("Free Time", 1, 5, 3)

        with col2:
            goout = st.slider("Going Out", 1, 5, 3)
            Dalc = st.slider(
                "Workday Alcohol Consumption",
                1, 5, 1
            )

            Walc = st.slider(
                "Weekend Alcohol Consumption",
                1, 5, 2
            )

        with col3:
            health = st.slider("Health", 1, 5, 4)
            absences = st.number_input(
                "Absences",
                0, 100, 4
            )

        st.divider()

        st.subheader("📊 Previous Academic Grades")

        col1, col2 = st.columns(2)

        with col1:
            G1 = st.number_input(
                "First Period Grade (G1)",
                0, 20, 11
            )

        with col2:
            G2 = st.number_input(
                "Second Period Grade (G2)",
                0, 20, 11
            )

        submitted = st.form_submit_button(
            "🚀 Predict Final Grade",
            use_container_width=True
        )

    if submitted:

        student_data = {
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": Medu,
            "Fedu": Fedu,
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": Dalc,
            "Walc": Walc,
            "health": health,
            "absences": absences,
            "G1": G1,
            "G2": G2
        }

        try:
            input_encoded = encode_student(student_data)

            prediction = final_model.predict(
                input_encoded
            )[0]

            st.divider()
            st.subheader("🎯 Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Final Grade",
                    f"{prediction:.2f} / 20"
                )

            with col2:
                if prediction >= 15:
                    st.success(
                        "Excellent Predicted Performance 🌟"
                    )
                elif prediction >= 10:
                    st.info(
                        "Moderate Predicted Performance 👍"
                    )
                else:
                    st.warning(
                        "Additional Academic Support May Help 📚"
                    )

            st.subheader("📈 Academic Performance Analysis")

            fig, ax = plt.subplots(figsize=(9, 5))

            grades = [G1, G2, prediction]
            labels = ["G1", "G2", "Predicted G3"]

            ax.bar(labels, grades)
            ax.set_ylim(0, 20)
            ax.set_ylabel("Grade")
            ax.set_title("Student Academic Performance")
            ax.grid(axis="y", alpha=0.3)

            st.pyplot(fig)
            plt.close(fig)

            report = pd.DataFrame({
                "G1": [G1],
                "G2": [G2],
                "Predicted G3": [prediction]
            })

            st.download_button(
                label="📥 Download Prediction Report",
                data=report.to_csv(index=False),
                file_name="student_prediction.csv",
                mime="text/csv"
            )

            st.caption(
                "Predictions are estimates based on the trained "
                "model and should not be treated as definitive "
                "assessments of academic ability."
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")


elif page == "About Project":

    st.title("📖 About This Project")

    st.write("""
    Student Academic Performance Prediction is a
    Machine Learning project designed to estimate
    students' final academic grades using personal,
    family, academic and social information.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Scikit-learn
    - Streamlit
    - Joblib
    """)

    st.subheader("Machine Learning")

    st.write("""
    The application loads a previously trained machine
    learning model and uses it to predict the final grade G3.
    """)

    st.info(
        "Developed as a Machine Learning portfolio project."
    )