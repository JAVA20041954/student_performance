
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("student_data.csv")

model = load_model()
df = load_data()

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #1e3a8a;
}
.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.title("🎓 Student Performance Prediction")
st.write("### Machine Learning Based Academic Performance Estimation")

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Average Performance", f"{df['Performance_Index'].mean():.2f}")
col3.metric("Maximum Performance", f"{df['Performance_Index'].max():.2f}")

st.divider()

st.subheader("📝 Enter Student Details")

left, right = st.columns(2)

with left:
    hours = st.slider("Hours Studied", 1, 12, 5)

    previous = st.slider(
        "Previous Scores",
        0, 100, 70
    )

    sleep = st.slider(
        "Sleep Hours",
        1, 12, 7
    )

with right:
    activities = st.selectbox(
        "Extracurricular Activities",
        ["Yes", "No"]
    )

    papers = st.slider(
        "Sample Question Papers Practiced",
        0, 20, 5
    )

st.divider()

if st.button("🚀 Predict Performance"):

    input_data = pd.DataFrame([{
        "Hours_Studied": hours,
        "Previous_Scores": previous,
        "Extracurricular_Activities": activities,
        "Sleep_Hours": sleep,
        "Sample_Question_Papers_Practiced": papers
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("📊 Prediction Result")

    st.metric(
        "Predicted Performance Index",
        f"{prediction:.2f} / 100"
    )

    st.progress(min(max(float(prediction) / 100, 0), 1))

    if prediction >= 75:
        st.success("Excellent predicted performance! 🌟")
    elif prediction >= 50:
        st.info("Moderate predicted performance.")
    else:
        st.warning("Predicted performance needs improvement.")

    st.caption(
        "Prediction is an estimate from a model trained on synthetic data."
    )

st.divider()

st.subheader("📈 Dataset Overview")

st.dataframe(df.head(10), use_container_width=True)

st.subheader("📊 Performance Distribution")

st.bar_chart(
    df["Performance_Index"].value_counts(
        bins=10
    ).sort_index()
)

st.divider()

st.caption("Student Performance Prediction | Random Forest Regression")
