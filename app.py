"""Streamlit app: Detecting Sleep Disorders from Sleep Patterns.

Run locally:  streamlit run app.py
"""
from functools import partial

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_FILE = "Sleep_health_and_lifestyle_dataset.csv"

FEATURES = ["Gender", "Age", "Occupation", "Sleep Duration", "Quality of Sleep", "Physical Activity Level",
            "Stress Level", "BMI Category", "Blood Pressure", "Heart Rate", "Daily Steps"]
NUMERIC = ["Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level", "Stress Level",
           "Heart Rate", "Daily Steps", "Systolic", "Diastolic"]
CATEGORICAL = ["Gender", "Occupation", "BMI Category"]
CLASSES = ["None", "Insomnia", "Sleep Apnea"]

NEXT_STEP = {"Sleep Apnea": "Refer for a sleep study and follow up on blood pressure.",
             "Insomnia": "Refer for an insomnia assessment; review sleep habits and stress.",
             "None": "No disorder flagged. Re-screen if symptoms appear."}


def clean(data):
    """Same preprocessing as the notebook."""
    d = data.copy()
    d["BMI Category"] = d["BMI Category"].replace({"Normal Weight": "Normal"})
    rare = ["Manager", "Sales Representative", "Scientist", "Software Engineer"]
    d["Occupation"] = d["Occupation"].replace(rare, "Other")
    bp = d["Blood Pressure"].str.split("/", expand=True).astype(int)
    d["Systolic"], d["Diastolic"] = bp[0], bp[1]
    return d.drop(columns=["Blood Pressure"])


@st.cache_resource
def load_model():
    """Train the final model from the notebook (tuned k-NN) on all the data.

    Training at startup takes about a second and avoids pickle version mismatches
    between Colab and Streamlit Cloud.
    """
    df = pd.read_csv(DATA_FILE, keep_default_na=False)
    X, y = clean(df[FEATURES]), df["Sleep Disorder"]
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    model = Pipeline([
        ("prep", prep),
        ("select", SelectKBest(partial(mutual_info_classif, random_state=SEED), k=14)),
        ("model", KNeighborsClassifier(n_neighbors=15, weights="uniform")),
    ])
    model.fit(X, y)
    return model, y.reset_index(drop=True)


model, y_all = load_model()

# ---------------- Page ----------------
st.set_page_config(page_title="Sleep Disorder Detector", page_icon="🌙", layout="centered")
st.title("🌙 Sleep Disorder Detector")
st.write("Predicts **None**, **Insomnia** or **Sleep Apnea** from sleep, lifestyle and health data, "
         "using a tuned k-Nearest Neighbors model (macro-F1 ≈ 0.86).")

# ---------------- Inputs ----------------
st.sidebar.header("Enter a person's details")
gender = st.sidebar.radio("Gender", ["Female", "Male"], horizontal=True)
age = st.sidebar.slider("Age", 18, 80, 48)
occupation = st.sidebar.selectbox(
    "Occupation", ["Accountant", "Doctor", "Engineer", "Lawyer", "Nurse", "Salesperson", "Teacher", "Other"], index=4)
bmi_category = st.sidebar.selectbox("BMI category", ["Normal", "Overweight", "Obese"], index=1)

st.sidebar.subheader("Sleep")
sleep_duration = st.sidebar.slider("Sleep duration (hours)", 3.0, 11.0, 6.5, 0.1)
quality_of_sleep = st.sidebar.slider("Quality of sleep (1–10)", 1, 10, 6)

st.sidebar.subheader("Lifestyle")
physical_activity = st.sidebar.slider("Physical activity (minutes/day)", 0, 150, 60, 5)
daily_steps = st.sidebar.slider("Daily steps", 0, 20000, 6000, 500)
stress_level = st.sidebar.slider("Stress level (1–10)", 1, 10, 6)

st.sidebar.subheader("Vitals")
c1, c2 = st.sidebar.columns(2)
systolic = c1.number_input("Systolic BP", 80, 200, 130)
diastolic = c2.number_input("Diastolic BP", 50, 130, 85)
heart_rate = st.sidebar.slider("Resting heart rate (bpm)", 40, 120, 72)

person = {"Gender": gender, "Age": age, "Occupation": occupation, "Sleep Duration": sleep_duration,
          "Quality of Sleep": quality_of_sleep, "Physical Activity Level": physical_activity,
          "Stress Level": stress_level, "BMI Category": bmi_category,
          "Blood Pressure": f"{systolic}/{diastolic}", "Heart Rate": heart_rate, "Daily Steps": daily_steps}

# ---------------- Prediction ----------------
row = clean(pd.DataFrame([person]))
probs = pd.Series(model.predict_proba(row)[0], index=model.classes_).reindex(CLASSES)
label, conf = probs.idxmax(), probs.max()

st.subheader("Prediction")
icon = {"None": "✅", "Insomnia": "😴", "Sleep Apnea": "🫁"}[label]
m1, m2 = st.columns(2)
m1.metric("Result", f"{icon} {label}")
m2.metric("Confidence", f"{conf:.0%}")

if conf <= 0.6:
    st.warning("Uncertain prediction: a clinician should review this case.")

st.write("**Probability for each class**")
for cls in CLASSES:
    st.progress(float(probs[cls]), text=f"{cls}: {probs[cls]:.0%}")

st.info(f"**Suggested next step:** {NEXT_STEP[label]}")

# k-NN explains itself: what did the 15 most similar people have?
_, idx = model.named_steps["model"].kneighbors(model[:-1].transform(row))
neighbours = y_all.iloc[idx[0]].value_counts().reindex(CLASSES, fill_value=0)
with st.expander("Why this prediction?"):
    st.write("The model looks at the **15 most similar people** in the training data and counts their diagnoses:")
    st.bar_chart(neighbours)

with st.expander("Entered details"):
    st.dataframe(pd.DataFrame([person]).T.rename(columns={0: "Value"}).astype(str))

st.caption("Course project demo. Trained on the synthetic Kaggle *Sleep Health and Lifestyle* dataset "
           "(374 rows, ~109 unique people). Not a medical diagnosis. The model leans on occupation and "
           "gender patterns in this dataset and misses many atypical cases.")
