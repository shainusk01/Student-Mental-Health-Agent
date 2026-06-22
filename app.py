import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import random
from datetime import datetime

# ----------------------------------------------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Mental Health Assessment Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------------
# CUSTOM CSS - MODERN PROFESSIONAL UI
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        padding: 1.5rem 0;
    }
    .card {
        background: #ffffff;
        border-radius: 14px;
        padding: 1.5rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
        margin-bottom: 1rem;
    }
    .section-label {
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    .risk-low {
        background: #e6f7ec;
        color: #1a7f4e;
        padding: 0.8rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
    }
    .risk-moderate {
        background: #fff6e0;
        color: #b8860b;
        padding: 0.8rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
    }
    .risk-high {
        background: #fde8e8;
        color: #c0392b;
        padding: 0.8rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
    }
    .metric-box {
        background: #ffffff;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        text-align: center;
    }
    .icon-circle {
        font-size: 1.8rem;
        margin-bottom: 0.5rem;
    }
    .about-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
HISTORY_FILE = "student_history.csv"

COURSE_OPTIONS = [
    'ala', 'banking studies', 'bcs', 'benl', 'biomedical science', 'biotechnology',
    'bit', 'business administration', 'communication', 'cts', 'diploma nursing',
    'diploma tesl', 'econs', 'engin', 'engine', 'engineering', 'enm', 'fiqh',
    'fiqh fatwa', 'human resources', 'human sciences', 'irkhs', 'islamic education',
    'it', 'kenms', 'kirkhs', 'koe', 'kop', 'law', 'laws', 'malcom', 'marine science',
    'mathemathics', 'mhsc', 'nursing', 'pendidikan islam', 'psychology',
    'radiography', 'taasl', 'usuluddin'
]

YEAR_OPTIONS = ['year 1', 'year 2', 'year 3', 'year 4']

CGPA_OPTIONS = ['below 2.00', '2.00 - 2.49', '2.50 - 2.99', '3.00 - 3.49', '3.50 - 4.00']

# Dropdown options shown to the user are plain, readable text labels.
# These are NEVER stored or displayed as 0/1 anywhere in the UI, history,
# or downloaded report. The 0/1 encoding only ever exists momentarily,
# internally, inside build_feature_vector() purely to feed the ML model.
GENDER_OPTIONS = ["Female", "Male"]
MARITAL_STATUS_OPTIONS = ["Single", "Married"]

# ----------------------------------------------------------------------------
# LOAD MODEL, SCALER, FEATURE NAMES
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """Load the trained model, scaler, and feature names from disk."""
    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("feature_names.pkl", "rb") as f:
            feature_names = pickle.load(f)
        return model, scaler, feature_names
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None, None

model, scaler, feature_names = load_artifacts()

# ----------------------------------------------------------------------------
# RULE-BASED AI GUIDANCE ENGINE (replaces external Gemini API call)
# ----------------------------------------------------------------------------
# This generates warm, personalized-feeling advice entirely offline.
# No API key, no internet call, no external dependency required.

_OPENING_LINES = {
    "Low Risk": [
        "You seem to be managing things fairly well right now, and that's worth recognizing.",
        "Things look steady for you at the moment — that's a great place to be.",
        "Your current patterns suggest you're handling student life in a balanced way.",
    ],
    "Moderate Risk": [
        "It looks like you might be carrying a bit more stress than usual right now.",
        "Things seem a little tougher for you at the moment, and that's completely okay to acknowledge.",
        "You may be feeling some extra pressure lately, and it's worth paying attention to that.",
    ],
    "High Risk": [
        "It looks like you may be going through a genuinely difficult time right now.",
        "Things seem quite heavy for you at the moment, and your feelings are valid.",
        "You might be carrying a lot right now, more than usual, and that matters.",
    ],
}

_MIDDLE_LINES = {
    "Low Risk": [
        "Keep doing what's working for you, and stay mindful of new pressures as they come up.",
        "A little consistency in sleep, food, and breaks goes a long way in keeping this steady.",
    ],
    "Moderate Risk": [
        "Small, consistent changes right now can really help before things build up further.",
        "This is a good time to check in with yourself and add a bit more support to your routine.",
    ],
    "High Risk": [
        "Please be gentle with yourself, and know that support is available and worth reaching for.",
        "You don't have to handle this alone, and reaching out now can make a real difference.",
    ],
}

_TIP_BANK = {
    "academic": [
        "Break big assignments into small daily tasks so they feel less overwhelming.",
        "Try the Pomodoro method: 25 minutes focused study, then a 5-minute break.",
        "Talk to your academic advisor if your CGPA is weighing on you — they can help you plan.",
        "Form or join a small study group; explaining topics to others reinforces your own learning.",
    ],
    "sleep": [
        "Aim for 7-8 hours of sleep and try to keep a consistent bedtime, even on weekends.",
        "Avoid screens for 30 minutes before bed; try reading or light stretching instead.",
        "If your mind races at night, jot down your thoughts in a notebook before sleeping.",
    ],
    "social": [
        "Reach out to one friend or family member this week, even just for a short chat.",
        "Consider joining a club or group activity on campus to build a sense of community.",
        "It's okay to say no to social plans when you need rest — protect your energy too.",
    ],
    "physical": [
        "Even a 10-minute walk outside can noticeably lift your mood and energy.",
        "Try gentle movement like stretching or yoga if intense exercise feels like too much right now.",
        "Stay hydrated and try to eat regular meals, even small ones, on busy days.",
    ],
    "mindfulness": [
        "Try a 5-minute breathing exercise when things feel overwhelming: in for 4, hold for 4, out for 4.",
        "Keep a simple gratitude note — write down one good thing about your day before bed.",
        "Give yourself permission to rest without guilt; rest is productive too.",
    ],
    "support": [
        "Your campus counseling center is there for exactly this — booking a session is a sign of strength, not weakness.",
        "Talk to someone you trust about how you're feeling; you don't need to have it all figured out first.",
        "If things feel like too much, please reach out to a counselor or mental health professional soon.",
    ],
}

_CLOSING_LINES = {
    "Low Risk": [
        "Keep checking in with yourself regularly — you're doing better than you might think.",
        "Take care of yourself, and don't hesitate to revisit this assessment whenever you'd like.",
    ],
    "Moderate Risk": [
        "Consider talking to a counselor or someone you trust soon; a little support now can prevent a lot of stress later.",
        "You're noticing this early, which is a great first step — please don't carry it alone.",
    ],
    "High Risk": [
        "Please reach out to your campus counseling center or a mental health professional as soon as you can.",
        "You deserve support right now — please talk to a counselor, a trusted person, or a helpline soon.",
    ],
}


def generate_rule_based_advice(age, gender, course, year, cgpa, risk_level, seed=None):
    """
    Generate personalized mental health advice using a deterministic-but-varied
    rule-based engine. No external API calls — fully offline and instant.
    """
    rng = random.Random(seed)

    opening = rng.choice(_OPENING_LINES[risk_level])
    middle = rng.choice(_MIDDLE_LINES[risk_level])
    closing = rng.choice(_CLOSING_LINES[risk_level])

    # Pick a relevant mix of tip categories
    categories = ["academic", "sleep", "social", "physical", "mindfulness"]
    if risk_level in ("Moderate Risk", "High Risk"):
        categories.append("support")

    chosen_categories = rng.sample(categories, k=min(4, len(categories)))
    if risk_level == "High Risk" and "support" not in chosen_categories:
        chosen_categories[-1] = "support"

    tips = [rng.choice(_TIP_BANK[cat]) for cat in chosen_categories]

    low_cgpa = cgpa in ("below 2.00", "2.00 - 2.49")
    cgpa_note = ""
    if low_cgpa and risk_level != "Low Risk":
        cgpa_note = (
            f" Academic pressure from your current CGPA range ({cgpa}) can add to stress — "
            "remember that grades are one part of your journey, not the whole picture."
        )

    advice = f"""**How you're doing:**
{opening} As a {year} {course.title()} student, it's normal for academic and personal demands to add up.{cgpa_note}

**A few things that might help:**
- {tips[0]}
- {tips[1]}
- {tips[2]}
- {tips[3]}

**One last thing:**
{middle} {closing}
"""
    return advice

# ----------------------------------------------------------------------------
# FEATURE VECTOR CONSTRUCTION
# ----------------------------------------------------------------------------
def build_feature_vector(age, gender, course, year, cgpa, marital_status, feature_names):
    """
    Convert raw user inputs (plain text labels chosen in the dropdowns)
    into a correctly ordered one-hot/binary feature vector for the model.

    NOTE: The 0/1 encoding produced here is purely an internal, momentary
    representation required by the trained scikit-learn model. It is never
    surfaced to the user, never written to history, and never shown in the
    downloaded report — those always use the original text labels
    (e.g. "Male"/"Female", "Single"/"Married").
    """
    # Initialize all features to 0
    input_data = {feature: 0 for feature in feature_names}

    # Numeric feature
    if "age" in input_data:
        input_data["age"] = age

    # Gender (binary encoding: gender_male) - internal only
    if gender == "Male" and "gender_male" in input_data:
        input_data["gender_male"] = 1

    # Course one-hot
    course_col = f"course_{course.lower()}"
    if course_col in input_data:
        input_data[course_col] = 1

    # Year one-hot (year 1 is baseline/dropped column)
    year_col = f"year_{year.lower()}"
    if year_col in input_data:
        input_data[year_col] = 1

    # CGPA one-hot (below 2.00 is baseline/dropped column)
    cgpa_col = f"cgpa_{cgpa.lower()}"
    if cgpa_col in input_data:
        input_data[cgpa_col] = 1

    # Marital status binary - internal only
    if marital_status == "Married" and "marital_status_1" in input_data:
        input_data["marital_status_1"] = 1

    # Build dataframe in correct column order
    feature_df = pd.DataFrame([input_data])[feature_names]
    return feature_df

# ----------------------------------------------------------------------------
# RISK CATEGORY HELPER
# ----------------------------------------------------------------------------
def get_risk_category(risk_score):
    """Convert a numeric risk score (0-1) into a category label."""
    if risk_score < 0.34:
        return "Low Risk", "risk-low"
    elif risk_score < 0.67:
        return "Moderate Risk", "risk-moderate"
    else:
        return "High Risk", "risk-high"

# ----------------------------------------------------------------------------
# HISTORY MANAGEMENT
# ----------------------------------------------------------------------------
def save_to_history(record):
    """Append an assessment record to the CSV history file."""
    df_record = pd.DataFrame([record])
    if os.path.exists(HISTORY_FILE):
        df_record.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
    else:
        df_record.to_csv(HISTORY_FILE, mode="w", header=True, index=False)


def load_history():
    """
    Load the assessment history from the CSV file.
    Handles missing file, empty file, and corrupt/unreadable file cases
    gracefully instead of crashing the app.
    """
    empty_df = pd.DataFrame(columns=[
        "Timestamp", "Age", "Gender", "Course", "Year", "CGPA",
        "Marital_Status", "Risk_Score", "Risk_Category"
    ])

    if not os.path.exists(HISTORY_FILE):
        return empty_df

    # If the file exists but has zero bytes, reading it raises EmptyDataError
    if os.path.getsize(HISTORY_FILE) == 0:
        return empty_df

    try:
        df = pd.read_csv(HISTORY_FILE)
        if df.empty:
            return empty_df
        return df
    except pd.errors.EmptyDataError:
        return empty_df
    except Exception as e:
        st.warning(f"Could not read history file, it may be corrupted: {e}")
        return empty_df

# ----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------------
st.sidebar.markdown('### 🧠 Navigation', unsafe_allow_html=True)
page = st.sidebar.radio("Go to", ["Assessment", "History", "About"], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.info("This tool provides a preliminary screening only and is not a substitute for professional diagnosis.")
st.sidebar.success("💡 AI guidance is generated locally — no API key or internet connection required.")

# ----------------------------------------------------------------------------
# PAGE: ASSESSMENT
# ----------------------------------------------------------------------------
if page == "Assessment":
    st.markdown("""
    <div class="main-header">
        <h4>🧠 AI-Powered Screening</h4>
        <h1>Student Mental Health Assessment</h1>
        <p>A confidential, intelligent screening tool that blends machine learning with
        rule-based guidance to understand your wellbeing and offer personalized,
        supportive advice — instantly, with no external services involved.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">📋 Tell us about yourself</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Gender", GENDER_OPTIONS)
            age = st.number_input("Age", min_value=15, max_value=40, value=20, step=1)
            course = st.selectbox("Course", sorted(COURSE_OPTIONS))

        with col2:
            year = st.selectbox("Year of Study", YEAR_OPTIONS)
            cgpa = st.selectbox("CGPA", CGPA_OPTIONS)
            marital_status = st.selectbox("Marital Status", MARITAL_STATUS_OPTIONS)

        st.markdown('</div>', unsafe_allow_html=True)

        submit = st.button("🔍 Run Assessment", use_container_width=True)

    if submit:
        if model is None or scaler is None or feature_names is None:
            st.error("Model artifacts not loaded. Please check model.pkl, scaler.pkl, and feature_names.pkl.")
        else:
            try:
                # Build feature vector (internal 0/1 encoding happens only here)
                feature_df = build_feature_vector(age, gender, course, year, cgpa, marital_status, feature_names)

                # Scale features
                scaled_features = scaler.transform(feature_df)

                # Predict probability of risk (assumes class 1 = at-risk)
                risk_score = model.predict_proba(scaled_features)[0][1]
                risk_label, risk_css_class = get_risk_category(risk_score)

                st.markdown("---")
                st.markdown('<div class="section-label">📊 Assessment Results</div>', unsafe_allow_html=True)

                res_col1, res_col2 = st.columns([1, 2])
                with res_col1:
                    st.metric("Risk Score", f"{risk_score * 100:.1f}%")
                with res_col2:
                    st.progress(min(max(risk_score, 0.0), 1.0))

                st.markdown(f'<div class="{risk_css_class}">{risk_label}</div>', unsafe_allow_html=True)

                # Save to history — always plain text labels, never 0/1
                record = {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Age": age,
                    "Gender": gender,
                    "Course": course,
                    "Year": year,
                    "CGPA": cgpa,
                    "Marital_Status": marital_status,
                    "Risk_Score": round(risk_score * 100, 2),
                    "Risk_Category": risk_label
                }
                save_to_history(record)

                # Rule-based personalized guidance (no external AI call)
                st.markdown('<div class="section-label">💡 Personalized Guidance</div>', unsafe_allow_html=True)
                with st.spinner("Putting together personalized guidance..."):
                    advice = generate_rule_based_advice(
                        age, gender, course, year, cgpa, risk_label
                    )
                with st.container(border=True):
                    st.markdown(advice)

                # Download report
                report_text = f"""
STUDENT MENTAL HEALTH ASSESSMENT REPORT
========================================

Date: {record['Timestamp']}

Student Profile:
- Age: {age}
- Gender: {gender}
- Course: {course}
- Year of Study: {year}
- CGPA: {cgpa}
- Marital Status: {marital_status}

Assessment Result:
- Risk Score: {risk_score * 100:.1f}%
- Risk Category: {risk_label}

Personalized Advice:
{advice}

Disclaimer: This is a preliminary AI-based screening tool and not a
substitute for professional medical or psychological diagnosis.
"""
                st.download_button(
                    label="📥 Download Report",
                    data=report_text,
                    file_name=f"mental_health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            except Exception as e:
                st.error(f"An error occurred during assessment: {e}")

# ----------------------------------------------------------------------------
# PAGE: HISTORY
# ----------------------------------------------------------------------------
elif page == "History":
    st.markdown("""
    <div class="main-header">
        <h4>📈 Tracking & Insights</h4>
        <h1>Assessment History</h1>
        <p>Review past assessments, monitor trends, and keep track of risk patterns over time.</p>
    </div>
    """, unsafe_allow_html=True)

    history_df = load_history()

    if history_df.empty or "Risk_Score" not in history_df.columns:
        st.info("No assessment history found yet. Complete an assessment to see results here.")
    else:
        total_assessments = len(history_df)
        avg_risk = history_df["Risk_Score"].mean()
        high_risk_cases = len(history_df[history_df["Risk_Category"] == "High Risk"])

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Total Assessments", total_assessments)
            st.markdown('</div>', unsafe_allow_html=True)
        with m2:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Average Risk", f"{avg_risk:.1f}%")
            st.markdown('</div>', unsafe_allow_html=True)
        with m3:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("High Risk Cases", high_risk_cases)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-label">📑 Full History</div>', unsafe_allow_html=True)
        st.dataframe(history_df, use_container_width=True)

        # Clear history option
        if st.button("🗑️ Clear History"):
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
                st.success("History cleared. Please refresh the page.")

# ----------------------------------------------------------------------------
# PAGE: ABOUT
# ----------------------------------------------------------------------------
elif page == "About":
    st.markdown("""
    <div class="main-header">
        <h4>ℹ️ The Project</h4>
        <h1>About This Project</h1>
        <p>An AI-powered companion built to look out for student wellbeing — combining
        machine learning with a built-in guidance engine for thoughtful, personalized support.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <div class="icon-circle">🎯</div>
        <h3>Project Purpose</h3>
        <p>
        The Student Mental Health Assessment Agent is an AI-powered screening tool designed
        to help identify students who may be at risk of mental health challenges such as
        stress, anxiety, or depression. It combines a trained machine learning model with
        a rule-based guidance engine to provide both a quantitative risk score and
        personalized, empathetic advice.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="about-grid">
        <div class="card">
            <div class="icon-circle">⚙️</div>
            <h3>How It Works</h3>
            <ol>
                <li>The student fills in basic demographic and academic information.</li>
                <li>Inputs are converted into a feature vector matching the model's training data.</li>
                <li>Features are scaled using a pre-trained <code>StandardScaler</code>.</li>
                <li>A <b>Logistic Regression</b> model predicts the probability of mental health risk.</li>
                <li>The result is categorized into <b>Low</b>, <b>Moderate</b>, or <b>High</b> risk.</li>
                <li>A built-in <b>rule-based guidance engine</b> generates personalized, supportive advice based on the profile and risk level — entirely offline.</li>
                <li>The assessment is logged to a history file for tracking trends over time.</li>
            </ol>
        </div>
        <div class="card">
            <div class="icon-circle">🧰</div>
            <h3>Technology Stack</h3>
            <ul>
                <li><b>Frontend:</b> Streamlit</li>
                <li><b>Machine Learning:</b> Scikit-learn (Logistic Regression)</li>
                <li><b>Guidance Engine:</b> Built-in rule-based advice generator (no external API)</li>
                <li><b>Data Handling:</b> Pandas, NumPy</li>
                <li><b>Styling:</b> Custom CSS</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <div class="icon-circle">⚠️</div>
        <h3>Disclaimer</h3>
        <p>
        This tool is intended for <b>educational and preliminary screening purposes only</b>.
        It is <b>not</b> a diagnostic tool and should not replace professional medical or
        psychological consultation. If you or someone you know is struggling, please reach
        out to a licensed mental health professional or campus counseling services.
        </p>
    </div>
    """, unsafe_allow_html=True)