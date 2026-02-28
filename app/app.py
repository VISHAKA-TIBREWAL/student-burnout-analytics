import os
from typing import Dict

import numpy as np
import pandas as pd
import streamlit as st

from model import FEATURE_COLUMNS, RiskPrediction, train_models, predict_risk


@st.cache_resource(show_spinner=True)
def load_artifacts_and_data():
    artifacts, df_full = train_models()
    return artifacts, df_full


def _default_feature_values(df: pd.DataFrame) -> Dict[str, float]:
    means = df[FEATURE_COLUMNS].mean()
    return {k: float(means[k]) for k in FEATURE_COLUMNS}


def _render_global_overview(df: pd.DataFrame):
    st.subheader("Cohort Overview")

    col1, col2, col3 = st.columns(3)

    avg_dropout = df["dropout_probability"].mean() * 100
    high_risk_share = (df["burnout_risk_level"] == "High").mean() * 100
    medium_risk_share = (df["burnout_risk_level"] == "Medium").mean() * 100

    with col1:
        st.metric("Average Dropout Probability", f"{avg_dropout:0.1f}%")
    with col2:
        st.metric("High-Risk Students", f"{high_risk_share:0.1f}%")
    with col3:
        st.metric("Medium-Risk Students", f"{medium_risk_share:0.1f}%")

    st.markdown("### Burnout Risk Distribution")
    risk_counts = df["burnout_risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    st.bar_chart(risk_counts)

    st.markdown("### Behavioural Feature Distributions")
    feature_cols = st.multiselect(
        "Select features to visualise",
        FEATURE_COLUMNS,
        default=FEATURE_COLUMNS,
    )

    if feature_cols:
        st.line_chart(df[feature_cols].rolling(window=25, min_periods=1).mean())


def _render_student_simulator(artifacts, df: pd.DataFrame):
    st.subheader("Student-Level Risk Simulator")
    st.write(
        "Use the sliders below to simulate a student's recent behaviour and see "
        "the predicted burnout risk, dropout probability, key behavioural triggers, "
        "and recommended interventions."
    )

    defaults = _default_feature_values(df)

    with st.form("student_sim_form"):
        c1, c2 = st.columns(2)

        with c1:
            lms_logins = st.slider(
                "LMS logins per week",
                min_value=0.0,
                max_value=30.0,
                value=float(np.clip(defaults["lms_logins_per_week"], 0, 30)),
                step=0.5,
                help="How many times the student logs into the LMS each week.",
            )
            attendance = st.slider(
                "Attendance rate",
                min_value=0.0,
                max_value=1.0,
                value=float(np.clip(defaults["attendance_rate"], 0, 1)),
                step=0.01,
                help="Fraction of classes attended (0 = 0%, 1 = 100%).",
            )
            irregularity = st.slider(
                "Activity irregularity index",
                min_value=0.0,
                max_value=1.0,
                value=float(np.clip(defaults["irregularity_index"], 0, 1)),
                step=0.01,
                help="0 = very regular study pattern, 1 = highly irregular.",
            )

        with c2:
            submission_delay = st.slider(
                "Average submission delay (days)",
                min_value=0.0,
                max_value=10.0,
                value=float(np.clip(defaults["avg_submission_delay_days"], 0, 10)),
                step=0.1,
                help="Average number of days assignments are submitted after the deadline.",
            )
            sentiment = st.slider(
                "Sentiment score from feedback",
                min_value=-1.0,
                max_value=1.0,
                value=float(np.clip(defaults["sentiment_score"], -1, 1)),
                step=0.05,
                help="-1 = very negative, 0 = neutral, 1 = very positive.",
            )

        submitted = st.form_submit_button("Run Risk Assessment")

    if not submitted:
        st.info("Adjust the sliders and click **Run Risk Assessment** to see predictions.")
        return

    features = {
        "lms_logins_per_week": lms_logins,
        "avg_submission_delay_days": submission_delay,
        "attendance_rate": attendance,
        "sentiment_score": sentiment,
        "irregularity_index": irregularity,
    }

    with st.spinner("Computing risk and recommendations..."):
        pred: RiskPrediction = predict_risk(artifacts, features)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Risk Score (0–100)",
            f"{pred.risk_score:0.1f}",
        )
    with col2:
        st.metric(
            "Burnout Risk Level",
            pred.burnout_risk_level,
        )
    with col3:
        st.metric(
            "Dropout Probability",
            f"{pred.dropout_probability * 100:0.1f}%",
        )

    st.markdown("### Academic Disengagement Indicators")
    for ind in pred.disengagement_indicators:
        st.markdown(f"- {ind}")

    st.markdown("### Key Behavioural Triggers")
    for trig in pred.key_triggers:
        st.markdown(f"- {trig}")

    st.markdown("### Recommended Intervention Strategy")
    for rec in pred.recommended_interventions:
        st.markdown(f"- {rec}")


def main():
    st.set_page_config(
        page_title="Student Burnout & Dropout Risk",
        page_icon="📊",
        layout="wide",
    )
    st.title("Early Detection of Student Burnout & Dropout Risk")
    st.caption(
        "Behavioural analytics demo: predicts burnout risk, dropout probability, "
        "and suggests interventions based on LMS and engagement patterns."
    )

    artifacts, df_full = load_artifacts_and_data()

    tab1, tab2 = st.tabs(["Cohort Analytics", "Student Risk Simulator"])

    with tab1:
        _render_global_overview(df_full)

    with tab2:
        _render_student_simulator(artifacts, df_full)


if __name__ == "__main__":
    main()

