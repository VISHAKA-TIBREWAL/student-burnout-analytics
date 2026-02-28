from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_simulation import load_dataset


DATA_CSV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "students_behaviour.csv"
)

FEATURE_COLUMNS = [
    "lms_logins_per_week",
    "avg_submission_delay_days",
    "attendance_rate",
    "sentiment_score",
    "irregularity_index",
]


@dataclass
class RiskPrediction:
    risk_score: float  # 0–100
    burnout_risk_level: str  # Low / Medium / High
    dropout_probability: float  # 0–1
    disengagement_indicators: List[str]
    key_triggers: List[str]
    recommended_interventions: List[str]


@dataclass
class RiskModelArtifacts:
    scaler: StandardScaler
    dropout_model: LogisticRegression
    feature_means: pd.Series


def train_models() -> Tuple[RiskModelArtifacts, pd.DataFrame]:
    """
    Train a simple dropout probability model on the synthetic dataset.
    Returns model artifacts and the full dataset for dashboard use.
    """
    full_df, features_df = load_dataset(DATA_CSV_PATH)

    X = features_df.values
    y = full_df["dropout_label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, _ = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=200, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)

    artifacts = RiskModelArtifacts(
        scaler=scaler,
        dropout_model=model,
        feature_means=features_df.mean(),
    )
    return artifacts, full_df


def _risk_band_from_probability(p: float) -> Tuple[float, str]:
    """
    Map dropout probability to (risk_score 0–100, burnout band).
    """
    p = float(np.clip(p, 0.0, 1.0))
    score = p * 100.0
    if score >= 70:
        band = "High"
    elif score >= 40:
        band = "Medium"
    else:
        band = "Low"
    return score, band


def _compute_disengagement_indicators(features: Dict[str, float]) -> List[str]:
    """
    Simple rule-based flags explaining academic disengagement.
    """
    indicators: List[str] = []

    if features["lms_logins_per_week"] < 4:
        indicators.append("Low LMS engagement (logins per week well below typical).")

    if features["avg_submission_delay_days"] > 2.0:
        indicators.append("Chronic late submissions (average delay > 2 days).")

    if features["attendance_rate"] < 0.75:
        indicators.append("Low class attendance (< 75%).")
    elif features["attendance_rate"] < 0.6:
        indicators.append("Severe attendance issues (< 60%).")

    if features["sentiment_score"] < -0.2:
        indicators.append("Negative sentiment in feedback (possible frustration/burnout).")
    elif features["sentiment_score"] < 0.0:
        indicators.append("Slightly negative sentiment in feedback.")

    if features["irregularity_index"] > 0.7:
        indicators.append("Highly irregular study/activity patterns.")
    elif features["irregularity_index"] > 0.5:
        indicators.append("Moderately irregular study/activity patterns.")

    if not indicators:
        indicators.append("No strong disengagement indicators detected; behaviour appears relatively stable.")

    return indicators


def _compute_key_triggers(
    features: Dict[str, float], feature_means: pd.Series, model: LogisticRegression
) -> List[str]:
    """
    Approximate "key triggers" by estimating per-feature contribution:
    (x - mean) * coefficient (in log-odds space), then take top 3.
    """
    coefs = model.coef_[0]
    deltas = []
    for i, name in enumerate(FEATURE_COLUMNS):
        delta = (features[name] - float(feature_means[name])) * coefs[i]
        deltas.append((name, delta))

    # Sort by absolute impact descending
    deltas_sorted = sorted(deltas, key=lambda x: abs(x[1]), reverse=True)
    top = deltas_sorted[:3]

    trigger_texts: List[str] = []
    for name, impact in top:
        direction = "increasing" if impact > 0 else "reducing"
        if name == "lms_logins_per_week":
            desc = f"Lower-than-average LMS logins are {direction} dropout risk."
        elif name == "avg_submission_delay_days":
            desc = f"Submission delays compared to peers are {direction} dropout risk."
        elif name == "attendance_rate":
            desc = f"Attendance rate relative to cohort is {direction} dropout risk."
        elif name == "sentiment_score":
            desc = f"Sentiment in feedback vs peers is {direction} dropout risk."
        elif name == "irregularity_index":
            desc = f"Study/activity irregularity vs peers is {direction} dropout risk."
        else:
            desc = f"{name} is {direction} dropout risk."
        trigger_texts.append(desc)

    return trigger_texts


def _recommend_interventions(
    risk_band: str, indicators: List[str]
) -> List[str]:
    """
    Map risk band + indicators into concrete, human-readable interventions.
    """
    interventions: List[str] = []

    if risk_band == "Low":
        interventions.append(
            "Send positive reinforcement with suggestions to maintain existing study habits."
        )
        interventions.append(
            "Offer optional workshops on advanced skills or career development to keep motivation high."
        )
    elif risk_band == "Medium":
        interventions.append(
            "Schedule a brief academic advisor check-in to discuss study strategies and workload."
        )
        interventions.append(
            "Recommend time-management and planning workshop, focusing on assignment pacing."
        )
        interventions.append(
            "Share targeted online resources (LMS modules, recordings) to close emerging gaps."
        )
    else:  # High
        interventions.append(
            "Trigger an at-risk alert to the academic advisor with a summary of key behavioural issues."
        )
        interventions.append(
            "Proactively schedule a 1:1 meeting to review workload, personal challenges, and support options."
        )
        interventions.append(
            "Offer referral to counselling / wellbeing services and peer mentoring programmes."
        )

    # Enrich based on indicators
    joined = " ".join(indicators).lower()
    if "late submissions" in joined or "delay" in joined:
        interventions.append(
            "Provide an assignment planning template and set intermediate milestones before due dates."
        )
    if "attendance" in joined:
        interventions.append(
            "Review timetable clashes or commuting issues; explore hybrid or recorded options where possible."
        )
    if "sentiment" in joined or "negative" in joined:
        interventions.append(
            "Invite anonymous qualitative feedback on course pain points and address quick wins visibly."
        )
    if "irregular" in joined:
        interventions.append(
            "Encourage creation of a weekly routine with consistent study blocks and breaks."
        )

    # De-duplicate while preserving order
    seen = set()
    unique_interventions = []
    for it in interventions:
        if it not in seen:
            seen.add(it)
            unique_interventions.append(it)

    return unique_interventions


def predict_risk(
    artifacts: RiskModelArtifacts,
    features: Dict[str, float],
) -> RiskPrediction:
    """
    Run a full student-level risk assessment from raw feature values.
    """
    # Ensure consistent feature ordering
    x_vec = np.array([[features[col] for col in FEATURE_COLUMNS]], dtype=float)
    x_scaled = artifacts.scaler.transform(x_vec)
    dropout_prob = float(artifacts.dropout_model.predict_proba(x_scaled)[0, 1])

    risk_score, risk_band = _risk_band_from_probability(dropout_prob)
    indicators = _compute_disengagement_indicators(features)
    triggers = _compute_key_triggers(features, artifacts.feature_means, artifacts.dropout_model)
    interventions = _recommend_interventions(risk_band, indicators)

    return RiskPrediction(
        risk_score=risk_score,
        burnout_risk_level=risk_band,
        dropout_probability=dropout_prob,
        disengagement_indicators=indicators,
        key_triggers=triggers,
        recommended_interventions=interventions,
    )


if __name__ == "__main__":
    artifacts, df_full = train_models()
    example = {
        "lms_logins_per_week": 3.0,
        "avg_submission_delay_days": 3.0,
        "attendance_rate": 0.65,
        "sentiment_score": -0.3,
        "irregularity_index": 0.75,
    }
    result = predict_risk(artifacts, example)
    print(result)
