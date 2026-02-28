import os
from typing import Tuple

import numpy as np
import pandas as pd


RANDOM_SEED = 42
DEFAULT_N_STUDENTS = 800


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_synthetic_student_data(
    n_students: int = DEFAULT_N_STUDENTS, random_state: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Generate a synthetic dataset capturing key behavioural signals:
    - lms_logins_per_week
    - avg_submission_delay_days
    - attendance_rate
    - sentiment_score
    - irregularity_index

    And targets:
    - dropout_label (0/1)
    - dropout_probability (float 0-1, from hidden function)
    - burnout_risk_level (Low/Medium/High from risk score)
    """
    rng = np.random.default_rng(random_state)

    # Base profiles: engaged, average, struggling
    profiles = rng.choice(
        ["engaged", "average", "struggling"], size=n_students, p=[0.35, 0.4, 0.25]
    )

    lms_logins = np.empty(n_students)
    submission_delay = np.empty(n_students)
    attendance = np.empty(n_students)
    sentiment = np.empty(n_students)
    irregularity = np.empty(n_students)

    for i, p in enumerate(profiles):
        if p == "engaged":
            lms_logins[i] = rng.normal(12, 3)
            submission_delay[i] = max(0, rng.normal(0.3, 0.4))
            attendance[i] = np.clip(rng.normal(0.9, 0.05), 0, 1)
            sentiment[i] = np.clip(rng.normal(0.4, 0.3), -1, 1)
            irregularity[i] = np.clip(rng.normal(0.3, 0.15), 0, 1)
        elif p == "average":
            lms_logins[i] = rng.normal(7, 3)
            submission_delay[i] = max(0, rng.normal(1.5, 1.0))
            attendance[i] = np.clip(rng.normal(0.8, 0.08), 0, 1)
            sentiment[i] = np.clip(rng.normal(0.1, 0.4), -1, 1)
            irregularity[i] = np.clip(rng.normal(0.5, 0.2), 0, 1)
        else:  # struggling
            lms_logins[i] = rng.normal(3, 2)
            submission_delay[i] = max(0, rng.normal(3.5, 1.5))
            attendance[i] = np.clip(rng.normal(0.65, 0.12), 0, 1)
            sentiment[i] = np.clip(rng.normal(-0.3, 0.4), -1, 1)
            irregularity[i] = np.clip(rng.normal(0.7, 0.15), 0, 1)

    # Clip to sane ranges
    lms_logins = np.clip(lms_logins, 0, 30)
    submission_delay = np.clip(submission_delay, 0, 10)

    # Hidden linear risk function: lower engagement/attendance/sentiment
    # and higher delays/irregularity -> higher risk.
    logits = (
        -0.18 * lms_logins
        + 0.4 * submission_delay
        - 2.0 * attendance
        - 1.0 * sentiment
        + 1.4 * irregularity
        + 1.0  # bias
    )

    true_dropout_prob = _sigmoid(logits)

    # Sample dropout label from Bernoulli
    rng_binom = np.random.default_rng(random_state + 7)
    dropout_label = rng_binom.binomial(1, true_dropout_prob)

    # Map probability to burnout risk bands
    risk_score = true_dropout_prob * 100
    burnout_level = np.where(
        risk_score >= 70, "High", np.where(risk_score >= 40, "Medium", "Low")
    )

    df = pd.DataFrame(
        {
            "student_id": np.arange(1, n_students + 1),
            "profile_segment": profiles,
            "lms_logins_per_week": np.round(lms_logins, 1),
            "avg_submission_delay_days": np.round(submission_delay, 1),
            "attendance_rate": np.round(attendance, 3),
            "sentiment_score": np.round(sentiment, 3),
            "irregularity_index": np.round(irregularity, 3),
            "dropout_label": dropout_label,
            "dropout_probability": np.round(true_dropout_prob, 4),
            "risk_score": np.round(risk_score, 1),
            "burnout_risk_level": burnout_level,
        }
    )

    return df


def ensure_dataset(csv_path: str, n_students: int = DEFAULT_N_STUDENTS) -> pd.DataFrame:
    """
    Load dataset from `csv_path` if present; otherwise generate and save it.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    df = generate_synthetic_student_data(n_students=n_students)
    df.to_csv(csv_path, index=False)
    return df


def load_dataset(csv_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience wrapper returning:
    - full_df: entire dataset
    - features_df: only feature columns for modelling
    """
    full_df = ensure_dataset(csv_path)
    feature_cols = [
        "lms_logins_per_week",
        "avg_submission_delay_days",
        "attendance_rate",
        "sentiment_score",
        "irregularity_index",
    ]
    features_df = full_df[feature_cols].copy()
    return full_df, features_df


if __name__ == "__main__":
    # Simple manual test: generate and save dataset
    csv_target = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "students_behaviour.csv")
    df_out = ensure_dataset(csv_target)
    print(f"Generated dataset with shape: {df_out.shape}")
