# Behavioural Analytics Hackathon – Student Burnout & Dropout Risk

This project is a **behavioural analytics system** that simulates university student behaviour data, trains simple machine learning models, and provides an **interactive dashboard** to:

- Predict **Burnout Risk Level** (Low / Medium / High)
- Estimate **Dropout Probability** (0–100%)
- Surface **Academic Disengagement Indicators**
- Highlight **Key Behavioural Triggers** behind risk
- Recommend a **Targeted Intervention Strategy**

Built for fast demo during a hackathon: everything runs locally using Python and Streamlit.

---

## Features

- **Synthetic student behaviour dataset**
  - LMS login frequency
  - Assignment submission delay pattern
  - Attendance trends
  - Sentiment score from feedback
  - Activity irregularity index
- **ML-based risk scoring**
  - Logistic model for dropout probability
  - Risk score in \[0, 100\] mapped to **Low / Medium / High**
- **Rule-based explainability**
  - Academic disengagement indicators (e.g. low LMS activity, chronic late submissions)
  - Key triggers per student based on feature deviations
- **Actionable recommendations**
  - Tailored interventions by risk band & specific triggers
- **Streamlit dashboard**
  - Global cohort overview
  - Student-level “what-if” simulator using sliders

---

## Project Structure

- `app/`
  - `data_simulation.py` – generates synthetic student behavioural data
  - `model.py` – training and inference utilities (risk score, triggers, interventions)
  - `app.py` – Streamlit dashboard
- `data/`
  - `students_behaviour.csv` – generated dataset (auto-created on first run)
- `requirements.txt` – Python dependencies
- `README.md` – this document

---

## Getting Started (Windows-friendly)

### 1. Create and activate a virtual environment

```bash
cd student-burnout-analytics
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit dashboard

```bash
streamlit run app/app.py
```

Your browser should open automatically at `http://localhost:8501` (or a similar port).

On first run, the app will:

1. Generate a synthetic dataset under `data/students_behaviour.csv`
2. Train a simple model for dropout probability
3. Expose the dashboard to explore cohort statistics and individual risk

---

## How the Analytics Works (High Level)

- **Data simulation**
  - Students are generated with different profiles of engagement, attendance, submission behaviour, sentiment, and irregularity.
  - A hidden “true risk” score is computed from these features and used to derive:
    - **Dropout label** (0/1)
    - **Burnout risk band** (Low / Medium / High)
- **Model**
  - A logistic regression model is trained to predict dropout using the simulated data.
  - Predicted probability is converted to:
    - **Risk Score** = probability × 100
    - **Burnout Risk Level** using thresholds (e.g. Low / Medium / High)
- **Explainability**
  - For each student input, we check which behavioural metrics cross **meaningful thresholds** (e.g. low LMS logins, very low attendance, strongly negative sentiment).
  - The system returns:
    - A list of **academic disengagement indicators**
    - A short list of **key triggers** that contributed most to risk
    - A **recommended intervention plan** (e.g. advisor check-in, time-management workshop, counselling referral)

---

## Demo Flow for Hackathon

1. **Open dashboard** and show **cohort overview**:
   - Distribution of burnout risk levels
   - Average dropout probability
2. Move to **Student Risk Simulator**:
   - Adjust sliders for LMS logins, attendance, delays, sentiment, etc.
   - Show how the **Risk Score, Burnout Level, and Dropout Probability** react.
3. Highlight **Disengagement Indicators & Triggers** the app returns.
4. End with the **Recommended Interventions** section to show that the system leads to **actionable next steps**, not just prediction.

---

## Extending the Project

Ideas to go beyond the baseline:

- Plug in a **real LMS or SIS dataset** instead of synthetic data.
- Add **time-series modelling** of week-by-week behaviour.
- Integrate with **notification systems** (email, Teams, LMS messages) for at-risk students.
- Add role-based views for **faculty, advisors, and administrators**.

