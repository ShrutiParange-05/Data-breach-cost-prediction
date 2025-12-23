import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ------------------------------------------------
# Page setup
# ------------------------------------------------
st.set_page_config(page_title="Data Breach Cost Predictor", layout="centered")

st.title("Data Breach Cost Predictor")
st.write(
    "Estimate the potential financial impact of a data breach (in million USD) "
    "based on breach size, detection time, and security posture."
)

st.markdown("---")

# ------------------------------------------------
# 1. Synthetic data + model
# ------------------------------------------------
@st.cache_resource
def train_model(n_samples: int = 5000):
    np.random.seed(7)

    # Features
    records_exposed = np.random.randint(1_000, 1_000_000, n_samples)           # number of records
    detection_time_days = np.random.randint(10, 400, n_samples)               # days to detect/contain
    industry_risk = np.random.randint(0, 4, n_samples)                        # 0=low, 3=very high
    has_ir_plan = np.random.randint(0, 2, n_samples)                          # incident response plan (0/1)
    has_zero_trust = np.random.randint(0, 2, n_samples)                       # zero trust program (0/1)

    df = pd.DataFrame(
        {
            "records_exposed": records_exposed,
            "detection_time_days": detection_time_days,
            "industry_risk": industry_risk,
            "has_ir_plan": has_ir_plan,
            "has_zero_trust": has_zero_trust,
        }
    )

    # Target: breach cost in million USD
    # Rough intuition based on industry reports:
    # - more records and slower detection increase cost
    # - high-risk industries (healthcare, finance) pay more
    # - IR plan and zero-trust reduce cost
    noise = np.random.normal(0, 0.5, n_samples)
    cost_million = (
        np.log1p(records_exposed) * 0.25
        + detection_time_days * 0.01
        + industry_risk * 0.8
        - has_ir_plan * 0.7
        - has_zero_trust * 0.6
        + 2.0  # base cost
        + noise
    )

    # clamp to min 0.5 and max 20M for realism
    cost_million = np.clip(cost_million, 0.5, 20.0)
    df["breach_cost_million"] = cost_million

    X = df[
        [
            "records_exposed",
            "detection_time_days",
            "industry_risk",
            "has_ir_plan",
            "has_zero_trust",
        ]
    ]
    y = df["breach_cost_million"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
    }

    coef_df = pd.DataFrame(
        {
            "Feature": X.columns,
            "Coefficient": model.coef_,
        }
    ).sort_values("Coefficient", key=abs, ascending=False)

    return model, metrics, coef_df


model, metrics, coef_df = train_model()

# ------------------------------------------------
# 2. User inputs
# ------------------------------------------------
st.subheader("Step 1: Enter breach and environment details")

col1, col2 = st.columns(2)

with col1:
    records_exposed = st.number_input(
        "Estimated number of records exposed",
        min_value=1_000,
        max_value=5_000_000,
        value=50_000,
        step=1_000,
        help="Include customers, employees, and any personal or sensitive records."
    )
    detection_time_days = st.number_input(
        "Time to detect and contain (days)",
        min_value=1,
        max_value=500,
        value=200,
        help="Number of days from breach start until detection and containment."
    )

with col2:
    industry_risk = st.selectbox(
        "Industry risk level",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "0 - Low (small org / low sensitivity)",
            1: "1 - Medium",
            2: "2 - High (tech, retail, etc.)",
            3: "3 - Very High (healthcare, finance)",
        }[x],
        help="Higher risk industries tend to face higher breach costs."
    )
    has_ir_plan = st.selectbox(
        "Formal incident response plan in place?",
        options=[1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )
    has_zero_trust = st.selectbox(
        "Zero trust architecture implemented?",
        options=[1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

st.markdown("---")

# ------------------------------------------------
# 3. Analyze button
# ------------------------------------------------
st.subheader("Step 2: Estimate breach cost")
analyze = st.button("Estimate cost")

if analyze:
    X_input = np.array(
        [[records_exposed, detection_time_days, industry_risk, has_ir_plan, has_zero_trust]]
    )
    pred_cost = float(model.predict(X_input)[0])
    pred_cost = float(np.clip(pred_cost, 0.5, 20.0))

    st.markdown("## Estimated breach impact")

    col_main, col_bar = st.columns([1, 3])
    with col_main:
        st.metric(
            label="Estimated breach cost (USD million)",
            value=f"{pred_cost:.2f} M"
        )

        if pred_cost > 10:
            band = "Severe"
        elif pred_cost > 5:
            band = "High"
        elif pred_cost > 2:
            band = "Moderate"
        else:
            band = "Low"

        st.write(f"Risk band: **{band}**")
        st.caption("Low: < 2M | Moderate: 2–5M | High: 5–10M | Severe: > 10M")

    with col_bar:
        st.progress(int(min(pred_cost, 20) * 5))  # 0–20M mapped to 0–100

    # ------------------------------------------------
    # 4. Local explanation (rule-based)
    # ------------------------------------------------
    st.markdown("### Why this cost estimate?")

    reasons = []

    if records_exposed >= 500_000:
        reasons.append("Large number of records exposed significantly increases notification and legal costs.")
    elif records_exposed <= 20_000:
        reasons.append("Relatively small breach size reduces notification and legal overhead.")

    if detection_time_days > 200:
        reasons.append("Long detection time increases investigation, containment, and regulatory risk.")
    elif detection_time_days < 60:
        reasons.append("Short detection time helps limit attacker dwell time and damage.")

    if industry_risk >= 2:
        reasons.append("High‑risk industry typically faces higher fines, legal exposure, and customer churn.")
    else:
        reasons.append("Lower‑risk industry reduces regulatory pressure and reputational damage.")

    if has_ir_plan == 1:
        reasons.append("Having an incident response plan in place helps reduce chaos and cost.")
    else:
        reasons.append("Lack of an incident response plan usually increases coordination and recovery costs.")

    if has_zero_trust == 1:
        reasons.append("Zero trust controls can limit lateral movement and data exfiltration scope.")
    else:
        reasons.append("No zero trust architecture may allow wider access for attackers once inside.")

    for r in reasons:
        st.markdown(f"- {r}")

    # ------------------------------------------------
    # 5. Model view (coefficients + metrics)
    # ------------------------------------------------
    st.markdown("### Model details (on synthetic training data)")

    col_m1, col_m2 = st.columns([1, 2])
    with col_m1:
        st.write(f"R² score: {metrics['r2']:.3f}")
        st.write(f"Mean absolute error: {metrics['mae']:.2f} M USD")

    with col_m2:
        st.dataframe(coef_df.reset_index(drop=True), hide_index=True)

    st.markdown("### Assumptions and limitations")
    st.write(
        "- This is a simplified linear model trained on synthetic data, not real breach cases.\n"
        "- It captures basic patterns from public reports: more records, longer detection, and high‑risk industries increase cost; "
        "incident response and zero trust reduce cost.\n"
        "- Real breach costs depend on many other factors: legal environment, insurance, PR response, and specific attack details."
    )

else:
    st.info("Fill in the breach details above and click “Estimate cost” to see the predicted financial impact.")

