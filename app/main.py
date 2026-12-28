import streamlit as st
from prediction_helper import predict


# Page Configuration
st.set_page_config(
    page_title="Lauki Finance | Credit Risk",
    page_icon="📊",
    layout="centered",
)


# Currency Label
CURRENCY = "Rs."


# Custom CSS
st.markdown("""
<style>

    .block-container {
        padding-top: 3.5rem;
        padding-bottom: 2rem;
    }

    .brand {
        color: #0d9488;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.12em;
    }

    .stButton button[kind="primary"] {
        background: #0f766e;
        border-color: #0f766e;
        color: white;
        border-radius: 8px;
        font-weight: 600;
    }

    .stButton button[kind="primary"]:hover {
        background: #115e59;
        border-color: #115e59;
        color: white;
    }

</style>

<div class="brand">LAUKI FINANCE</div>

""", unsafe_allow_html=True)


# Main Heading
st.header("Credit risk prediction", anchor=False)


# ==============================
# Applicant Details
# ==============================

st.markdown("**Applicant details**")

c1, c2, c3 = st.columns(3)

age = c1.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=28,
    step=1
)

income = c2.number_input(
    f"Income ({CURRENCY})",
    min_value=0,
    value=1200000
)

residence_type = c3.selectbox(
    "Residence",
    ["Owned", "Rented", "Mortgage"]
)


# ==============================
# Loan Details
# ==============================

st.markdown("**Loan details**")

c1, c2, c3, c4 = st.columns(4)

loan_amount = c1.number_input(
    f"Loan amount ({CURRENCY})",
    min_value=0,
    value=2560000
)

loan_tenure_months = c2.number_input(
    "Term (months)",
    min_value=0,
    value=36,
    step=1
)

loan_purpose = c3.selectbox(
    "Purpose",
    ["Education", "Home", "Auto", "Personal"]
)

loan_type = c4.selectbox(
    "Loan type",
    ["Unsecured", "Secured"]
)


# Loan to Income Ratio
loan_to_income_ratio = loan_amount / income if income > 0 else 0

st.caption(
    f"Loan-to-income ratio: **{loan_to_income_ratio:.2f}**"
)


# ==============================
# Credit History
# ==============================

st.markdown("**Credit history**")

c1, c2, c3, c4 = st.columns(4)

avg_dpd_per_delinquency = c1.number_input(
    "Avg. days past due",
    min_value=0,
    value=20
)

delinquency_ratio = c2.number_input(
    "Delinquency (%)",
    min_value=0,
    max_value=100,
    value=30,
    step=1
)

credit_utilization_ratio = c3.number_input(
    "Credit usage (%)",
    min_value=0,
    max_value=100,
    value=30,
    step=1
)

num_open_accounts = c4.number_input(
    "Open loan accounts",
    min_value=1,
    max_value=4,
    value=2,
    step=1
)


# ==============================
# Calculate Risk
# ==============================

if st.button(
    "Calculate risk",
    type="primary",
    use_container_width=True
):

    # Model Prediction
    probability, credit_score, rating = predict(
        age,
        income,
        loan_amount,
        loan_tenure_months,
        avg_dpd_per_delinquency,
        delinquency_ratio,
        credit_utilization_ratio,
        num_open_accounts,
        residence_type,
        loan_purpose,
        loan_type
    )


    # Dynamic Rating Colors
    colors = {
        "poor": "red",
        "fair": "orange",
        "average": "orange",
        "good": "green",
        "very good": "green",
        "excellent": "green"
    }

    rating = str(rating).strip()

    color = colors.get(rating.lower())

    rating_text = f":{color}[{rating}]" if color else rating


    # ==============================
    # Prediction Result Box
    # ==============================

    with st.container(border=True):

        c1, c2, c3 = st.columns(3)

        c1.metric(
            label="Default probability",
            value=f"{probability:.2%}"
        )

        c2.metric(
            label="Credit score",
            value=credit_score
        )

        c3.metric(
            label="Rating",
            value=rating_text
        )

