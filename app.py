"""Streamlit dashboard for customer churn exploration and prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


DATA_PATH = Path("data/Telco_Customer_Churn.csv")
MODEL_DIR = Path("models")
TARGET = "Churn"


st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d9e2ec;
        border-radius: 8px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
    }
    div[data-testid="stMetricLabel"] p {
        color: #52616b;
        font-weight: 600;
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid #d9e2ec;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the dataset used by the dashboard charts."""
    if not path.exists():
        st.error("Dataset not found. Place Telco_Customer_Churn.csv inside the data folder.")
        st.stop()
    return pd.read_csv(path)


@st.cache_data
def clean_dashboard_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same basic cleaning used during training."""
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned = cleaned.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    cleaned["ChurnFlag"] = cleaned[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return cleaned


@st.cache_resource
def load_artifacts(model_dir: Path = MODEL_DIR):
    """Load the trained model, fitted scaler, columns, and metrics."""
    try:
        model = joblib.load(model_dir / "churn_model.joblib")
        scaler = joblib.load(model_dir / "scaler.joblib")
        feature_columns = joblib.load(model_dir / "feature_columns.joblib")
        metrics = joblib.load(model_dir / "metrics.joblib")
    except FileNotFoundError:
        st.error("Model artifacts are missing. Run `python train.py` first.")
        st.stop()
    return model, scaler, feature_columns, metrics


def metric_card(label: str, value: str, helper: str) -> None:
    st.metric(label=label, value=value, help=helper)


def overview_tab(df: pd.DataFrame, metrics: dict[str, object]) -> None:
    st.title("Customer Churn Prediction Dashboard")
    st.caption("Churn health, exploration, and customer-level risk scoring in one place.")

    total_customers = len(df)
    churn_rate = df["ChurnFlag"].mean()
    avg_tenure = df["tenure"].mean()
    avg_monthly_charges = df["MonthlyCharges"].mean()

    cols = st.columns(4)
    with cols[0]:
        metric_card("Total Customers", f"{total_customers:,}", "Rows after basic cleaning")
    with cols[1]:
        metric_card("Churn Rate", f"{churn_rate:.1%}", "Share of customers who churned")
    with cols[2]:
        metric_card("Average Tenure", f"{avg_tenure:.1f} months", "Mean customer tenure")
    with cols[3]:
        metric_card(
            "Avg Monthly Charges",
            f"${avg_monthly_charges:,.2f}",
            "Average monthly bill",
        )

    st.subheader("Model snapshot")
    model_cols = st.columns(4)
    with model_cols[0]:
        st.metric("Validation Accuracy", f"{metrics['validation_accuracy']:.3f}")
    with model_cols[1]:
        st.metric("Test Accuracy", f"{metrics['test_accuracy']:.3f}")
    with model_cols[2]:
        st.metric("Test Log Loss", f"{metrics['test_log_loss']:.3f}")
    with model_cols[3]:
        st.metric("Test F1-score", f"{metrics['test_f1']:.3f}")

    st.write(
        "Month-to-month contracts, higher monthly charges, short tenure, and missing "
        "support/security services tend to show up as the strongest churn signals."
    )


def exploratory_tab(df: pd.DataFrame, model, feature_columns: list[str]) -> None:
    st.title("Exploratory Analysis")
    st.caption("The charts here stay close to the questions I would ask before acting on churn scores.")

    contract_fig = px.bar(
        df.groupby("Contract", as_index=False)["ChurnFlag"].mean(),
        x="Contract",
        y="ChurnFlag",
        text_auto=".1%",
        labels={"ChurnFlag": "Churn Rate"},
        title="Churn rate by contract type",
        color="Contract",
    )
    contract_fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(contract_fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        tenure_fig = px.histogram(
            df,
            x="tenure",
            color="Contract",
            nbins=30,
            barmode="overlay",
            title="Tenure distribution by contract",
        )
        st.plotly_chart(tenure_fig, use_container_width=True)
    with right:
        charge_fig = px.box(
            df,
            x=TARGET,
            y="MonthlyCharges",
            color=TARGET,
            title="Monthly charges by churn outcome",
        )
        st.plotly_chart(charge_fig, use_container_width=True)

    scatter_fig = px.scatter(
        df,
        x="tenure",
        y="MonthlyCharges",
        color=TARGET,
        opacity=0.65,
        title="Monthly charges vs tenure",
    )
    st.plotly_chart(scatter_fig, use_container_width=True)

    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False).head(10)
    importance_fig = px.bar(
        importance.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Top 10 model feature importances",
    )
    st.plotly_chart(importance_fig, use_container_width=True)


def build_customer_input(df: pd.DataFrame) -> pd.DataFrame:
    st.subheader("Customer details")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", sorted(df["gender"].dropna().unique()))
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", sorted(df["Partner"].dropna().unique()))
            dependents = st.selectbox("Dependents", sorted(df["Dependents"].dropna().unique()))
            tenure = st.slider("Tenure", 0, int(df["tenure"].max()), 12)
        with col2:
            phone_service = st.selectbox("Phone Service", sorted(df["PhoneService"].dropna().unique()))
            multiple_lines = st.selectbox("Multiple Lines", sorted(df["MultipleLines"].dropna().unique()))
            internet_service = st.selectbox("Internet Service", sorted(df["InternetService"].dropna().unique()))
            online_security = st.selectbox("Online Security", sorted(df["OnlineSecurity"].dropna().unique()))
            online_backup = st.selectbox("Online Backup", sorted(df["OnlineBackup"].dropna().unique()))
        with col3:
            device_protection = st.selectbox("Device Protection", sorted(df["DeviceProtection"].dropna().unique()))
            tech_support = st.selectbox("Tech Support", sorted(df["TechSupport"].dropna().unique()))
            streaming_tv = st.selectbox("Streaming TV", sorted(df["StreamingTV"].dropna().unique()))
            streaming_movies = st.selectbox("Streaming Movies", sorted(df["StreamingMovies"].dropna().unique()))
            contract = st.selectbox("Contract", sorted(df["Contract"].dropna().unique()))

        col4, col5, col6 = st.columns(3)
        with col4:
            paperless_billing = st.selectbox("Paperless Billing", sorted(df["PaperlessBilling"].dropna().unique()))
        with col5:
            payment_method = st.selectbox("Payment Method", sorted(df["PaymentMethod"].dropna().unique()))
        with col6:
            monthly_charges = st.slider(
                "Monthly Charges",
                float(df["MonthlyCharges"].min()),
                float(df["MonthlyCharges"].max()),
                float(df["MonthlyCharges"].median()),
            )
            total_charges = st.slider(
                "Total Charges",
                float(df["TotalCharges"].min()),
                float(df["TotalCharges"].max()),
                float(df["TotalCharges"].median()),
            )

        submitted = st.form_submit_button("Predict churn risk")

    input_data = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )
    return input_data, submitted


def align_input(input_data: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    encoded = pd.get_dummies(input_data, drop_first=False)
    return encoded.reindex(columns=feature_columns, fill_value=0)


def predict_tab(df: pd.DataFrame, model, scaler, feature_columns: list[str]) -> None:
    st.title("Predict Churn")
    st.caption("This uses the saved training scaler. The app does not refit preprocessing on form input.")
    input_data, submitted = build_customer_input(df)

    if submitted:
        aligned_input = align_input(input_data, feature_columns)
        scaled_input = scaler.transform(aligned_input)
        probability = model.predict_proba(scaled_input)[0, 1]
        prediction = "Churn" if probability >= 0.5 else "Stay"

        if prediction == "Churn":
            st.error(f"Prediction: {prediction}")
        else:
            st.success(f"Prediction: {prediction}")
        st.metric("Churn probability", f"{probability:.1%}")


def main() -> None:
    raw_df = load_raw_data()
    df = clean_dashboard_data(raw_df)
    model, scaler, feature_columns, metrics = load_artifacts()

    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Exploratory Analysis", "Predict Churn"],
    )

    if page == "Overview":
        overview_tab(df, metrics)
    elif page == "Exploratory Analysis":
        exploratory_tab(df, model, feature_columns)
    else:
        predict_tab(df, model, scaler, feature_columns)


if __name__ == "__main__":
    main()
