# Customer Churn Prediction Dashboard

This project builds an end-to-end churn analysis and prediction dashboard for the Telco Customer Churn dataset. The business goal is simple: help a telecom team understand which customers are more likely to leave, then score an individual customer profile before a retention action is planned.

I treated this as a practical first pass rather than a perfectly tuned ML system. The project includes a notebook for exploration, a repeatable training script, saved model artifacts, and a Streamlit app for KPIs, charts, and live prediction.

## Project Structure

```text
Customer Churn Prediction Dashboard/
|-- app.py
|-- train.py
|-- requirements.txt
|-- README.md
|-- HELP_GUIDE.md
|-- data/
|   |-- Telco_Customer_Churn.csv
|-- models/
|   |-- churn_model.joblib
|   |-- scaler.joblib
|   |-- feature_columns.joblib
|   |-- metrics.joblib
|-- notebooks/
|   |-- Churn_Analysis.ipynb
```

The dataset is not bundled with the project. Put `Telco_Customer_Churn.csv` inside the `data/` folder before running the dashboard or notebook.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

## Train The Model

```bash
python train.py
```

If your CSV is somewhere else, pass the path directly:

```bash
python train.py --data-path "C:\Users\Makarand\Downloads\Telco_Customer_Churn.csv"
```

Training saves the model, fitted scaler, feature column order, and metrics in `models/`.

## Run The Dashboard

```bash
streamlit run app.py
```

The dashboard has three pages:

- `Overview`: customer KPIs and a compact model performance snapshot.
- `Exploratory Analysis`: interactive churn charts and feature importance.
- `Predict Churn`: a customer input form that returns churn/stay and a probability score.

## Key Findings

The strongest churn signals were the ones I would expect in a subscription business:

- Month-to-month contract customers churn much more than one-year or two-year customers.
- Short-tenure customers are risky, especially when their monthly charges are high.
- Customers without OnlineSecurity or TechSupport tend to churn more often.
- Fiber optic customers show higher churn in this dataset. I would not read that as "fiber is bad"; it may be mixed with price, expectations, or service quality.
- Senior citizens have a higher churn rate, but I would be careful using that directly in a retention policy without a fairness and compliance review.

## Model Performance

The workflow uses:

- `TotalCharges` conversion to numeric and missing-row cleanup.
- `Churn` encoded as `0/1`.
- One-hot encoding for categorical variables.
- `60/20/20` train, validation, and test split.
- `StandardScaler` fitted only on the training split.
- `RandomOverSampler` applied only to the training split.
- `GradientBoostingClassifier` as the baseline model.

After training, the exact metrics are stored in `models/metrics.joblib`. The script reports accuracy, log loss, precision, recall, F1-score, and cross-validation F1. I care about F1 and recall here because a churn model that misses too many churners is not very useful for retention work.

## Deployment

For Streamlit Community Cloud or a similar service:

1. Push the project files to a repository.
2. Add `Telco_Customer_Churn.csv` to `data/` in the deployment environment.
3. Run `python train.py` once so the `models/` artifacts exist.
4. Set the Streamlit entry point to `app.py`.

For a more production-like setup, I would version the model artifacts, validate the input schema, and monitor prediction drift. This version is intentionally lighter because it is meant to be understandable and easy to run.

## Limitations And Next Steps

The model uses oversampling, which can help recall but may make probabilities less calibrated. Before using the scores for real retention offers, I would test calibration and tune the decision threshold based on the cost of an offer versus the cost of losing a customer.

Next time I would also compare Gradient Boosting with a calibrated logistic model and a tuned tree ensemble. The current model is a strong baseline, but it is not the final word.
