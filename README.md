# Customer Churn Prediction Dashboard

An end-to-end machine learning project for analyzing customer churn and predicting churn risk from individual customer profiles. I built this around the Telco Customer Churn dataset to practice the full workflow: data cleaning, exploratory analysis, model training, evaluation, artifact saving, and dashboard deployment with Streamlit.

The main idea is to give a retention team a quick way to understand churn patterns and test customer scenarios without digging through notebooks every time.

## Dashboard Preview

### Overview

![Overview dashboard](assets/screenshots/overview.png)

### Exploratory Analysis

![Exploratory analysis page](assets/screenshots/exploratory-analysis.png)

### Churn Prediction Form

![Prediction form](assets/screenshots/predict-churn.png)

## What This Project Covers

- Cleaned the Telco churn dataset and handled the `TotalCharges` data quality issue.
- Built exploratory charts for churn patterns across contracts, tenure, monthly charges, seniority, and services.
- Encoded categorical variables using one-hot encoding.
- Used a `60/20/20` train, validation, and test split.
- Applied `StandardScaler` consistently across train, validation, test, and dashboard inputs.
- Used `RandomOverSampler` to reduce the impact of class imbalance during training.
- Trained a `GradientBoostingClassifier` as the baseline model.
- Saved reusable model artifacts with `joblib`.
- Built a Streamlit dashboard with KPI cards, Plotly charts, feature importance, and live churn prediction.

## Tech Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Imbalanced-learn
- Plotly
- Streamlit
- Joblib

## Project Structure

```text
Customer-Churn-Prediction-Dashboard/
|-- app.py
|-- train.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- .gitkeep
|-- models/
|   |-- churn_model.joblib
|   |-- scaler.joblib
|   |-- feature_columns.joblib
|   |-- metrics.joblib
|-- notebooks/
|   |-- Churn_Analysis.ipynb
|-- assets/
|   |-- screenshots/
```

The dataset is not included in the repository. Add `Telco_Customer_Churn.csv` inside the `data/` folder before running the project.

## Model Performance

The current Gradient Boosting model produced the following results on the held-out test set:

| Metric | Score |
|---|---:|
| Test Accuracy | 0.754 |
| Test Log Loss | 0.486 |
| Test Precision | 0.524 |
| Test Recall | 0.810 |
| Test F1-score | 0.637 |
| Cross-validation F1 Mean | 0.577 |

I paid extra attention to recall because, in a churn problem, missing likely churners can be more expensive than flagging a few stable customers. The model is not perfect, but it is a useful baseline for a dashboard-driven churn workflow.

## Key Findings

- Month-to-month customers showed the highest churn rate.
- Short-tenure customers were more likely to churn, especially when monthly charges were higher.
- Customers without support or security services had noticeably higher churn risk.
- Fiber optic customers showed higher churn in this dataset, though I would investigate pricing and service experience before treating that as a direct cause.
- Senior citizen customers had a higher churn rate, but I would be careful using that directly for business action without a fairness review.

## How To Run Locally

Clone the repository:

```bash
git clone https://github.com/Makarand003/Customer-Churn-Prediction-Dashboard.git
cd Customer-Churn-Prediction-Dashboard
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset here:

```text
data/Telco_Customer_Churn.csv
```

Train the model:

```bash
python train.py
```

Run the dashboard:

```bash
streamlit run app.py
```

## Dashboard Pages

The dashboard has three main sections:

- `Overview`: shows total customers, churn rate, average tenure, average monthly charges, and model metrics.
- `Exploratory Analysis`: shows interactive charts for churn by contract, tenure distribution, monthly charges, and top feature importances.
- `Predict Churn`: accepts customer details and returns a churn/stay prediction with churn probability.

## Notes And Improvements

This is a solid baseline project, but there are a few things I would improve next:

- Tune the decision threshold based on business cost.
- Add probability calibration before using the scores in a real retention campaign.
- Compare Gradient Boosting with tuned XGBoost, Random Forest, and Logistic Regression.
- Add model monitoring if the dashboard were used beyond a demo or portfolio setting.
- Add input validation for production-style deployment.

## Repository Status

The project is ready to run locally once the dataset is added to `data/`. Model artifacts are already included so the Streamlit app can load quickly, but retraining is available through `train.py`.
