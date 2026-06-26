# Help Guide

This guide explains how the churn project works from raw CSV to dashboard prediction. I wrote it for a junior data scientist who knows Python and basic ML, but wants to understand every moving part without guessing.

## End-To-End Workflow

The full flow is:

1. Put `Telco_Customer_Churn.csv` in `data/`.
2. Load the CSV in the notebook, training script, or dashboard.
3. Convert `TotalCharges` from text to numeric.
4. Drop the few rows where `TotalCharges` cannot be converted.
5. Encode `Churn` as `0` for stayed and `1` for churned.
6. Explore churn patterns with distributions, grouped churn rates, box plots, and scatter plots.
7. Drop `customerID` before modeling because it is an identifier, not a behavior signal.
8. One-hot encode categorical features.
9. Split the data into train, validation, and test sets using `60/20/20`.
10. Fit `StandardScaler` on the training split only.
11. Transform validation, test, and future prediction rows with that same fitted scaler.
12. Apply `RandomOverSampler` only to the training split.
13. Train `GradientBoostingClassifier`.
14. Evaluate accuracy, log loss, precision, recall, F1-score, cross-validation F1, and overfitting.
15. Save the model, scaler, feature columns, and metrics with `joblib`.
16. Load the saved artifacts in Streamlit.
17. Recreate the same feature layout for a customer entered in the app.
18. Use `scaler.transform()` and `model.predict_proba()` to return churn probability.

The biggest thing to watch is preprocessing consistency. The app loads the saved scaler and never refits it. That is important because a scaler fitted on one dashboard row would produce meaningless values.

## Data Flow

Raw data starts as `data/Telco_Customer_Churn.csv`. The training pipeline cleans it, builds the feature matrix, splits it, scales it, oversamples the training rows, and fits the model. Four artifacts are saved:

- `models/churn_model.joblib`: trained `GradientBoostingClassifier`.
- `models/scaler.joblib`: fitted `StandardScaler`.
- `models/feature_columns.joblib`: exact training column order after one-hot encoding.
- `models/metrics.joblib`: validation, test, and cross-validation metrics.

The dashboard uses the same CSV for charts. For prediction, the form creates one raw customer row. That row is one-hot encoded, reindexed to match `feature_columns.joblib`, transformed with `scaler.joblib`, and scored by `churn_model.joblib`.

## Notebook: `notebooks/Churn_Analysis.ipynb`

The notebook follows the same logic as the script, but it keeps the analysis visible. Here is the cell-by-cell guide.

### Cell 1: Project Title

This markdown cell introduces the notebook. It explains that the work covers cleaning, EDA, modeling, overfitting checks, and artifact saving.

### Cell 2: Imports

This cell imports `Path`, `joblib`, numerical libraries, plotting libraries, oversampling, the Gradient Boosting model, metrics, split helpers, and `StandardScaler`. It also sets a Seaborn theme and expands pandas column display. I keep this all together so the rest of the notebook reads cleanly.

### Cell 3: Paths And Target

`DATA_PATH` points to `../data/Telco_Customer_Churn.csv`, `MODEL_DIR` points to `../models`, and `TARGET` is set to `Churn`. If the notebook is moved, this is the first place I would check.

### Cell 4: Load Data

`pd.read_csv(DATA_PATH)` loads the raw CSV into `df`. `df.head()` shows the first five rows. I always like doing this before cleaning because changed column names or a bad delimiter show up quickly.

### Cell 5: Shape And Data Types

This prints row count, column count, and `df.info()`. The practical thing to notice is that `TotalCharges` often appears as object/text even though it should be numeric.

### Cell 6: Cleaning

`clean_df = df.copy()` protects the raw dataframe.

`pd.to_numeric(..., errors="coerce")` converts valid `TotalCharges` values and turns invalid blanks into missing values.

`missing_total_charges` counts how many rows failed conversion.

`dropna(subset=["TotalCharges"])` removes those rows.

`clean_df[TARGET].map({"No": 0, "Yes": 1}).astype(int)` converts the label into a binary target. I chose dropping here because the missing count is very small. In a real company project, I would still ask why those total charges were blank.

### Cell 7: Target Distribution

This plots stayed versus churned counts and prints class percentages. The churn class is smaller, which is why the modeling section uses oversampling.

### Cell 8: Gender Distribution

This count plot checks the gender split. It is mostly a sanity and fairness-aware view. I would avoid making retention decisions based on gender unless there was a very clear legal and business reason.

### Cell 9: Senior Citizen Percentage

This calculates the percentage of senior and non-senior customers. It is easier to read as a percentage than as raw counts because the senior group is smaller.

### Cell 10: Tenure By Contract

This histogram compares tenure across contract types. Month-to-month customers tend to have shorter tenure, which helps explain their higher churn.

### Cell 11: Correlation With Churn

This selects numeric columns and calculates correlation with `Churn`. It is a quick first look, not a full explanation. Correlation misses many categorical effects until after one-hot encoding.

### Cell 12: Service Usage Charts

This creates a 3x3 grid for phone, internet, security, backup, protection, support, and streaming services. I found this view helpful because support/security services often behave like engagement signals.

### Cell 13: Churn Rate By Contract

This groups by `Contract` and plots average churn. Since `Churn` is `0/1`, the mean is the churn rate. This is one of the clearest business charts in the project.

### Cell 14: Churn Rate By Seniority

This groups by `SeniorCitizen` and calculates churn rate. It is useful for understanding the data, but I would be careful using seniority as an actioning rule.

### Cell 15: Box Plots

This compares `tenure`, `MonthlyCharges`, and `TotalCharges` by churn outcome. Box plots are good here because they show medians, ranges, and outliers without overcomplicating the view.

### Cell 16: Scatter Plot

This plots tenure against monthly charges and colors by churn. The pattern is not perfectly separated, but short-tenure and higher-charge customers stand out.

### Cell 17: Feature Engineering

`features = clean_df.drop(columns=[TARGET, "customerID"])` removes the label and ID.

`target = clean_df[TARGET]` keeps the target separately.

`pd.get_dummies(features, drop_first=False)` one-hot encodes categorical columns. I kept all dummy levels because the dashboard alignment becomes easier to reason about, and tree-based models can handle the redundancy.

### Cell 18: Train, Validation, Test Split

The first `train_test_split` keeps 60% for training and 40% as temporary data.

The second split divides the temporary data into equal validation and test sets.

`stratify` keeps the churn ratio similar across splits. That matters because churn is imbalanced.

### Cell 19: Scaling

`StandardScaler()` is created.

`fit_transform(x_train)` fits on training data and transforms it.

`transform(x_valid)` and `transform(x_test)` reuse the training scaler. This avoids leakage. Gradient Boosting does not strictly need scaling, but the project requirement includes it, and keeping a saved scaler makes the app consistent.

### Cell 20: Oversampling

`RandomOverSampler(random_state=42)` creates a sampler.

`fit_resample(x_train_scaled, y_train)` balances only the training split.

Validation and test are untouched. That is important because evaluation should reflect the real churn distribution.

### Cell 21: Model Training

`GradientBoostingClassifier(random_state=42)` creates the model.

`model.fit(...)` trains it on the oversampled training set. I used this as a strong baseline rather than tuning many parameters upfront.

### Cell 22: Evaluation Metrics

`predict_proba` returns churn probabilities.

`predict` returns class labels at the default `0.5` threshold.

The metrics dictionary stores accuracy, log loss, precision, recall, and F1-score for validation and test. Log loss matters because the dashboard shows risk probability, not just a class.

### Cell 23: Classification Report

`classification_report` prints precision, recall, and F1 for both stayed and churned classes. I usually check the churned row first because that is the business action class.

### Cell 24: Cross-Validation

`cross_val_score` runs five-fold CV using F1. This is a stability check. It does not replace the test set, but it helps spot whether performance is unusually dependent on one split.

### Cell 25: Overfitting Check

This compares train, validation, and test accuracy. If training accuracy is much higher than validation/test, the model is probably overfitting. Here I mainly want the gap to stay reasonable.

### Cell 26: Feature Importance

This builds a dataframe from `model.feature_importances_` and plots the top ten. I treat these as directional signals, not causal proof.

### Cell 27: Save Artifacts

`MODEL_DIR.mkdir(...)` ensures the model folder exists.

The cell adds train accuracy, classification report, and CV scores to the metrics dictionary.

`joblib.dump(...)` saves the trained model, fitted scaler, feature columns, and metrics. The feature column list is especially important because one-hot encoded dashboard input must match the training layout exactly.

## `train.py` Guide

`"""Train the Telco customer churn model and save reusable artifacts."""` states the file purpose.

`from __future__ import annotations` keeps type hints flexible.

The imports bring in command-line parsing, paths, artifact saving, arrays/dataframes, oversampling, the classifier, metrics, splitting, and scaling.

`DATA_PATH = Path("data/Telco_Customer_Churn.csv")` sets the default CSV location.

`MODEL_DIR = Path("models")` sets the default artifact folder.

`TARGET = "Churn"` avoids repeating the target string.

`DROP_COLUMNS = ["customerID"]` marks ID fields that should not be modeled.

`load_data(path)` checks whether the CSV exists and reads it. The custom error message is there because missing data is the most common setup issue.

`clean_data(df)` copies the dataframe, converts `TotalCharges`, drops failed conversions, and maps `Churn` to integers. It returns a clean dataframe without changing the original.

`build_feature_matrix(df)` separates features and target, drops `customerID`, and one-hot encodes all categorical fields.

`split_data(features, target)` creates the `60/20/20` split. It uses stratification so churn proportions stay similar.

`scale_splits(x_train, x_valid, x_test)` fits `StandardScaler` on training data only and transforms all three splits.

`train_model(x_train_scaled, y_train)` applies `RandomOverSampler` to training data and fits `GradientBoostingClassifier`.

`evaluate_model(...)` creates probabilities and predictions, calculates accuracy/log loss/precision/recall/F1, runs cross-validation F1, and returns a metrics dictionary.

`save_artifacts(...)` creates the model directory and saves `churn_model.joblib`, `scaler.joblib`, `feature_columns.joblib`, and `metrics.joblib`.

`run_pipeline(data_path, model_dir)` is the main orchestration function. It calls load, clean, encode, split, scale, train, evaluate, and save in order.

`parse_args()` allows custom `--data-path` and `--model-dir` values from the terminal.

The `if __name__ == "__main__":` block runs the pipeline and prints the key metrics. This keeps the file useful both as a command-line script and as an importable module.

## `app.py` Guide

The opening docstring says the file is a Streamlit dashboard.

The imports load `Path`, `joblib`, `pandas`, Plotly Express, and Streamlit.

`DATA_PATH`, `MODEL_DIR`, and `TARGET` define where the app reads data and model artifacts.

`st.set_page_config(...)` sets the page title and wide layout.

The CSS block styles Streamlit metric cards and the sidebar. I kept it light because the app should feel like a data product, not a marketing page.

`load_raw_data()` reads the dataset. If the file is missing, the app shows a clear error and stops.

`clean_dashboard_data(df)` converts `TotalCharges`, drops missing rows, and creates `ChurnFlag`. This mirrors the training cleanup needed for charts.

`load_artifacts()` loads the saved model, scaler, feature columns, and metrics. It uses `st.cache_resource` so the files are not loaded again on every widget change.

`metric_card(label, value, helper)` wraps `st.metric`. It keeps the overview section tidy.

`overview_tab(df, metrics)` calculates total customers, churn rate, average tenure, and average monthly charges. It also shows model metrics from the saved metrics file.

`exploratory_tab(df, model, feature_columns)` builds Plotly charts for contract churn, tenure distribution, monthly charges by churn, monthly charges versus tenure, and top ten feature importances.

`build_customer_input(df)` creates the prediction form. Dropdown options come from the dataset, which reduces the chance of entering categories the model never saw.

Inside the form, categorical fields use `selectbox`, numeric fields use sliders, and `st.form_submit_button` prevents prediction from rerunning on every small input change.

The `input_data` dataframe uses the same raw feature names as training. It does not include `customerID` because the model did not train on it.

`align_input(input_data, feature_columns)` one-hot encodes the single-row input and reindexes it to the saved feature list. Missing dummy columns are filled with zero.

`predict_tab(df, model, scaler, feature_columns)` builds the form, checks for submission, aligns the input, calls `scaler.transform()`, and then calls `model.predict_proba()`.

The prediction threshold is `0.5`. In a real retention workflow, I would tune that threshold around campaign costs.

`main()` loads data and artifacts, creates sidebar navigation, and routes to the selected tab.

The final `if __name__ == "__main__":` block runs the dashboard when Streamlit executes the script.

## Extending The Project

To add a new dataset column, add it to the CSV and rerun `python train.py`. If the feature should be controlled by the user, add a widget for it in `build_customer_input()`.

To try a new model, update `train_model()` in `train.py`. Keep the saved artifact names the same unless you also update `app.py`.

To improve evaluation, add a confusion matrix, calibration curve, and threshold analysis. In my experience, threshold tuning is usually where churn models become more useful to the business.

To deploy more safely, add schema validation before prediction. Right now the app assumes the CSV has the same columns as the Telco dataset.

## Practical Caveats

This is a dashboard-ready baseline, not a full ML platform. It does not include model monitoring, drift detection, automated retraining, or model versioning. Oversampling also changes the training distribution, so probability calibration should be checked before using these scores for real offers.

One thing I would change next time is threshold selection. A customer with 42% churn probability might still be worth contacting if the retention offer is cheap. A fixed `0.5` threshold is easy to explain, but it is rarely the best business threshold.
