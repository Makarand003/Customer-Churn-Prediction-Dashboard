"""Train the Telco customer churn model and save reusable artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/Telco_Customer_Churn.csv")
MODEL_DIR = Path("models")
TARGET = "Churn"
DROP_COLUMNS = ["customerID"]


def load_data(path: Path) -> pd.DataFrame:
    """Load the raw churn dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Put the CSV in data/ or pass --data-path."
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known data quality issues and encode the target."""
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned = cleaned.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    cleaned[TARGET] = cleaned[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return cleaned


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split cleaned data into encoded features and the target column."""
    features = df.drop(columns=[TARGET] + DROP_COLUMNS)
    target = df[TARGET]
    encoded_features = pd.get_dummies(features, drop_first=False)
    return encoded_features, target


def split_data(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create 60/20/20 train, validation, and test splits."""
    x_train, x_temp, y_train, y_temp = train_test_split(
        features,
        target,
        test_size=0.40,
        random_state=42,
        stratify=target,
    )
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )
    return x_train, x_valid, x_test, y_train, y_valid, y_test


def scale_splits(
    x_train: pd.DataFrame, x_valid: pd.DataFrame, x_test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit the scaler on training data only, then transform all splits."""
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_valid_scaled = scaler.transform(x_valid)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_valid_scaled, x_test_scaled, scaler


def train_model(x_train_scaled: np.ndarray, y_train: pd.Series) -> GradientBoostingClassifier:
    """Oversample the training data and fit Gradient Boosting."""
    sampler = RandomOverSampler(random_state=42)
    x_train_balanced, y_train_balanced = sampler.fit_resample(x_train_scaled, y_train)

    model = GradientBoostingClassifier(random_state=42)
    model.fit(x_train_balanced, y_train_balanced)
    return model


def evaluate_model(
    model: GradientBoostingClassifier,
    x_train_scaled: np.ndarray,
    x_valid_scaled: np.ndarray,
    x_test_scaled: np.ndarray,
    y_train: pd.Series,
    y_valid: pd.Series,
    y_test: pd.Series,
) -> dict[str, object]:
    """Calculate the practical metrics I use to sanity-check the model."""
    valid_probs = model.predict_proba(x_valid_scaled)[:, 1]
    valid_preds = model.predict(x_valid_scaled)
    test_probs = model.predict_proba(x_test_scaled)[:, 1]
    test_preds = model.predict(x_test_scaled)

    cv_scores = cross_val_score(
        model,
        np.vstack([x_train_scaled, x_valid_scaled]),
        pd.concat([y_train, y_valid]),
        cv=5,
        scoring="f1",
    )

    report = classification_report(y_test, test_preds, output_dict=True)

    return {
        "train_accuracy": accuracy_score(y_train, model.predict(x_train_scaled)),
        "validation_accuracy": accuracy_score(y_valid, valid_preds),
        "validation_log_loss": log_loss(y_valid, valid_probs),
        "validation_precision": precision_score(y_valid, valid_preds),
        "validation_recall": recall_score(y_valid, valid_preds),
        "validation_f1": f1_score(y_valid, valid_preds),
        "test_accuracy": accuracy_score(y_test, test_preds),
        "test_log_loss": log_loss(y_test, test_probs),
        "test_precision": precision_score(y_test, test_preds),
        "test_recall": recall_score(y_test, test_preds),
        "test_f1": f1_score(y_test, test_preds),
        "test_classification_report": report,
        "cv_f1_scores": cv_scores.tolist(),
        "cv_f1_mean": float(cv_scores.mean()),
        "cv_f1_std": float(cv_scores.std()),
    }


def save_artifacts(
    model: GradientBoostingClassifier,
    scaler: StandardScaler,
    feature_columns: list[str],
    metrics: dict[str, object],
    model_dir: Path,
) -> None:
    """Save everything the app needs at prediction time."""
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "churn_model.joblib")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    joblib.dump(feature_columns, model_dir / "feature_columns.joblib")
    joblib.dump(metrics, model_dir / "metrics.joblib")


def run_pipeline(data_path: Path, model_dir: Path) -> dict[str, object]:
    """Run the full training pipeline from raw CSV to saved model."""
    raw_df = load_data(data_path)
    cleaned_df = clean_data(raw_df)
    features, target = build_feature_matrix(cleaned_df)
    x_train, x_valid, x_test, y_train, y_valid, y_test = split_data(features, target)
    x_train_scaled, x_valid_scaled, x_test_scaled, scaler = scale_splits(
        x_train, x_valid, x_test
    )
    model = train_model(x_train_scaled, y_train)
    metrics = evaluate_model(
        model,
        x_train_scaled,
        x_valid_scaled,
        x_test_scaled,
        y_train,
        y_valid,
        y_test,
    )
    save_artifacts(model, scaler, list(features.columns), metrics, model_dir)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the churn prediction model.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = run_pipeline(args.data_path, args.model_dir)
    print("Training complete. Key metrics:")
    print(f"Validation accuracy: {results['validation_accuracy']:.3f}")
    print(f"Validation log loss: {results['validation_log_loss']:.3f}")
    print(f"Test accuracy: {results['test_accuracy']:.3f}")
    print(f"Test log loss: {results['test_log_loss']:.3f}")
    print(f"Test precision: {results['test_precision']:.3f}")
    print(f"Test recall: {results['test_recall']:.3f}")
    print(f"Test F1-score: {results['test_f1']:.3f}")
    print(f"CV F1 mean: {results['cv_f1_mean']:.3f}")
