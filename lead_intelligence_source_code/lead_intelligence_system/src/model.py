"""Train, compare, calibrate and explain lead conversion models."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, brier_score_loss)
from sklearn.utils.class_weight import compute_sample_weight
from .data import build_preprocessor, feature_columns


def train_models(df):
    X = df[feature_columns()].copy()
    y = df["converted"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=220, max_depth=12,
            min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
    }
    trained, metrics = {}, []
    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        raw_prob = pipe.predict_proba(X_test)[:, 1]
        pred = (raw_prob >= 0.5).astype(int)
        metrics.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, raw_prob),
            "Brier score": brier_score_loss(y_test, raw_prob)})
        trained[name] = pipe
    best_name = max(metrics, key=lambda x: x["ROC-AUC"])["Model"]
    best = trained[best_name]
    # Calibrate probabilities on a held-out calibration subset, separate from test set.
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_train, y_train, test_size=0.2,
                                                   random_state=17, stratify=y_train)
    calibrated_base = Pipeline([("prep", build_preprocessor()),
        ("model", candidates[best_name])])
    calibrated_base.fit(X_fit, y_fit)
    calibrated = CalibratedClassifierCV(calibrated_base, method="sigmoid", cv="prefit")
    calibrated.fit(X_cal, y_cal)
    calibrated_prob = calibrated.predict_proba(X_test)[:, 1]
    calibrated_pred = (calibrated_prob >= 0.5).astype(int)
    calibrated_metrics = {"Model": best_name + " (calibrated)",
        "Accuracy": accuracy_score(y_test, calibrated_pred),
        "Precision": precision_score(y_test, calibrated_pred, zero_division=0),
        "Recall": recall_score(y_test, calibrated_pred, zero_division=0),
        "F1": f1_score(y_test, calibrated_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, calibrated_prob),
        "Brier score": brier_score_loss(y_test, calibrated_prob)}
    metrics.append(calibrated_metrics)
    return {"models": trained, "best_name": best_name, "model": calibrated,
            "metrics": pd.DataFrame(metrics), "X_test": X_test, "y_test": y_test,
            "test_prob": calibrated_prob, "confusion": confusion_matrix(y_test, calibrated_pred)}


def save_model(model, path="models/lead_model.joblib"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path="models/lead_model.joblib"):
    return joblib.load(path) if Path(path).exists() else None


def explain_prediction(model, row):
    """Transparent local explanation using perturbation against a baseline."""
    features = feature_columns()
    baseline = pd.DataFrame([{ "call_duration_min": 10, "response_time_hours": 24,
        "message_engagement": 2, "enquiry_category": "Retail", "followup_count": 2,
        "days_since_activity": 30, "website_visits": 3, "email_opens": 2,
        "previous_interactions": 4, "preferred_channel": "Email"}])
    base_p = float(model.predict_proba(baseline)[0, 1])
    effects = []
    for col in features:
        changed = baseline.copy()
        changed[col] = row.iloc[0][col]
        delta = float(model.predict_proba(changed)[0, 1]) - base_p
        effects.append({"Feature": col.replace("_", " ").title(), "Impact": delta})
    return pd.DataFrame(effects).sort_values("Impact", key=abs, ascending=False)
