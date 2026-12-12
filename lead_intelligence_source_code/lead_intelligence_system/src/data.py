"""Synthetic interaction data generation and leakage-safe preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

CATEGORIES = ["Software", "Education", "Healthcare", "Finance", "Retail", "Real Estate"]
CHANNELS = ["Phone", "Email", "WhatsApp", "Website", "Social Media"]


def generate_dataset(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    call_duration = rng.gamma(2.2, 3.5, n).clip(0, 45)
    response_time = rng.lognormal(2.6, 0.8, n).clip(1, 240)
    message_engagement = rng.poisson(3.2, n).clip(0, 25)
    followups = rng.poisson(2.5, n).clip(0, 15)
    days_since_activity = rng.integers(0, 181, n)
    enquiry = rng.choice(CATEGORIES, n)
    channel = rng.choice(CHANNELS, n)
    website_visits = rng.poisson(4, n).clip(0, 40)
    email_opens = rng.poisson(2, n).clip(0, 30)
    previous_interactions = rng.poisson(5, n).clip(0, 40)
    # Conversion is generated from observed interaction features only.
    logit = (-2.0 + 0.055 * call_duration - 0.012 * response_time
             + 0.19 * message_engagement + 0.16 * followups
             - 0.018 * days_since_activity + 0.075 * website_visits
             + 0.055 * email_opens + 0.025 * previous_interactions
             + np.where(enquiry == "Software", 0.35, 0)
             + np.where(enquiry == "Education", 0.18, 0))
    probability = 1 / (1 + np.exp(-logit))
    converted = rng.binomial(1, probability)
    df = pd.DataFrame({
        "lead_id": [f"LD{i+1:05d}" for i in range(n)],
        "call_duration_min": call_duration.round(1),
        "response_time_hours": response_time.round(1),
        "message_engagement": message_engagement,
        "enquiry_category": enquiry,
        "followup_count": followups,
        "days_since_activity": days_since_activity,
        "website_visits": website_visits,
        "email_opens": email_opens,
        "previous_interactions": previous_interactions,
        "preferred_channel": channel,
        "converted": converted,
    })
    return df


def load_or_create_data(path="data/leads.csv", n=6000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return pd.read_csv(path)
    df = generate_dataset(n=n)
    df.to_csv(path, index=False)
    return df


def build_preprocessor():
    numeric = ["call_duration_min", "response_time_hours", "message_engagement",
               "followup_count", "days_since_activity", "website_visits",
               "email_opens", "previous_interactions"]
    categorical = ["enquiry_category", "preferred_channel"]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric_pipe, numeric),
                              ("cat", categorical_pipe, categorical)])


def feature_columns():
    return ["call_duration_min", "response_time_hours", "message_engagement",
            "enquiry_category", "followup_count", "days_since_activity",
            "website_visits", "email_opens", "previous_interactions",
            "preferred_channel"]
