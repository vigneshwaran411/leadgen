"""Lead priority, engagement state and reactivation recommendation utilities."""
import pandas as pd


def score_band(probability):
    if probability >= 0.70: return "High"
    if probability >= 0.40: return "Medium"
    return "Low"


def engagement_status(days_since_activity, message_engagement):
    if days_since_activity >= 60 or message_engagement == 0: return "Dormant"
    if days_since_activity >= 30: return "At Risk"
    return "Active"


def recommendation(row, probability):
    status = engagement_status(int(row["days_since_activity"]), int(row["message_engagement"]))
    channel = str(row["preferred_channel"])
    if status == "Dormant":
        return f"Send a short {channel} re-engagement message with a relevant benefit; wait 3 days before one final follow-up."
    if status == "At Risk":
        return f"Use a personalised {channel} check-in, answer the likely enquiry concern, and schedule a follow-up within 48 hours."
    if probability >= 0.70:
        return f"Prioritise a sales conversation via {channel}; offer a demo or consultation and confirm the next step."
    return f"Share a useful resource through {channel}, then follow up after 3–5 days."


def enrich_leads(df, model):
    from .data import feature_columns
    result = df.copy()
    result["conversion_probability"] = model.predict_proba(result[feature_columns()])[:, 1]
    result["priority"] = result["conversion_probability"].map(score_band)
    result["engagement_status"] = result.apply(lambda r: engagement_status(
        int(r.days_since_activity), int(r.message_engagement)), axis=1)
    result["reactivation_recommendation"] = result.apply(
        lambda r: recommendation(r, r.conversion_probability), axis=1)
    return result
