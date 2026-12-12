import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import streamlit as st
import pandas as pd
import plotly.express as px
from src.data import load_or_create_data, feature_columns
from src.model import train_models, save_model, load_model, explain_prediction
from src.engine import enrich_leads

st.set_page_config(page_title="Lead Intelligence AI", page_icon="🎯", layout="wide")
st.title("🎯 AI-Based Lead Scoring & Reactivation System")
st.caption("Conversion prediction • Lead prioritisation • Dormant customer recovery")

@st.cache_data
def get_data():
    return load_or_create_data()

@st.cache_resource
def get_training():
    df = get_data()
    result = train_models(df)
    save_model(result["model"])
    return result

with st.spinner("Preparing interaction dataset and training models..."):
    data = get_data()
    trained = get_training()
    scored = enrich_leads(data, trained["model"])

# Sidebar controls
st.sidebar.header("Lead filters")
priority_filter = st.sidebar.multiselect("Priority", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
status_filter = st.sidebar.multiselect("Engagement", ["Active", "At Risk", "Dormant"], default=["Active", "At Risk", "Dormant"])
search_id = st.sidebar.text_input("Search lead ID")
filtered = scored[scored.priority.isin(priority_filter) & scored.engagement_status.isin(status_filter)]
if search_id.strip():
    filtered = filtered[filtered.lead_id.str.contains(search_id.strip(), case=False)]

# KPI row
c1,c2,c3,c4 = st.columns(4)
c1.metric("Total leads", f"{len(scored):,}")
c2.metric("Predicted high priority", f"{(scored.priority == 'High').sum():,}")
c3.metric("Dormant leads", f"{(scored.engagement_status == 'Dormant').sum():,}")
c4.metric("Observed conversion rate", f"{scored.converted.mean():.1%}")

tabs = st.tabs(["Overview", "Lead Explorer", "Single Lead Prediction", "Model Evaluation", "Reactivation Campaign"])
with tabs[0]:
    left,right = st.columns(2)
    with left:
        st.subheader("Lead priority distribution")
        fig = px.pie(scored, names="priority", hole=0.45)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Engagement status")
        fig = px.bar(scored.engagement_status.value_counts().rename_axis("Status").reset_index(name="Leads"), x="Status", y="Leads", color="Status")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Conversion probability by enquiry category")
    fig = px.box(scored, x="enquiry_category", y="conversion_probability", color="enquiry_category")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Recent lead activity")
    st.dataframe(scored.sort_values("conversion_probability", ascending=False).head(15), use_container_width=True)

with tabs[1]:
    st.subheader("Filtered lead records")
    st.write(f"Showing {len(filtered):,} leads")
    st.dataframe(filtered[["lead_id","enquiry_category","conversion_probability","priority","engagement_status","days_since_activity","reactivation_recommendation"]], use_container_width=True)
    st.download_button("Download filtered leads CSV", filtered.to_csv(index=False).encode("utf-8"), "scored_leads.csv", "text/csv")

with tabs[2]:
    st.subheader("Enter customer interaction details")
    with st.form("lead_form"):
        a,b,c = st.columns(3)
        call = a.number_input("Call duration (minutes)", 0.0, 180.0, 10.0)
        response = b.number_input("Response time (hours)", 0.0, 720.0, 24.0)
        engagement = c.number_input("Message engagement", 0, 100, 3)
        category = a.selectbox("Enquiry category", ["Software","Education","Healthcare","Finance","Retail","Real Estate"])
        followups = b.number_input("Follow-up count", 0, 50, 2)
        days = c.number_input("Days since activity", 0, 365, 7)
        visits = a.number_input("Website visits", 0, 100, 4)
        opens = b.number_input("Email opens", 0, 100, 2)
        previous = c.number_input("Previous interactions", 0, 100, 5)
        channel = st.selectbox("Preferred channel", ["Phone","Email","WhatsApp","Website","Social Media"])
        submitted = st.form_submit_button("Predict conversion")
    if submitted:
        row = pd.DataFrame([{"call_duration_min":call,"response_time_hours":response,
            "message_engagement":engagement,"enquiry_category":category,"followup_count":followups,
            "days_since_activity":days,"website_visits":visits,"email_opens":opens,
            "previous_interactions":previous,"preferred_channel":channel}])
        prob = float(trained["model"].predict_proba(row[feature_columns()])[0,1])
        status = "Dormant" if days >= 60 or engagement == 0 else ("At Risk" if days >= 30 else "Active")
        priority = "High" if prob >= .70 else ("Medium" if prob >= .40 else "Low")
        st.metric("Conversion probability", f"{prob:.1%}")
        st.info(f"Priority: **{priority}** | Engagement: **{status}**")
        st.write("**Recommended action:**", __import__('src.engine', fromlist=['recommendation']).recommendation(row.iloc[0], prob))
        st.write("**Main prediction factors (directional local perturbation):**")
        st.dataframe(explain_prediction(trained["model"], row), use_container_width=True)

with tabs[3]:
    st.subheader("Model comparison")
    st.dataframe(trained["metrics"].style.format({c:"{:.3f}" for c in ["Accuracy","Precision","Recall","F1","ROC-AUC","Brier score"]}), use_container_width=True)
    st.caption(f"Selected model: {trained['best_name']} with calibrated probabilities for scoring.")
    st.subheader("Confusion matrix — calibrated selected model")
    cm = trained["confusion"]
    st.dataframe(pd.DataFrame(cm, index=["Actual 0","Actual 1"], columns=["Predicted 0","Predicted 1"]))
    st.subheader("Probability calibration")
    from sklearn.calibration import calibration_curve
    frac, mean = calibration_curve(trained["y_test"], trained["test_prob"], n_bins=8, strategy="quantile")
    cal = pd.DataFrame({"Mean predicted probability":mean,"Observed positive fraction":frac})
    fig = px.line(cal, x="Mean predicted probability", y="Observed positive fraction", markers=True, title="Calibration curve")
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Data quality safeguards:** conversion label is excluded from model inputs; train/test split is stratified; preprocessing is fitted inside each training pipeline; class weighting addresses imbalance; calibration uses a separate training holdout.")

with tabs[4]:
    st.subheader("Dormant customer reactivation list")
    dormant = scored[scored.engagement_status == "Dormant"].sort_values("conversion_probability", ascending=False)
    st.write(f"{len(dormant):,} dormant leads identified")
    st.dataframe(dormant[["lead_id","enquiry_category","conversion_probability","preferred_channel","days_since_activity","reactivation_recommendation"]], use_container_width=True)
    st.download_button("Download reactivation campaign CSV", dormant.to_csv(index=False).encode("utf-8"), "reactivation_campaign.csv", "text/csv")
    st.info("Recommendations are rule-based templates. Connect an approved LLM provider to generate richer personalised copy; do not send messages automatically without human review.")

st.divider()
st.caption("Prototype uses synthetic data for demonstration. Validate on consented, representative business data before operational use.")
