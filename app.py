import streamlit as st
import pandas as pd
import xgboost as xgb
import numpy as np

# -------------------------------
# LOAD MODEL & DATA
# -------------------------------

model = xgb.XGBClassifier()
model.load_model("og_model.json")

st.set_page_config(page_title="Return Optimization System", layout="wide")

# -------------------------------
# HEADER
# -------------------------------
st.title("📦 Reverse Logistics & Return Optimization System")
st.markdown("Predict product return risk using ML + NLP insights")

# -------------------------------
# SIDEBAR (INPUT PANEL)
# -------------------------------
st.sidebar.header("🔧 Input Features")

price = st.sidebar.slider("💰 Product Price", 0, 5000, 500)
freight_ratio = st.sidebar.slider("🚚 Freight Ratio", 0.0, 1.0, 0.2)
delivery_days = st.sidebar.slider("📅 Delivery Days", 1, 20, 5)
delivery_delay = st.sidebar.slider("⏱ Delivery Delay", 0, 10, 0)
review_score = st.sidebar.slider("⭐ Review Score", 1, 5, 4)

customer_return_rate = st.sidebar.slider("👤 Customer Return Rate", 0.0, 1.0, 0.2)
product_return_rate = st.sidebar.slider("📦 Product Return Rate", 0.0, 1.0, 0.2)

sentiment_score = st.sidebar.slider("🧠 Sentiment Score", -1.0, 1.0, 0.0)
keyword_flag = st.sidebar.selectbox("⚠️ Issue Keywords Present?", [0, 1])
risky_customer = st.sidebar.selectbox("🚨 Risky Customer?", [0, 1])

# -------------------------------
# PREDICTION BUTTON
# -------------------------------
if st.sidebar.button("🚀 Predict Return Risk"):

    input_data = np.array([[
        price,
        freight_ratio,
        delivery_days,
        delivery_delay,
        review_score,
        customer_return_rate,
        product_return_rate,
        sentiment_score,
        keyword_flag,
        risky_customer
    ]])

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    # -------------------------------
    # MAIN OUTPUT
    # -------------------------------
    st.subheader("📊 Prediction Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Return Probability", f"{prob*100:.2f}%")

    with col2:
        if prediction == 1:
            st.error("⚠️ High Return Risk")
        else:
            st.success("✅ Low Return Risk")

    with col3:
        risk_level = "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"
        st.metric("Risk Level", risk_level)

    # -------------------------------
    # INSIGHTS SECTION
    # -------------------------------
    st.subheader("🧠 Key Insights")

    insights = []

    if delivery_delay > 3:
        insights.append("Late delivery increases return risk")

    if review_score <= 2:
        insights.append("Low review score indicates dissatisfaction")

    if sentiment_score < -0.2:
        insights.append("Negative sentiment detected in review")

    if customer_return_rate > 0.5:
        insights.append("Customer has high return history")

    if keyword_flag == 1:
        insights.append("Complaint keywords detected")

    if insights:
        for i in insights:
            st.warning(f"⚡ {i}")
    else:
        st.success("No major risk factors detected")

# -------------------------------
# DASHBOARD SECTION
# -------------------------------
st.markdown("---")
st.subheader("📈 Analytics Dashboard")

data = pd.DataFrame({
    "Feature": ["review_score", "delivery_delay", "keyword_flag", "sentiment_score"],
    "Impact": [0.90, 0.15, 0.10, 0.08]
})

st.bar_chart(data.set_index("Feature"))

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | ML + NLP Powered")