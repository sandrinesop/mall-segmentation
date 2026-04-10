import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from src.predict import predict_cluster
from src.utils import setup_logging
from src.data_loader import load_data
from src.preprocessing import select_features, scale_features

setup_logging(log_filename="app.log")

st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="centered"
)

st.title("🛍️ Mall Customer Segmentation")
st.markdown("Enter customer details to find out which segment they belong to.")

# ── Input Form ───────────────────────────────────────────────
with st.form("customer_form"):
    st.subheader("Customer Profile")
    col1, col2 = st.columns(2)

    with col1:
        annual_income = st.number_input(
            "Annual Income ($1,000s)", min_value=1, max_value=200, value=60
        )
        spending_score = st.slider(
            "Spending Score (1–100)", min_value=1, max_value=100, value=50
        )

    with col2:
        age = st.number_input(
            "Age (optional)", min_value=18, max_value=100, value=30
        )
        use_age = st.checkbox("Include Age in prediction", value=False)

    submitted = st.form_submit_button("🔍 Find My Segment")

# ── Prediction ───────────────────────────────────────────────
if submitted:
    try:
        result = predict_cluster(
            annual_income=annual_income,
            spending_score=spending_score,
            age=age if use_age else None,
            features=['Annual_Income', 'Spending_Score']
        )

        st.divider()
        st.subheader("Your Customer Segment")
        st.success(f"**Cluster {result['cluster']}**")
        st.info(result['description'])

        # Show cluster summary table
        st.subheader("All Cluster Profiles")
        cluster_info = pd.DataFrame({
            "Cluster": [0, 1, 2, 3, 4],
            "Income Level": ["High", "Low", "High", "Low", "Medium"],
            "Spending Level": ["High", "Low", "Low", "High", "Medium"],
            "Profile": [
                "Prime Target Customers 💰",
                "Budget Shoppers 💸",
                "Conservative Spenders 🏦",
                "Impulsive Shoppers 🛍️",
                "Average Customers ⚖️"
            ]
        })
        st.dataframe(cluster_info, use_container_width=True)

        # Show cluster visualization if data exists
        try:
            df = load_data("data/mall_customers.csv")
            model = joblib.load("models/kmeans_model.pkl")
            scaler = joblib.load("models/scaler.pkl")

            scaled = scaler.transform(df[['Annual_Income', 'Spending_Score']])
            df['Cluster'] = model.predict(scaled)

            fig, ax = plt.subplots(figsize=(8, 5))
            sns.scatterplot(x='Annual_Income', y='Spending_Score',
                            hue='Cluster', data=df,
                            palette='colorblind', ax=ax, s=80)
            centers = model.cluster_centers_

            # Highlight the predicted customer
            ax.scatter(
                scaler.inverse_transform([[
                    (annual_income - scaler.mean_[0]) / scaler.scale_[0],
                    (spending_score - scaler.mean_[1]) / scaler.scale_[1]
                ]])[0][0],
                spending_score,
                c='red', s=300, marker='*',
                label='You', zorder=5
            )

            ax.set_title("Customer Segments")
            ax.legend(title="Cluster")
            st.pyplot(fig)

        except Exception:
            st.caption("(Visualization unavailable — data file not found)")

    except FileNotFoundError as e:
        st.error(f"Model not found. Run `python main.py` first.\n\n{e}")
    except ValueError as e:
        st.warning(f"Invalid input: {e}")
    except Exception as e:
        st.error(f"Unexpected error: {e}")