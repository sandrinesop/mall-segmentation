import logging
import os
import joblib
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)
MODELS_DIR = "models"

# Cluster descriptions for the Streamlit app
CLUSTER_DESCRIPTIONS = {
    0: "💰 High Income, High Spending — Prime Target Customers",
    1: "💸 Low Income, Low Spending — Budget Shoppers",
    2: "🏦 High Income, Low Spending — Conservative Spenders",
    3: "🛍️ Low Income, High Spending — Impulsive Shoppers",
    4: "⚖️ Medium Income, Medium Spending — Average Customers",
}


def load_model(model_name: str = "kmeans_model"):
    path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run main.py first."
        )
    model = joblib.load(path)
    logger.info(f"Model loaded: {model_name}")
    return model


def load_scaler():
    path = os.path.join(MODELS_DIR, "scaler.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Scaler not found. Run main.py first."
        )
    scaler = joblib.load(path)
    logger.info("Scaler loaded.")
    return scaler


def validate_input(annual_income: float, spending_score: float,
                   age: float = None):
    if annual_income <= 0:
        raise ValueError("Annual income must be greater than 0.")
    if not (1 <= spending_score <= 100):
        raise ValueError("Spending score must be between 1 and 100.")
    if age is not None and not (18 <= age <= 100):
        raise ValueError("Age must be between 18 and 100.")
    logger.info("Input validation passed.")


def predict_cluster(annual_income: float, spending_score: float,
                    age: float = None,
                    features: list = None) -> dict:
   
    if features is None:
        features = ['Annual_Income', 'Spending_Score']

    validate_input(annual_income, spending_score, age)

    model = load_model()
    scaler = load_scaler()

    # Build input dict based on features used
    input_dict = {
        'Annual_Income': annual_income,
        'Spending_Score': spending_score
    }
    if age is not None and 'Age' in features:
        input_dict['Age'] = age

    input_df = pd.DataFrame([[input_dict[f] for f in features]],
                              columns=features)
    scaled_input = scaler.transform(input_df)

    cluster = int(model.predict(scaled_input)[0])
    description = CLUSTER_DESCRIPTIONS.get(cluster, f"Cluster {cluster}")

    result = {
        "cluster": cluster,
        "description": description,
        "input": input_dict
    }
    logger.info(f"Prediction: {result}")
    return result