import logging
import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def select_features(df: pd.DataFrame, features: list) -> pd.DataFrame:
   
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    selected = df[features].copy()
    logger.info(f"Features selected: {features}")
    return selected


def scale_features(df: pd.DataFrame, scaler_path: str = "models/scaler.pkl"):
   
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df)

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    return scaled


def preprocess_pipeline(filepath: str, features: list = None):
   
    if features is None:
        features = ['Annual_Income', 'Spending_Score']

    df = load_data_internal(filepath)
    feature_df = select_features(df, features)
    scaled = scale_features(feature_df)

    logger.info("Preprocessing complete.")
    return scaled, df, features


def load_data_internal(filepath):
    from src.data_loader import load_data
    return load_data(filepath)