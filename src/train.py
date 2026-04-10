import logging
import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)
MODELS_DIR = "models"


def find_optimal_k_elbow(data, k_range: range = range(3, 9)) -> pd.DataFrame:
    
    K_vals, WCSS = [], []
    for k in k_range:
        model = KMeans(n_clusters=k, init='k-means++',
                       n_init='auto', random_state=42)
        model.fit(data)
        WCSS.append(model.inertia_)
        K_vals.append(k)
        logger.info(f"K={k} → WCSS: {model.inertia_:.2f}")

    return pd.DataFrame({'cluster': K_vals, 'WCSS_Score': WCSS})


def find_optimal_k_silhouette(data, k_range: range = range(3, 9)) -> pd.DataFrame:
    
    K_vals, scores = [], []
    for k in k_range:
        model = KMeans(n_clusters=k, init='k-means++',
                       n_init='auto', random_state=42)
        labels = model.fit_predict(data)
        score = silhouette_score(data, labels)
        K_vals.append(k)
        scores.append(score)
        logger.info(f"K={k} → Silhouette Score: {score:.4f}")

    return pd.DataFrame({'cluster': K_vals, 'Silhouette_Score': scores})


def train_final_model(data, n_clusters: int = 5):
    
    model = KMeans(
        n_clusters=n_clusters,
        init='k-means++',
        n_init='auto',
        max_iter=300,
        random_state=42
    )
    model.fit(data)
    logger.info(f"Final KMeans model trained with K={n_clusters}")
    return model


def save_model(model, filename: str = "kmeans_model.pkl"):
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        path = os.path.join(MODELS_DIR, filename)
        joblib.dump(model, path)
        logger.info(f"Model saved: {path}")
    except Exception as e:
        logger.error(f"Failed to save model: {e}")
        raise