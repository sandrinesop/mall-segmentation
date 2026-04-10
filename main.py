from src.utils import setup_logging, ensure_directories
from src.data_loader import load_data
from src.preprocessing import select_features, scale_features
from src.train import (find_optimal_k_elbow, find_optimal_k_silhouette,
                        train_final_model, save_model)
from src.evaluate import (plot_elbow, plot_silhouette,
                           plot_clusters, summarize_clusters)
import pandas as pd

from src.utils import setup_logging, ensure_directories

def main():
    # ✅ ALWAYS call these two lines first
    setup_logging(log_filename="training.log")
    ensure_directories()


DATA_PATH = "data/mall_customers.csv"
FEATURES_2D = ['Annual_Income', 'Spending_Score']
OPTIMAL_K = 5


def main():
    setup_logging()
    ensure_directories()

    # Step 1: Load data
    df = load_data(DATA_PATH)

    # Step 2: Select and scale features
    feature_df = select_features(df, FEATURES_2D)
    scaled_data = scale_features(feature_df)

    # Step 3: Find optimal K
    print("\n--- Elbow Method ---")
    wss_df = find_optimal_k_elbow(scaled_data)
    plot_elbow(wss_df, save_path="logs/elbow_plot.png")

    print("\n--- Silhouette Method ---")
    sil_df = find_optimal_k_silhouette(scaled_data)
    plot_silhouette(sil_df, save_path="logs/silhouette_plot.png")

    # Step 4: Train final model
    model = train_final_model(scaled_data, n_clusters=OPTIMAL_K)
    save_model(model)

    # Step 5: Assign clusters and visualize
    df['Cluster'] = model.labels_
    plot_clusters(df, x='Annual_Income', y='Spending_Score',
                  centers=model.cluster_centers_,
                  save_path="logs/cluster_plot.png")

    # Step 6: Summarize clusters
    summarize_clusters(df, features=FEATURES_2D)

    print("\n✅ Pipeline complete. Models saved to models/")


if __name__ == "__main__":
    main()