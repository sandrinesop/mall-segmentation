import logging
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

logger = logging.getLogger(__name__)


def plot_elbow(wss_df: pd.DataFrame, save_path: str = None):
   
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(wss_df['cluster'], wss_df['WCSS_Score'], marker='o', color='steelblue')
    ax.set_xlabel('Number of Clusters (K)')
    ax.set_ylabel('WCSS Score')
    ax.set_title('Elbow Method — Optimal K Selection')
    ax.grid(True)

    if save_path:
        fig.savefig(save_path)
        logger.info(f"Elbow plot saved: {save_path}")
    return fig


def plot_silhouette(sil_df: pd.DataFrame, save_path: str = None):
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sil_df['cluster'], sil_df['Silhouette_Score'],
            marker='o', color='coral')
    ax.set_xlabel('Number of Clusters (K)')
    ax.set_ylabel('Silhouette Score')
    ax.set_title('Silhouette Method — Optimal K Selection')
    ax.grid(True)

    if save_path:
        fig.savefig(save_path)
        logger.info(f"Silhouette plot saved: {save_path}")
    return fig


def plot_clusters(df: pd.DataFrame, x: str, y: str,
                  cluster_col: str = 'Cluster',
                  centers=None, save_path: str = None):
    
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(x=x, y=y, hue=cluster_col,
                    data=df, palette='colorblind', ax=ax, s=80)

    if centers is not None:
        ax.scatter(centers[:, 0], centers[:, 1],
                   c='black', s=250, alpha=0.6,
                   marker='X', label='Centroids')

    ax.set_title(f'Customer Segments: {x} vs {y}')
    ax.legend(title='Cluster')
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path)
        logger.info(f"Cluster plot saved: {save_path}")
    return fig


def summarize_clusters(df: pd.DataFrame, features: list,
                        cluster_col: str = 'Cluster') -> pd.DataFrame:
   
    summary = df.groupby(cluster_col)[features].mean().round(2)
    summary['Count'] = df[cluster_col].value_counts().sort_index()
    logger.info("Cluster summary generated.")
    print("\nCluster Summary:")
    print(summary)
    return summary