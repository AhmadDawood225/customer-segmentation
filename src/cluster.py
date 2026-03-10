"""
Customer Segmentation using Clustering Algorithms
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import argparse
from pathlib import Path


def load_and_preprocess(filepath):
    """Load and preprocess customer data"""
    df = pd.read_csv(filepath)

    # Handle missing values
    df = df.fillna(df.median(numeric_only=True))

    # Select features for clustering
    feature_cols = [col for col in df.columns if col not in ['customer_id', 'CustomerID', 'id']]
    X = df[feature_cols]

    return X, df


def find_optimal_clusters(X, max_clusters=10):
    """Find optimal number of clusters using elbow method"""
    inertias = []
    silhouette_scores = []
    K_range = range(2, max_clusters + 1)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))

    # Plot elbow curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(K_range, inertias, 'bo-')
    ax1.set_xlabel('Number of Clusters')
    ax1.set_ylabel('Inertia')
    ax1.set_title('Elbow Method')
    ax1.grid(True)

    ax2.plot(K_range, silhouette_scores, 'ro-')
    ax2.set_xlabel('Number of Clusters')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Analysis')
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('visualizations/optimal_clusters.png', dpi=300, bbox_inches='tight')
    print("Optimal clusters plot saved to visualizations/optimal_clusters.png")

    # Recommend optimal K (highest silhouette score)
    optimal_k = K_range[np.argmax(silhouette_scores)]
    print(f"\nRecommended number of clusters: {optimal_k}")

    return optimal_k


def perform_clustering(X, method='kmeans', n_clusters=5):
    """Perform clustering using specified method"""
    print(f"\nPerforming {method} clustering with {n_clusters} clusters...")

    if method == 'kmeans':
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    elif method == 'dbscan':
        model = DBSCAN(eps=0.5, min_samples=5)
    elif method == 'hierarchical':
        model = AgglomerativeClustering(n_clusters=n_clusters)
    elif method == 'gmm':
        model = GaussianMixture(n_components=n_clusters, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Fit model
    if method == 'gmm':
        labels = model.fit_predict(X)
    else:
        model.fit(X)
        labels = model.labels_

    return model, labels


def evaluate_clustering(X, labels):
    """Evaluate clustering quality"""
    # Remove noise points for DBSCAN
    mask = labels != -1
    X_clean = X[mask]
    labels_clean = labels[mask]

    if len(np.unique(labels_clean)) > 1:
        silhouette = silhouette_score(X_clean, labels_clean)
        davies_bouldin = davies_bouldin_score(X_clean, labels_clean)

        print("\n" + "="*50)
        print("CLUSTERING EVALUATION")
        print("="*50)
        print(f"Number of clusters: {len(np.unique(labels_clean))}")
        print(f"Silhouette Score: {silhouette:.4f}")
        print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")

        # Cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        print("\nCluster sizes:")
        for cluster_id, count in zip(unique, counts):
            print(f"  Cluster {cluster_id}: {count} customers ({count/len(labels)*100:.1f}%)")

        return silhouette, davies_bouldin
    else:
        print("Warning: Only one cluster found!")
        return None, None


def visualize_clusters(X, labels, method='PCA'):
    """Visualize clusters using dimensionality reduction"""
    # Reduce to 2D for visualization
    if method == 'PCA':
        reducer = PCA(n_components=2)
        X_reduced = reducer.fit_transform(X)
        explained_var = sum(reducer.explained_variance_ratio_)
        print(f"\nPCA explained variance: {explained_var:.2%}")

    # Create scatter plot
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_reduced[:, 0], X_reduced[:, 1],
                         c=labels, cmap='viridis', alpha=0.6, s=50)
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel('First Principal Component')
    plt.ylabel('Second Principal Component')
    plt.title('Customer Segments Visualization (PCA)')
    plt.grid(True, alpha=0.3)

    plt.savefig('visualizations/cluster_visualization.png', dpi=300, bbox_inches='tight')
    print("Cluster visualization saved to visualizations/cluster_visualization.png")


def profile_segments(df, labels):
    """Generate segment profiles"""
    df['Cluster'] = labels

    print("\n" + "="*70)
    print("SEGMENT PROFILES")
    print("="*70)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col != 'Cluster']

    for cluster_id in sorted(df['Cluster'].unique()):
        if cluster_id == -1:
            continue  # Skip noise points

        cluster_data = df[df['Cluster'] == cluster_id]
        print(f"\n--- Cluster {cluster_id} ({len(cluster_data)} customers) ---")

        for col in numeric_cols[:5]:  # Show top 5 features
            mean_val = cluster_data[col].mean()
            overall_mean = df[col].mean()
            diff_pct = ((mean_val - overall_mean) / overall_mean) * 100

            print(f"  {col}: {mean_val:.2f} ({diff_pct:+.1f}% vs avg)")


def main():
    parser = argparse.ArgumentParser(description='Customer segmentation clustering')
    parser.add_argument('--data', type=str, required=True, help='Path to customer data')
    parser.add_argument('--method', type=str, default='kmeans',
                       choices=['kmeans', 'dbscan', 'hierarchical', 'gmm'],
                       help='Clustering method')
    parser.add_argument('--n_clusters', type=int, default=None,
                       help='Number of clusters (auto-detect if not specified)')
    parser.add_argument('--output', type=str, default='data/clustered_customers.csv',
                       help='Output file path')

    args = parser.parse_args()

    # Create output directories
    Path('visualizations').mkdir(exist_ok=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...")
    X, df = load_and_preprocess(args.data)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Find optimal clusters if not specified
    if args.n_clusters is None:
        n_clusters = find_optimal_clusters(X_scaled)
    else:
        n_clusters = args.n_clusters

    # Perform clustering
    model, labels = perform_clustering(X_scaled, args.method, n_clusters)

    # Evaluate
    evaluate_clustering(X_scaled, labels)

    # Visualize
    visualize_clusters(X_scaled, labels)

    # Profile segments
    profile_segments(df, labels)

    # Save results
    df['Cluster'] = labels
    df.to_csv(args.output, index=False)
    print(f"\nClustered data saved to {args.output}")

    # Save model
    joblib.dump({'model': model, 'scaler': scaler}, 'models/clustering_model.pkl')
    print("Model saved to models/clustering_model.pkl")


if __name__ == "__main__":
    main()
