"""
K-Means Clustering implementation for COVID-19 AI Analyzer
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

class KMeansAnalyzer:
    """K-Means clustering analyzer for patient segmentation"""
    
    def __init__(self):
        self.model = None
        self.optimal_k = None
        self.results = {}
        self.cluster_labels = None
    
    def find_optimal_k(self, X, k_range=range(2, 8)):
        """Find optimal number of clusters using elbow method and silhouette scores"""
        wcss = []  # Within-cluster sum of squares
        silhouette_scores = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            wcss.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X, kmeans.labels_))
        
        # Choose optimal k based on silhouette score
        optimal_k = k_range[np.argmax(silhouette_scores)]
        self.optimal_k = optimal_k
        
        return optimal_k, wcss, silhouette_scores
    
    def train(self, X, k=None):
        """Train K-Means model"""
        if k is None:
            if self.optimal_k is None:
                k = 3  # Default value
            else:
                k = self.optimal_k
        
        self.model = KMeans(n_clusters=k, random_state=42, n_init=10)
        self.cluster_labels = self.model.fit_predict(X)
        
        # Store results
        self.results = {
            'n_clusters': k,
            'inertia': self.model.inertia_,
            'silhouette_score': silhouette_score(X, self.cluster_labels),
            'cluster_centers': self.model.cluster_centers_,
            'cluster_labels': self.cluster_labels
        }
        
        return self.model
    
    def get_cluster_statistics(self, X, feature_names):
        """Get statistics for each cluster"""
        if self.cluster_labels is None:
            raise ValueError("Model not trained. Call train first.")
        
        df = pd.DataFrame(X, columns=feature_names)
        df['cluster'] = self.cluster_labels
        
        cluster_stats = {}
        for cluster_id in range(self.results['n_clusters']):
            cluster_data = df[df['cluster'] == cluster_id]
            cluster_stats[cluster_id] = {
                'size': len(cluster_data),
                'mean_features': cluster_data.mean().to_dict(),
                'std_features': cluster_data.std().to_dict(),
                'description': self._describe_cluster(cluster_data, feature_names)
            }
        
        return cluster_stats
    
    def _describe_cluster(self, cluster_data, feature_names):
        """Generate descriptive text for a cluster"""
        means = cluster_data.mean()
        
        # Find top 3 features with highest values
        top_features = means.nlargest(3).index.tolist()
        
        description = f"Cluster with {len(cluster_data)} patients. "
        description += f"Key characteristics: {', '.join(top_features)}"
        
        return description
    
    def reduce_dimensionality(self, X, method='pca', n_components=2):
        """Reduce dimensionality for visualization"""
        if method == 'pca':
            reducer = PCA(n_components=n_components, random_state=42)
        elif method == 'tsne':
            reducer = TSNE(n_components=n_components, random_state=42)
        else:
            raise ValueError("Method must be 'pca' or 'tsne'")
        
        X_reduced = reducer.fit_transform(X)
        return X_reduced
    
    def predict_cluster(self, X_new):
        """Predict cluster for new data"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        return self.model.predict(X_new)