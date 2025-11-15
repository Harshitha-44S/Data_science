"""
Visualization utilities for COVID-19 AI Analyzer
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from plotly.subplots import make_subplots
import plotly.graph_objects as go

class Visualizer:
    """Visualization class for creating professional plots and charts"""
    
    def __init__(self, style='seaborn-v0_8', figsize=(12, 8)):
        self.style = style
        self.figsize = figsize
        plt.style.use(style)
    
    def plot_knn_analysis(self, k_range, k_scores, optimal_k, cm, accuracy):
        """Create KNN analysis visualization"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figsize)
        
        # K vs Accuracy plot
        ax1.plot(k_range, k_scores, 'b-', marker='o', linewidth=2, markersize=8)
        ax1.axvline(x=optimal_k, color='r', linestyle='--', 
                   label=f'Optimal K = {optimal_k}')
        ax1.set_xlabel('Number of Neighbors (K)')
        ax1.set_ylabel('Cross-Validation Accuracy')
        ax1.set_title('KNN: Finding Optimal K')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Confusion Matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2)
        ax2.set_title(f'Confusion Matrix\nAccuracy: {accuracy:.4f}')
        ax2.set_ylabel('Actual')
        ax2.set_xlabel('Predicted')
        
        plt.tight_layout()
        return fig
    
    def plot_kmeans_analysis(self, k_range, wcss, silhouette_scores, optimal_k, 
                           X_pca, cluster_labels, silhouette_score_val):
        """Create K-Means analysis visualization"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Elbow curve
        ax1.plot(k_range, wcss, 'ro-', linewidth=2, markersize=8)
        ax1.set_xlabel('Number of Clusters')
        ax1.set_ylabel('Within-Cluster Sum of Squares')
        ax1.set_title('Elbow Method')
        ax1.grid(True, alpha=0.3)
        
        # Silhouette scores
        ax2.plot(k_range, silhouette_scores, 'bo-', linewidth=2, markersize=8)
        ax2.axvline(x=optimal_k, color='r', linestyle='--',
                   label=f'Optimal K = {optimal_k}')
        ax2.set_xlabel('Number of Clusters')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Analysis')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # PCA visualization
        scatter = ax3.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, 
                            cmap='viridis', alpha=0.7, s=50)
        plt.colorbar(scatter, ax=ax3)
        ax3.set_xlabel('Principal Component 1')
        ax3.set_ylabel('Principal Component 2')
        ax3.set_title(f'K-Means Clustering (K={optimal_k})\nSilhouette Score: {silhouette_score_val:.4f}')
        
        # Cluster distribution
        cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
        ax4.bar([f'Cluster {i}' for i in cluster_counts.index], 
               cluster_counts.values, color='lightcoral', alpha=0.7)
        ax4.set_xlabel('Clusters')
        ax4.set_ylabel('Number of Patients')
        ax4.set_title('Cluster Distribution')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def plot_regression_analysis(self, y_test, y_pred, residuals, feature_importance, r2_score_val):
        """Create regression analysis visualization"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Actual vs Predicted
        ax1.scatter(y_test, y_pred, alpha=0.7, color='blue')
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax1.set_xlabel('Actual Values')
        ax1.set_ylabel('Predicted Values')
        ax1.set_title(f'Actual vs Predicted\nR² Score: {r2_score_val:.4f}')
        ax1.grid(True, alpha=0.3)
        
        # Residuals plot
        ax2.scatter(y_pred, residuals, alpha=0.7, color='green')
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax2.set_xlabel('Predicted Values')
        ax2.set_ylabel('Residuals')
        ax2.set_title('Residual Plot')
        ax2.grid(True, alpha=0.3)
        
        # Residuals distribution
        ax3.hist(residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
        ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax3.set_xlabel('Residuals')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Residuals Distribution')
        ax3.grid(True, alpha=0.3)
        
        # Feature importance
        if feature_importance:
            features = list(feature_importance.keys())
            coefficients = [fi['coefficient'] for fi in feature_importance.values()]
            
            ax4.barh(features, coefficients, color='lightblue', alpha=0.7)
            ax4.set_xlabel('Coefficient Value')
            ax4.set_title('Feature Importance (Coefficients)')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_naive_bayes_analysis(self, cm, probabilities, feature_statistics, accuracy):
        """Create Naive Bayes analysis visualization"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Confusion Matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
        ax1.set_title(f'Confusion Matrix\nAccuracy: {accuracy:.4f}')
        ax1.set_ylabel('Actual')
        ax1.set_xlabel('Predicted')
        
        # Probability distribution
        ax2.hist(probabilities[:, 1], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.set_xlabel('Predicted Probability (Class 1)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Probability Distribution')
        ax2.grid(True, alpha=0.3)
        
        # Feature variances by class
        if feature_statistics:
            features = list(feature_statistics.keys())[:8]  # Show first 8 features
            variances_class0 = [feature_statistics[f]['class_0_variance'] for f in features]
            variances_class1 = [feature_statistics[f]['class_1_variance'] for f in features]
            
            x = np.arange(len(features))
            width = 0.35
            
            ax3.bar(x - width/2, variances_class0, width, label='Class 0', alpha=0.7)
            ax3.bar(x + width/2, variances_class1, width, label='Class 1', alpha=0.7)
            
            ax3.set_xlabel('Features')
            ax3.set_ylabel('Variance')
            ax3.set_title('Feature Variances by Class')
            ax3.set_xticks(x)
            ax3.set_xticklabels(features, rotation=45)
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Feature importance
        if feature_statistics:
            features = list(feature_statistics.keys())[:8]
            importance_scores = [abs(feature_statistics[f]['class_0_mean'] - 
                                   feature_statistics[f]['class_1_mean']) for f in features]
            
            ax4.barh(features, importance_scores, color='lightgreen', alpha=0.7)
            ax4.set_xlabel('Mean Difference (Importance)')
            ax4.set_title('Feature Importance (Mean Difference)')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_comparative_analysis(self, comparison_data):
        """Create comparative analysis visualization"""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        algorithms = [item['Algorithm'] for item in comparison_data]
        scores = [item['Accuracy/R²'] for item in comparison_data]
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold', 'lightpink']
        
        bars = ax.bar(algorithms, scores, color=colors[:len(algorithms)], alpha=0.7, edgecolor='black')
        
        ax.set_ylabel('Performance Score')
        ax.set_title('Algorithm Performance Comparison')
        ax.set_ylim(0, max(scores) * 1.1)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    
    def save_plot(self, fig, filename, dpi=300):
        """Save plot to file"""
        fig.savefig(f'results/plots/{filename}', dpi=dpi, bbox_inches='tight')
        plt.close(fig)