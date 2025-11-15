"""
K-Nearest Neighbors implementation for COVID-19 AI Analyzer
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score

class KNNAnalyzer:
    """K-Nearest Neighbors analyzer for classification and regression"""
    
    def __init__(self):
        self.classifier = None
        self.regressor = None
        self.optimal_k = None
        self.results = {}
    
    def find_optimal_k(self, X_train, y_train, k_range=range(1, 21), cv_folds=5):
        """Find optimal K using cross-validation"""
        k_scores = []
        
        for k in k_range:
            knn = KNeighborsClassifier(n_neighbors=k)
            scores = cross_val_score(knn, X_train, y_train, cv=cv_folds, scoring='accuracy')
            k_scores.append(scores.mean())
        
        optimal_k = k_range[np.argmax(k_scores)]
        self.optimal_k = optimal_k
        
        return optimal_k, k_scores
    
    def train_classifier(self, X_train, y_train, k=None):
        """Train KNN classifier"""
        if k is None:
            if self.optimal_k is None:
                k = 5  # Default value
            else:
                k = self.optimal_k
        
        self.classifier = KNeighborsClassifier(n_neighbors=k)
        self.classifier.fit(X_train, y_train)
        
        return self.classifier
    
    def train_regressor(self, X_train, y_train, k=5):
        """Train KNN regressor"""
        self.regressor = KNeighborsRegressor(n_neighbors=k)
        self.regressor.fit(X_train, y_train)
        
        return self.regressor
    
    def evaluate_classifier(self, X_test, y_test):
        """Evaluate classifier performance"""
        if self.classifier is None:
            raise ValueError("Classifier not trained. Call train_classifier first.")
        
        y_pred = self.classifier.predict(X_test)
        
        self.results['classification'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'predictions': y_pred
        }
        
        return self.results['classification']
    
    def evaluate_regressor(self, X_test, y_test):
        """Evaluate regressor performance"""
        if self.regressor is None:
            raise ValueError("Regressor not trained. Call train_regressor first.")
        
        y_pred = self.regressor.predict(X_test)
        
        self.results['regression'] = {
            'mse': mean_squared_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'predictions': y_pred
        }
        
        return self.results['regression']
    
    def predict_class(self, X_new):
        """Predict class for new data"""
        if self.classifier is None:
            raise ValueError("Classifier not trained.")
        
        return self.classifier.predict(X_new)
    
    def predict_value(self, X_new):
        """Predict value for new data (regression)"""
        if self.regressor is None:
            raise ValueError("Regressor not trained.")
        
        return self.regressor.predict(X_new)
    
    def get_feature_importance(self, feature_names):
        """Get feature importance (approximated by feature variance)"""
        if hasattr(self, 'X_train'):
            feature_importance = np.std(self.X_train, axis=0)
            return dict(zip(feature_names, feature_importance))
        return None