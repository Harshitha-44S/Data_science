"""
Naive Bayes implementation for COVID-19 AI Analyzer
"""

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import roc_curve, auc, precision_recall_curve

class NaiveBayesAnalyzer:
    """Naive Bayes classifier analyzer for COVID-19 prediction"""
    
    def __init__(self):
        self.model = None
        self.results = {}
        self.feature_names = []
    
    def train(self, X_train, y_train, feature_names=None):
        """Train Naive Bayes classifier"""
        if feature_names:
            self.feature_names = feature_names
        
        self.model = GaussianNB()
        self.model.fit(X_train, y_train)
        
        return self.model
    
    def evaluate(self, X_test, y_test):
        """Evaluate classifier performance"""
        if self.model is None:
            raise ValueError("Model not trained. Call train first.")
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # ROC curve and AUC
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        
        # Precision-Recall curve
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
        
        self.results = {
            'accuracy': accuracy,
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'roc_curve': {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc},
            'pr_curve': {'precision': precision, 'recall': recall},
            'feature_statistics': self._get_feature_statistics()
        }
        
        return self.results
    
    def _get_feature_statistics(self):
        """Get feature statistics for each class"""
        if not self.feature_names:
            return {}
        
        statistics = {}
        for i, feature in enumerate(self.feature_names):
            statistics[feature] = {
                'class_0_mean': self.model.theta_[0][i],
                'class_1_mean': self.model.theta_[1][i],
                'class_0_variance': self.model.sigma_[0][i],
                'class_1_variance': self.model.sigma_[1][i],
                'mean_difference': abs(self.model.theta_[0][i] - self.model.theta_[1][i])
            }
        
        return statistics
    
    def predict(self, X_new):
        """Predict class for new data"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        return self.model.predict(X_new)
    
    def predict_proba(self, X_new):
        """Predict class probabilities for new data"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        return self.model.predict_proba(X_new)
    
    def get_feature_importance(self):
        """Get feature importance based on class separation"""
        if not self.feature_names:
            return {}
        
        importance = {}
        for i, feature in enumerate(self.feature_names):
            # Importance based on mean difference normalized by variance
            mean_diff = abs(self.model.theta_[0][i] - self.model.theta_[1][i])
            avg_variance = (self.model.sigma_[0][i] + self.model.sigma_[1][i]) / 2
            importance_score = mean_diff / (avg_variance + 1e-8)  # Avoid division by zero
            
            importance[feature] = {
                'importance_score': importance_score,
                'mean_difference': mean_diff,
                'class_0_mean': self.model.theta_[0][i],
                'class_1_mean': self.model.theta_[1][i]
            }
        
        # Sort by importance score
        sorted_importance = dict(sorted(
            importance.items(), 
            key=lambda x: x[1]['importance_score'], 
            reverse=True
        ))
        
        return sorted_importance
    
    def get_risk_categories(self, probabilities, thresholds=[0.3, 0.7]):
        """Categorize predictions into risk levels based on probability"""
        if len(thresholds) != 2:
            raise ValueError("Please provide two thresholds for low/medium/high risk")
        
        low_threshold, high_threshold = thresholds
        risk_categories = []
        
        for prob in probabilities[:, 1]:  # Probability of class 1 (positive)
            if prob < low_threshold:
                risk_categories.append('Low Risk')
            elif prob < high_threshold:
                risk_categories.append('Medium Risk')
            else:
                risk_categories.append('High Risk')
        
        return risk_categories