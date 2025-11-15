"""
Multiple Linear Regression implementation for COVID-19 AI Analyzer
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy import stats

class RegressionAnalyzer:
    """Multiple Linear Regression analyzer for severity prediction"""
    
    def __init__(self):
        self.model = None
        self.results = {}
        self.feature_names = []
    
    def train(self, X_train, y_train, feature_names=None):
        """Train multiple linear regression model"""
        if feature_names:
            self.feature_names = feature_names
        
        self.model = LinearRegression()
        self.model.fit(X_train, y_train)
        
        return self.model
    
    def evaluate(self, X_test, y_test):
        """Evaluate regression model performance"""
        if self.model is None:
            raise ValueError("Model not trained. Call train first.")
        
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        # Calculate residuals
        residuals = y_test - y_pred
        
        self.results = {
            'predictions': y_pred,
            'mse': mse,
            'r2': r2,
            'mae': mae,
            'rmse': np.sqrt(mse),
            'residuals': residuals,
            'coefficients': self.model.coef_,
            'intercept': self.model.intercept_,
            'feature_importance': self._get_feature_importance()
        }
        
        return self.results
    
    def _get_feature_importance(self):
        """Get feature importance based on coefficients"""
        if len(self.feature_names) != len(self.model.coef_):
            return {}
        
        importance = {}
        for feature, coef in zip(self.feature_names, self.model.coef_):
            importance[feature] = {
                'coefficient': coef,
                'absolute_importance': abs(coef),
                'direction': 'Positive' if coef > 0 else 'Negative'
            }
        
        # Sort by absolute importance
        sorted_importance = dict(sorted(
            importance.items(), 
            key=lambda x: x[1]['absolute_importance'], 
            reverse=True
        ))
        
        return sorted_importance
    
    def predict(self, X_new):
        """Predict target value for new data"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        return self.model.predict(X_new)
    
    def get_residual_analysis(self, y_test, y_pred):
        """Analyze residuals for model diagnostics"""
        residuals = y_test - y_pred
        
        analysis = {
            'mean_residual': np.mean(residuals),
            'std_residual': np.std(residuals),
            'min_residual': np.min(residuals),
            'max_residual': np.max(residuals),
            'normality_test': stats.shapiro(residuals) if len(residuals) < 5000 else "Too large for Shapiro-Wilk test"
        }
        
        return analysis
    
    def get_prediction_interval(self, X_new, confidence=0.95):
        """Calculate prediction intervals for new predictions"""
        if self.model is None:
            raise ValueError("Model not trained.")
        
        # This is a simplified version - in practice, you'd need more sophisticated calculation
        predictions = self.model.predict(X_new)
        
        # For demonstration, using a fixed interval width
        # In real applications, you'd calculate proper prediction intervals
        interval_width = 2.0  # Simplified
        
        lower_bound = predictions - interval_width
        upper_bound = predictions + interval_width
        
        return predictions, lower_bound, upper_bound