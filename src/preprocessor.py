"""
Data preprocessing utilities for COVID-19 AI Analyzer
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    """Handles data preprocessing, scaling, and splitting"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = []
    
    def prepare_classification_data(self, df, features, target, test_size=0.2, random_state=42):
        """Prepare data for classification tasks"""
        X = df[features]
        y = df[target]
        
        # Store feature names
        self.feature_names = features
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': features,
            'target_name': target
        }
    
    def prepare_regression_data(self, df, features, target, test_size=0.2, random_state=42):
        """Prepare data for regression tasks"""
        X = df[features]
        y = df[target]
        
        # Store feature names
        self.feature_names = features
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': features,
            'target_name': target
        }
    
    def prepare_clustering_data(self, df, features):
        """Prepare data for clustering tasks"""
        X = df[features]
        
        # Store feature names
        self.feature_names = features
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return {
            'X': X_scaled,
            'feature_names': features
        }
    
    def transform_new_data(self, data):
        """Transform new data using fitted scaler"""
        if not hasattr(self.scaler, 'mean_'):
            raise ValueError("Scaler not fitted. Call prepare_*_data first.")
        
        return self.scaler.transform([data])
    
    def get_feature_importance(self, model):
        """Extract feature importance from model if available"""
        if hasattr(model, 'feature_importances_'):
            return dict(zip(self.feature_names, model.feature_importances_))
        elif hasattr(model, 'coef_'):
            return dict(zip(self.feature_names, model.coef_))
        else:
            return None