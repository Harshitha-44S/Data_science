"""
Data loading and generation functions for COVID-19 AI Analyzer
"""

import pandas as pd
import numpy as np
from config import DATASET_CONFIG

class DataLoader:
    """Handles dataset generation, loading, and management"""
    
    def __init__(self):
        self.datasets = {}
    
    def generate_synthetic_covid_data(self, n_samples=1000, random_state=42):
        """Generate synthetic COVID-19 dataset with realistic features"""
        np.random.seed(random_state)
        
        print(f"📊 Generating synthetic COVID-19 data with {n_samples} samples...")
        
        data = {
            'age': np.random.randint(18, 80, n_samples),
            'body_temperature': np.random.normal(98.6, 1, n_samples),
            'cough_intensity': np.random.randint(0, 10, n_samples),
            'breathing_difficulty': np.random.randint(0, 10, n_samples),
            'oxygen_saturation': np.random.normal(98, 2, n_samples),
            'days_since_exposure': np.random.randint(0, 14, n_samples),
            'comorbidities': np.random.randint(0, 3, n_samples),
            'vaccination_status': np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3]),
            'white_blood_cells': np.random.normal(7000, 2000, n_samples),
            'c_reactive_protein': np.random.exponential(5, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Generate severity score (for regression)
        df['severity_score'] = (
            df['age'] * 0.1 +
            df['body_temperature'] * 0.5 +
            df['cough_intensity'] * 0.3 +
            df['breathing_difficulty'] * 0.8 +
            df['oxygen_saturation'] * -0.2 +
            df['comorbidities'] * 0.6 +
            np.random.normal(0, 2, n_samples)
        )
        
        # Generate COVID positive classification (for classification)
        covid_prob = 1 / (1 + np.exp(-(
            df['body_temperature'] * 0.3 +
            df['cough_intensity'] * 0.4 +
            df['breathing_difficulty'] * 0.5 +
            df['days_since_exposure'] * 0.2 -
            df['vaccination_status'] * 0.7
        )))
        df['covid_positive'] = (covid_prob > 0.5).astype(int)
        
        # Add risk categories
        conditions = [
            df['severity_score'] < 10,
            (df['severity_score'] >= 10) & (df['severity_score'] < 20),
            df['severity_score'] >= 20
        ]
        choices = ['Low', 'Medium', 'High']
        df['risk_category'] = np.select(conditions, choices)
        
        self.datasets['synthetic_covid'] = df
        print(f"✅ Synthetic COVID-19 data generated: {df.shape}")
        return df
    
    def load_dataset(self, dataset_name):
        """Load a specific dataset by name"""
        if dataset_name in self.datasets:
            return self.datasets[dataset_name]
        else:
            raise ValueError(f"Dataset '{dataset_name}' not found. Available datasets: {list(self.datasets.keys())}")
    
    def get_dataset_info(self, dataset_name):
        """Get information about a specific dataset"""
        if dataset_name not in self.datasets:
            return f"Dataset '{dataset_name}' not found."
        
        df = self.datasets[dataset_name]
        info = {
            'shape': df.shape,
            'columns': list(df.columns),
            'data_types': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'description': f"Dataset with {len(df)} samples and {len(df.columns)} features"
        }
        return info
    
    def list_datasets(self):
        """List all available datasets"""
        return list(self.datasets.keys())

# Utility function for quick data generation
def generate_sample_data():
    """Generate a small sample dataset for testing"""
    loader = DataLoader()
    return loader.generate_synthetic_covid_data(n_samples=100)