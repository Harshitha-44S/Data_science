"""
Utility functions for COVID-19 AI Analyzer
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class Utilities:
    """Utility class for common operations"""
    
    @staticmethod
    def create_directory_structure():
        """Create necessary directories if they don't exist"""
        directories = [
            'data',
            'models', 
            'results/plots',
            'results/plots/knn_results',
            'results/plots/kmeans_results', 
            'results/plots/regression_results',
            'results/plots/naive_bayes_results',
            'results/reports',
            'results/predictions',
            'docs',
            'tests'
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        
        print("✅ Directory structure created/verified")
    
    @staticmethod
    def save_results(results, filename, format='csv'):
        """Save results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{filename}_{timestamp}"
        
        if format == 'csv':
            if isinstance(results, dict):
                results_df = pd.DataFrame([results])
            else:
                results_df = pd.DataFrame(results)
            
            filepath = f"results/reports/{filename}.csv"
            results_df.to_csv(filepath, index=False)
            
        elif format == 'json':
            filepath = f"results/reports/{filename}.json"
            with open(filepath, 'w') as f:
                json.dump(results, f, indent=2)
        
        print(f"💾 Results saved to: {filepath}")
        return filepath
    
    @staticmethod
    def load_results(filename):
        """Load results from file"""
        filepath = f"results/reports/{filename}"
        
        if os.path.exists(filepath + '.csv'):
            return pd.read_csv(filepath + '.csv')
        elif os.path.exists(filepath + '.json'):
            with open(filepath + '.json', 'r') as f:
                return json.load(f)
        else:
            raise FileNotFoundError(f"Results file not found: {filepath}")
    
    @staticmethod
    def generate_sample_patient(dataset_type='synthetic'):
        """Generate sample patient data for prediction"""
        if dataset_type == 'synthetic':
            return {
                'age': 45,
                'body_temperature': 99.5,
                'cough_intensity': 7,
                'breathing_difficulty': 6,
                'oxygen_saturation': 95,
                'vaccination_status': 1,
                'white_blood_cells': 8500
            }
        elif dataset_type == 'symptoms':
            return {
                'fever': 1,
                'cough': 1,
                'fatigue': 1,
                'breathing_difficulty': 0,
                'chest_pain': 0,
                'symptom_duration': 7,
                'symptom_severity': 8,
                'age': 45
            }
        elif dataset_type == 'demographics':
            return {
                'age': 65,
                'gender': 1,
                'bmi': 28,
                'smoking_status': 2,
                'diabetes': 1,
                'hypertension': 1,
                'income_level': 0,
                'healthcare_access': 3
            }
        elif dataset_type == 'vaccination':
            return {
                'age': 45,
                'doses_received': 2,
                'days_since_last_dose': 120,
                'previous_infection': 0,
                'antibody_level': 85,
                'exposure_frequency': 7,
                'mask_usage': 3,
                'comorbidity_count': 1
            }
    
    @staticmethod
    def calculate_risk_level(severity_score):
        """Calculate risk level based on severity score"""
        if severity_score > 20:
            return "🔴 HIGH RISK", "Immediate medical attention recommended"
        elif severity_score > 10:
            return "🟡 MEDIUM RISK", "Monitor closely and consult doctor"
        else:
            return "🟢 LOW RISK", "Continue monitoring"
    
    @staticmethod
    def format_percentage(value):
        """Format value as percentage"""
        return f"{value:.2%}"
    
    @staticmethod
    def get_model_performance_summary(results_dict):
        """Generate a summary of model performances"""
        summary = {}
        
        for model_name, results in results_dict.items():
            if 'accuracy' in results:
                summary[model_name] = {
                    'metric': 'Accuracy',
                    'value': results['accuracy'],
                    'formatted': f"{results['accuracy']:.4f}"
                }
            elif 'r2' in results:
                summary[model_name] = {
                    'metric': 'R² Score', 
                    'value': results['r2'],
                    'formatted': f"{results['r2']:.4f}"
                }
            elif 'silhouette_score' in results:
                summary[model_name] = {
                    'metric': 'Silhouette Score',
                    'value': results['silhouette_score'],
                    'formatted': f"{results['silhouette_score']:.4f}"
                }
        
        return summary
    
    @staticmethod
    def print_banner(text):
        """Print formatted banner"""
        print("\n" + "="*60)
        print(f"🎯 {text}")
        print("="*60)
    
    @staticmethod
    def print_success(message):
        """Print success message"""
        print(f"✅ {message}")
    
    @staticmethod
    def print_error(message):
        """Print error message"""
        print(f"❌ {message}")
    
    @staticmethod
    def print_warning(message):
        """Print warning message"""
        print(f"⚠️  {message}")