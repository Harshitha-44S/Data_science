"""
Configuration settings for COVID-19 AI Analyzer
"""

# Dataset configurations
DATASET_CONFIG = {
    'synthetic': {
        'n_samples': 1000,
        'random_state': 42
    },
    'symptoms': {
        'n_samples': 800,
        'random_state': 42
    },
    'demographics': {
        'n_samples': 600,
        'random_state': 42
    },
    'vaccination': {
        'n_samples': 500,
        'random_state': 42
    }
}

# Model configurations
MODEL_CONFIG = {
    'knn': {
        'k_range': (1, 21),
        'cv_folds': 5
    },
    'kmeans': {
        'k_range': (2, 8),
        'random_state': 42
    },
    'test_size': 0.2,
    'random_state': 42
}

# Visualization configurations
VISUALIZATION_CONFIG = {
    'figure_size': (12, 8),
    'style': 'seaborn-v0_8',
    'color_palette': 'viridis',
    'dpi': 100
}

# Feature configurations
FEATURE_CONFIG = {
    'synthetic': {
        'classification': ['age', 'body_temperature', 'cough_intensity', 
                         'breathing_difficulty', 'oxygen_saturation', 
                         'vaccination_status', 'white_blood_cells'],
        'regression': ['age', 'body_temperature', 'cough_intensity',
                     'breathing_difficulty', 'oxygen_saturation',
                     'comorbidities', 'vaccination_status'],
        'clustering': ['age', 'body_temperature', 'cough_intensity',
                     'breathing_difficulty', 'oxygen_saturation']
    }
}