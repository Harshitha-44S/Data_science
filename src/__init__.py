"""
COVID-19 AI Analyzer - Source Package
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "Comprehensive COVID-19 data analysis using multiple ML algorithms"

# Import key classes for easier access
from .data_loader import DataLoader
from .preprocessor import DataPreprocessor
from .knn_analyzer import KNNAnalyzer
from .kmeans_analyzer import KMeansAnalyzer
from .regression_analyzer import RegressionAnalyzer
from .naive_bayes_analyzer import NaiveBayesAnalyzer
from .visualizer import Visualizer
from .utils import Utilities

__all__ = [
    'DataLoader',
    'DataPreprocessor', 
    'KNNAnalyzer',
    'KMeansAnalyzer',
    'RegressionAnalyzer',
    'NaiveBayesAnalyzer',
    'Visualizer',
    'Utilities'
]