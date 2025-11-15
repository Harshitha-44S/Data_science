"""
🏥 COVID-19 AI Analyzer - Main Entry Point
Author: Your Name
Date: 2024
"""

from interactive_covid_analyzer import InteractiveCOVIDAnalyzer
import warnings
warnings.filterwarnings('ignore')

def main():
    """Main function to run the COVID-19 AI Analyzer"""
    print("🚀 Starting COVID-19 AI Analyzer...")
    print("=" * 60)
    
    # Initialize and run the analyzer
    analyzer = InteractiveCOVIDAnalyzer()
    analyzer.run()

if __name__ == "__main__":
    main()