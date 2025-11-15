"""
Batch analysis script for COVID-19 AI Analyzer
"""

from interactive_covid_analyzer import InteractiveCOVIDAnalyzer
import pandas as pd
import os
from datetime import datetime

def run_batch_analysis():
    """Run analysis on all datasets with all algorithms"""
    print("🔍 STARTING BATCH ANALYSIS ON ALL DATASETS...")
    
    analyzer = InteractiveCOVIDAnalyzer()
    
    # Generate all datasets
    analyzer.generate_all_datasets()
    
    datasets = ['COVID-19 Synthetic', 'COVID-19 Symptoms', 
                'Patient Demographics', 'Vaccination Impact']
    
    all_results = []
    
    for dataset in datasets:
        print(f"\n📊 Analyzing {dataset}...")
        print("-" * 40)
        
        analyzer.load_dataset(dataset)
        
        # Run all algorithms
        try:
            analyzer.implement_knn()
            knn_acc = analyzer.results.get('knn', {}).get('accuracy', 0)
        except:
            knn_acc = 0
            
        try:
            analyzer.implement_naive_bayes()
            nb_acc = analyzer.results.get('naive_bayes', {}).get('accuracy', 0)
        except:
            nb_acc = 0
            
        try:
            analyzer.implement_multiple_regression()
            reg_r2 = analyzer.results.get('multiple_regression', {}).get('r2', 0)
        except:
            reg_r2 = 0
            
        try:
            analyzer.implement_kmeans()
            km_silhouette = analyzer.results.get('kmeans', {}).get('silhouette_score', 0)
        except:
            km_silhouette = 0
        
        # Collect results
        dataset_results = {
            'Dataset': dataset,
            'KNN_Accuracy': knn_acc,
            'Naive_Bayes_Accuracy': nb_acc,
            'Regression_R2': reg_r2,
            'KMeans_Silhouette': km_silhouette,
            'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        all_results.append(dataset_results)
        
        print(f"✅ Completed analysis for {dataset}")
    
    # Save results to CSV
    results_df = pd.DataFrame(all_results)
    
    # Ensure results directory exists
    os.makedirs('results/reports', exist_ok=True)
    
    results_file = 'results/reports/batch_analysis_results.csv'
    results_df.to_csv(results_file, index=False)
    
    print(f"\n🎉 BATCH ANALYSIS COMPLETED!")
    print(f"📁 Results saved to: {results_file}")
    print("\n📊 Summary of Results:")
    print(results_df.round(4))
    
    # Find best performing dataset
    best_dataset = results_df.loc[results_df['KNN_Accuracy'].idxmax()]
    print(f"\n🏆 Best Performing Dataset: {best_dataset['Dataset']}")
    print(f"   KNN Accuracy: {best_dataset['KNN_Accuracy']:.4f}")
    
    return results_df

def generate_performance_report():
    """Generate a comprehensive performance report"""
    try:
        results_df = run_batch_analysis()
        
        # Create summary statistics
        summary = {
            'Total_Datasets': len(results_df),
            'Average_KNN_Accuracy': results_df['KNN_Accuracy'].mean(),
            'Average_Naive_Bayes_Accuracy': results_df['Naive_Bayes_Accuracy'].mean(),
            'Average_Regression_R2': results_df['Regression_R2'].mean(),
            'Best_KNN_Accuracy': results_df['KNN_Accuracy'].max(),
            'Best_Dataset': results_df.loc[results_df['KNN_Accuracy'].idxmax(), 'Dataset']
        }
        
        # Save summary
        summary_df = pd.DataFrame([summary])
        summary_file = 'results/reports/performance_summary.csv'
        summary_df.to_csv(summary_file, index=False)
        
        print(f"\n📈 Performance Summary saved to: {summary_file}")
        print("📋 Summary Statistics:")
        for key, value in summary.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.4f}")
            else:
                print(f"   {key}: {value}")
                
    except Exception as e:
        print(f"❌ Error in batch analysis: {e}")

if __name__ == "__main__":
    generate_performance_report()