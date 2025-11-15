import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, classification_report, 
                           confusion_matrix, mean_squared_error, r2_score,
                           silhouette_score, roc_curve, auc)
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Configure the page
st.set_page_config(
    page_title="COVID-19 AI Analyzer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

class COVIDDashboard:
    def __init__(self):
        self.datasets = {}
        self.models = {}
        self.results = {}
        self.current_dataset = None
        self.data_dict = None
        
    def generate_datasets(self):
        """Generate all COVID-19 datasets"""
        # COVID-19 Synthetic Dataset
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'age': np.random.randint(18, 80, n_samples),
            'body_temperature': np.random.normal(98.6, 1, n_samples),
            'cough_intensity': np.random.randint(0, 10, n_samples),
            'breathing_difficulty': np.random.randint(0, 10, n_samples),
            'oxygen_saturation': np.random.normal(98, 2, n_samples),
            'days_since_exposure': np.random.randint(0, 14, n_samples),
            'comorbidities': np.random.randint(0, 3, n_samples),
            'vaccination_status': np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3]),
        }
        
        df = pd.DataFrame(data)
        
        # Generate target variables
        df['severity_score'] = (
            df['age'] * 0.1 +
            df['body_temperature'] * 0.5 +
            df['cough_intensity'] * 0.3 +
            df['breathing_difficulty'] * 0.8 +
            df['oxygen_saturation'] * -0.2 +
            df['comorbidities'] * 0.6 +
            np.random.normal(0, 2, n_samples)
        )
        
        covid_prob = 1 / (1 + np.exp(-(
            df['body_temperature'] * 0.3 +
            df['cough_intensity'] * 0.4 +
            df['breathing_difficulty'] * 0.5 +
            df['days_since_exposure'] * 0.2 -
            df['vaccination_status'] * 0.7
        )))
        df['covid_positive'] = (covid_prob > 0.5).astype(int)
        
        # Risk categories
        risk_values = []
        for score in df['severity_score']:
            if score < 10:
                risk_values.append('Low')
            elif score < 20:
                risk_values.append('Medium')
            else:
                risk_values.append('High')
        df['risk_category'] = risk_values
        
        self.datasets['COVID-19 Synthetic'] = df
        return True

    def prepare_data(self, dataset_name):
        """Prepare data for ML algorithms"""
        if dataset_name not in self.datasets:
            return False
            
        df = self.datasets[dataset_name]
        self.current_dataset = dataset_name
        
        features_classification = ['age', 'body_temperature', 'cough_intensity', 
                                 'breathing_difficulty', 'oxygen_saturation', 
                                 'vaccination_status', 'comorbidities']
        features_regression = ['age', 'body_temperature', 'cough_intensity',
                             'breathing_difficulty', 'oxygen_saturation',
                             'comorbidities', 'vaccination_status']
        features_clustering = ['age', 'body_temperature', 'cough_intensity',
                             'breathing_difficulty', 'oxygen_saturation']
        
        # Prepare data
        X_class = df[features_classification]
        y_class = df['covid_positive']
        
        X_reg = df[features_regression]
        y_reg = df['severity_score']
        
        X_cluster = df[features_clustering]
        
        # Split and scale
        X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
            X_class, y_class, test_size=0.2, random_state=42, stratify=y_class
        )
        
        X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
            X_reg, y_reg, test_size=0.2, random_state=42
        )
        
        scaler = StandardScaler()
        X_train_class_scaled = scaler.fit_transform(X_train_class)
        X_test_class_scaled = scaler.transform(X_test_class)
        
        X_train_reg_scaled = scaler.fit_transform(X_train_reg)
        X_test_reg_scaled = scaler.transform(X_test_reg)
        
        X_cluster_scaled = scaler.fit_transform(X_cluster)
        
        self.data_dict = {
            'classification': {
                'X_train': X_train_class_scaled, 'X_test': X_test_class_scaled,
                'y_train': y_train_class, 'y_test': y_test_class,
                'feature_names': features_classification
            },
            'regression': {
                'X_train': X_train_reg_scaled, 'X_test': X_test_reg_scaled,
                'y_train': y_train_reg, 'y_test': y_test_reg,
                'feature_names': features_regression
            },
            'clustering': {
                'X': X_cluster_scaled,
                'feature_names': features_clustering
            },
            'scaler': scaler
        }
        return True

    def run_knn(self):
        """Run K-Nearest Neighbors analysis"""
        if self.data_dict is None:
            return False
            
        data = self.data_dict['classification']
        
        with st.spinner('Finding optimal K and training KNN...'):
            # Find optimal k
            k_range = range(1, 21)
            k_scores = []
            
            for k in k_range:
                knn = KNeighborsClassifier(n_neighbors=k)
                scores = cross_val_score(knn, data['X_train'], data['y_train'], cv=5)
                k_scores.append(scores.mean())
            
            optimal_k = k_range[np.argmax(k_scores)]
            
            # Train model
            knn_classifier = KNeighborsClassifier(n_neighbors=optimal_k)
            knn_classifier.fit(data['X_train'], data['y_train'])
            y_pred = knn_classifier.predict(data['X_test'])
            
            self.models['knn_classifier'] = knn_classifier
            self.results['knn'] = {
                'accuracy': accuracy_score(data['y_test'], y_pred),
                'optimal_k': optimal_k,
                'k_scores': k_scores,
                'confusion_matrix': confusion_matrix(data['y_test'], y_pred)
            }
        
        return True

    def run_kmeans(self):
        """Run K-Means clustering"""
        if self.data_dict is None:
            return False
            
        data = self.data_dict['clustering']
        
        with st.spinner('Finding optimal clusters and running K-Means...'):
            # Find optimal k
            k_range = range(2, 8)
            wcss = []
            silhouette_scores = []
            
            for k in k_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(data['X'])
                wcss.append(kmeans.inertia_)
                silhouette_scores.append(silhouette_score(data['X'], kmeans.labels_))
            
            optimal_k = k_range[np.argmax(silhouette_scores)]
            
            # Final clustering
            final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
            cluster_labels = final_kmeans.fit_predict(data['X'])
            
            self.models['kmeans'] = final_kmeans
            self.results['kmeans'] = {
                'optimal_k': optimal_k,
                'silhouette_score': silhouette_scores[np.argmax(silhouette_scores)],
                'cluster_labels': cluster_labels,
                'wcss': wcss,
                'silhouette_scores': silhouette_scores
            }
        
        return True

    def run_regression(self):
        """Run Multiple Regression"""
        if self.data_dict is None:
            return False
            
        data = self.data_dict['regression']
        
        with st.spinner('Training Multiple Regression model...'):
            # Train model
            regression_model = LinearRegression()
            regression_model.fit(data['X_train'], data['y_train'])
            
            # Predictions
            y_pred = regression_model.predict(data['X_test'])
            
            self.models['multiple_regression'] = regression_model
            self.results['multiple_regression'] = {
                'mse': mean_squared_error(data['y_test'], y_pred),
                'r2': r2_score(data['y_test'], y_pred),
                'coefficients': regression_model.coef_,
                'intercept': regression_model.intercept_,
                'predictions': y_pred
            }
        
        return True

    def run_naive_bayes(self):
        """Run Naive Bayes"""
        if self.data_dict is None:
            return False
            
        data = self.data_dict['classification']
        
        with st.spinner('Training Naive Bayes model...'):
            # Train model
            nb_classifier = GaussianNB()
            nb_classifier.fit(data['X_train'], data['y_train'])
            
            # Predictions
            y_pred = nb_classifier.predict(data['X_test'])
            y_pred_proba = nb_classifier.predict_proba(data['X_test'])
            
            self.models['naive_bayes'] = nb_classifier
            self.results['naive_bayes'] = {
                'accuracy': accuracy_score(data['y_test'], y_pred),
                'confusion_matrix': confusion_matrix(data['y_test'], y_pred),
                'prediction_probabilities': y_pred_proba
            }
        
        return True

    def plot_knn_results(self):
        """Plot KNN results"""
        if 'knn' not in self.results:
            return
            
        results = self.results['knn']
        
        # Create two columns
        col1, col2 = st.columns(2)
        
        with col1:
            # K vs Accuracy plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(1, 21)), 
                y=results['k_scores'],
                mode='lines+markers',
                name='CV Accuracy',
                line=dict(color='blue', width=3)
            ))
            fig.add_trace(go.Scatter(
                x=[results['optimal_k']], 
                y=[max(results['k_scores'])],
                mode='markers',
                name=f'Optimal K ({results["optimal_k"]})',
                marker=dict(size=15, color='red')
            ))
            fig.update_layout(
                title='KNN: Finding Optimal K',
                xaxis_title='Number of Neighbors (K)',
                yaxis_title='Cross-Validation Accuracy',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Confusion Matrix
            cm = results['confusion_matrix']
            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale='Blues',
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Negative', 'Positive'],
                y=['Negative', 'Positive']
            )
            fig.update_layout(
                title=f'Confusion Matrix (Accuracy: {results["accuracy"]:.4f})',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

    def plot_kmeans_results(self):
        """Plot K-Means results"""
        if 'kmeans' not in self.results:
            return
            
        results = self.results['kmeans']
        data = self.data_dict['clustering']
        
        # Dimensionality reduction for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(data['X'])
        
        # Create subplots
        col1, col2 = st.columns(2)
        
        with col1:
            # Elbow curve and Silhouette scores
            fig = make_subplots(rows=1, cols=2, subplot_titles=('Elbow Method', 'Silhouette Scores'))
            
            # Elbow curve
            fig.add_trace(
                go.Scatter(x=list(range(2, 8)), y=results['wcss'], 
                          mode='lines+markers', name='WCSS', line=dict(color='red')),
                row=1, col=1
            )
            
            # Silhouette scores
            fig.add_trace(
                go.Scatter(x=list(range(2, 8)), y=results['silhouette_scores'],
                          mode='lines+markers', name='Silhouette', line=dict(color='blue')),
                row=1, col=2
            )
            
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # PCA visualization
            fig = px.scatter(
                x=X_pca[:, 0], y=X_pca[:, 1],
                color=results['cluster_labels'],
                title=f'K-Means Clustering (K={results["optimal_k"]})',
                labels={'x': 'PC1', 'y': 'PC2', 'color': 'Cluster'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    def plot_regression_results(self):
        """Plot Regression results"""
        if 'multiple_regression' not in self.results:
            return
            
        results = self.results['multiple_regression']
        data = self.data_dict['regression']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Actual vs Predicted
            fig = px.scatter(
                x=data['y_test'], y=results['predictions'],
                title=f'Actual vs Predicted (R² = {results["r2"]:.4f})',
                labels={'x': 'Actual', 'y': 'Predicted'}
            )
            fig.add_trace(
                go.Scatter(x=[data['y_test'].min(), data['y_test'].max()],
                          y=[data['y_test'].min(), data['y_test'].max()],
                          mode='lines', name='Perfect Fit', line=dict(dash='dash', color='red'))
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': data['feature_names'],
                'coefficient': results['coefficients'],
                'abs_coefficient': np.abs(results['coefficients'])
            }).sort_values('abs_coefficient', ascending=True)
            
            fig = px.bar(
                feature_importance,
                y='feature',
                x='coefficient',
                title='Feature Coefficients',
                orientation='h'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    def plot_naive_bayes_results(self):
        """Plot Naive Bayes results"""
        if 'naive_bayes' not in self.results:
            return
            
        results = self.results['naive_bayes']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            cm = results['confusion_matrix']
            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale='Blues',
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Negative', 'Positive'],
                y=['Negative', 'Positive']
            )
            fig.update_layout(
                title=f'Confusion Matrix (Accuracy: {results["accuracy"]:.4f})',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Probability distribution
            probabilities = results['prediction_probabilities'][:, 1]
            fig = px.histogram(
                x=probabilities,
                nbins=20,
                title='Probability Distribution',
                labels={'x': 'Predicted Probability (Positive)'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    def show_comparison(self):
        """Show algorithm comparison"""
        if not self.results:
            st.warning("No results to compare. Please run some algorithms first.")
            return
        
        comparison_data = []
        
        if 'knn' in self.results:
            comparison_data.append({
                'Algorithm': 'K-Nearest Neighbors',
                'Score': self.results['knn']['accuracy'],
                'Metric': 'Accuracy'
            })
        
        if 'naive_bayes' in self.results:
            comparison_data.append({
                'Algorithm': 'Naive Bayes',
                'Score': self.results['naive_bayes']['accuracy'],
                'Metric': 'Accuracy'
            })
        
        if 'multiple_regression' in self.results:
            comparison_data.append({
                'Algorithm': 'Multiple Regression',
                'Score': self.results['multiple_regression']['r2'],
                'Metric': 'R² Score'
            })
        
        if 'kmeans' in self.results:
            comparison_data.append({
                'Algorithm': 'K-Means Clustering',
                'Score': self.results['kmeans']['silhouette_score'],
                'Metric': 'Silhouette Score'
            })
        
        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            
            fig = px.bar(
                df_comparison,
                x='Algorithm',
                y='Score',
                color='Algorithm',
                title='Algorithm Performance Comparison',
                text='Score'
            )
            fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig.update_layout(showlegend=False, height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show best algorithm
            best_algo = df_comparison.loc[df_comparison['Score'].idxmax()]
            st.success(f"🏆 **Best Performing Algorithm**: {best_algo['Algorithm']} ({best_algo['Metric']}: {best_algo['Score']:.4f})")

# Initialize the dashboard
dashboard = COVIDDashboard()

# Main dashboard layout
def main():
    # Header
    st.title("🏥 COVID-19 AI Analyzer Dashboard")
    st.markdown("### Comprehensive Machine Learning Analysis of COVID-19 Data")
    
    # Initialize datasets
    if not dashboard.datasets:
        with st.spinner('Generating COVID-19 datasets...'):
            dashboard.generate_datasets()
    
    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    st.sidebar.markdown("---")
    
    # Dataset selection
    dataset_option = st.sidebar.selectbox(
        "📊 Select Dataset",
        list(dashboard.datasets.keys())
    )
    
    if st.sidebar.button("🔄 Load Dataset"):
        with st.spinner(f'Loading {dataset_option}...'):
            if dashboard.prepare_data(dataset_option):
                st.sidebar.success(f"✅ {dataset_option} loaded successfully!")
            else:
                st.sidebar.error("❌ Failed to load dataset")
    
    # Algorithm selection
    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 Machine Learning Algorithms")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        run_knn = st.button("🧠 KNN")
        run_kmeans = st.button("🔮 K-Means")
    
    with col2:
        run_regression = st.button("📈 Regression")
        run_naive_bayes = st.button("🎯 Naive Bayes")
    
    # Run all algorithms
    run_all = st.sidebar.button("🚀 Run All Algorithms")
    
    # Main content area
    if dashboard.current_dataset:
        st.header(f"📊 Current Dataset: {dashboard.current_dataset}")
        
        # Dataset info
        with st.expander("📋 Dataset Information"):
            df = dashboard.datasets[dashboard.current_dataset]
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Samples", len(df))
            with col2:
                st.metric("Features", len(df.columns))
            with col3:
                positive_cases = df['covid_positive'].sum()
                st.metric("COVID Positive Cases", f"{positive_cases} ({positive_cases/len(df)*100:.1f}%)")
            
            st.dataframe(df.head(10), use_container_width=True)
        
        # Run algorithms based on button clicks
        if run_knn or run_all:
            with st.container():
                st.subheader("🧠 K-Nearest Neighbors Analysis")
                if dashboard.run_knn():
                    dashboard.plot_knn_results()
                    st.success(f"✅ KNN completed with accuracy: {dashboard.results['knn']['accuracy']:.4f}")
                else:
                    st.error("❌ Failed to run KNN")
        
        if run_kmeans or run_all:
            with st.container():
                st.subheader("🔮 K-Means Clustering Analysis")
                if dashboard.run_kmeans():
                    dashboard.plot_kmeans_results()
                    st.success(f"✅ K-Means completed with silhouette score: {dashboard.results['kmeans']['silhouette_score']:.4f}")
                else:
                    st.error("❌ Failed to run K-Means")
        
        if run_regression or run_all:
            with st.container():
                st.subheader("📈 Multiple Regression Analysis")
                if dashboard.run_regression():
                    dashboard.plot_regression_results()
                    st.success(f"✅ Regression completed with R² score: {dashboard.results['multiple_regression']['r2']:.4f}")
                else:
                    st.error("❌ Failed to run Regression")
        
        if run_naive_bayes or run_all:
            with st.container():
                st.subheader("🎯 Naive Bayes Analysis")
                if dashboard.run_naive_bayes():
                    dashboard.plot_naive_bayes_results()
                    st.success(f"✅ Naive Bayes completed with accuracy: {dashboard.results['naive_bayes']['accuracy']:.4f}")
                else:
                    st.error("❌ Failed to run Naive Bayes")
        
        # Show comparison if we have results
        if dashboard.results and (run_all or st.sidebar.button("🏆 Compare Algorithms")):
            st.header("🏆 Algorithm Comparison")
            dashboard.show_comparison()
    
    else:
        st.info("👈 Please select a dataset from the sidebar and click 'Load Dataset' to get started!")
        
        # Show sample data preview
        with st.expander("📊 Preview Available Datasets"):
            for name, df in dashboard.datasets.items():
                st.write(f"**{name}** - {len(df)} samples, {len(df.columns)} features")
                st.dataframe(df.head(5), use_container_width=True)
                st.markdown("---")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center'>
            <p>Built with  using Streamlit | COVID-19 AI Analyzer Dashboard</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()