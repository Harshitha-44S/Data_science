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
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score, silhouette_score
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Configure the page with dark theme
st.set_page_config(
    page_title="COVID-19 AI Analyzer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark mode and gradient buttons
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stButton>button {
        width: 100%;
        height: 60px;
        font-weight: bold;
        font-size: 16px;
        border: none;
        border-radius: 10px;
        margin: 5px 0;
        transition: all 0.3s ease;
    }
    .knn-button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .knn-button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        transform: translateY(-2px);
    }
    .kmeans-button {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    .kmeans-button:hover {
        background: linear-gradient(135deg, #f5576c 0%, #f093fb 100%);
        transform: translateY(-2px);
    }
    .regression-button {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
    }
    .regression-button:hover {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        transform: translateY(-2px);
    }
    .naive-bayes-button {
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        color: white;
    }
    .naive-bayes-button:hover {
        background: linear-gradient(135deg, #38f9d7 0%, #43e97b 100%);
        transform: translateY(-2px);
    }
    .all-button {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        color: white;
    }
    .all-button:hover {
        background: linear-gradient(135deg, #fecfef 0%, #ff9a9e 100%);
        transform: translateY(-2px);
    }
    .compare-button {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        color: #0E1117;
    }
    .compare-button:hover {
        background: linear-gradient(135deg, #fed6e3 0%, #a8edea 100%);
        transform: translateY(-2px);
    }
    .stMetric {
        background-color: #262730;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #FF4B4B;
    }
    .dataset-info {
        background-color: #262730;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

class COVIDDashboard:
    def __init__(self):
        self.datasets = {}
        self.models = {}
        self.results = {}
        self.current_dataset = None
        self.data_dict = None
        self.setup_dark_theme()
        
    def setup_dark_theme(self):
        """Setup dark theme for matplotlib"""
        plt.style.use('dark_background')
        sns.set_palette("husl")
        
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
        
        # Risk categories - FIXED: Use simple loop instead of np.select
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
        """Prepare data for ML algorithms - FIXED VERSION"""
        if dataset_name not in self.datasets:
            st.error(f"Dataset '{dataset_name}' not found!")
            return False
            
        try:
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
            
        except Exception as e:
            st.error(f"Error preparing data: {str(e)}")
            return False

    def run_knn(self):
        """Run K-Nearest Neighbors - FIXED VERSION"""
        try:
            if self.data_dict is None:
                st.error("No data loaded. Please load a dataset first.")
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
                    'confusion_matrix': confusion_matrix(data['y_test'], y_pred),
                    'feature_names': data['feature_names']
                }
            
            return True
            
        except Exception as e:
            st.error(f"Error running KNN: {str(e)}")
            return False

    def run_kmeans(self):
        """Run K-Means clustering - FIXED VERSION"""
        try:
            if self.data_dict is None:
                st.error("No data loaded. Please load a dataset first.")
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
                    'silhouette_scores': silhouette_scores,
                    'feature_names': data['feature_names']
                }
            
            return True
            
        except Exception as e:
            st.error(f"Error running K-Means: {str(e)}")
            return False

    def run_regression(self):
        """Run Multiple Regression - FIXED VERSION"""
        try:
            if self.data_dict is None:
                st.error("No data loaded. Please load a dataset first.")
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
                    'predictions': y_pred,
                    'y_test': data['y_test'],
                    'feature_names': data['feature_names']
                }
            
            return True
            
        except Exception as e:
            st.error(f"Error running Regression: {str(e)}")
            return False

    def run_naive_bayes(self):
        """Run Naive Bayes - FIXED VERSION"""
        try:
            if self.data_dict is None:
                st.error("No data loaded. Please load a dataset first.")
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
                    'prediction_probabilities': y_pred_proba,
                    'feature_names': data['feature_names']
                }
            
            return True
            
        except Exception as e:
            st.error(f"Error running Naive Bayes: {str(e)}")
            return False

    def plot_knn_results(self):
        """Plot KNN results with dark theme"""
        if 'knn' not in self.results:
            return
            
        results = self.results['knn']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # K vs Accuracy plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(1, 21)), 
                y=results['k_scores'],
                mode='lines+markers',
                name='CV Accuracy',
                line=dict(color='#00D4AA', width=3),
                marker=dict(size=8, color='#00D4AA')
            ))
            fig.add_trace(go.Scatter(
                x=[results['optimal_k']], 
                y=[max(results['k_scores'])],
                mode='markers',
                name=f'Optimal K ({results["optimal_k"]})',
                marker=dict(size=15, color='#FF6B6B')
            ))
            fig.update_layout(
                title='KNN: Finding Optimal K',
                xaxis_title='Number of Neighbors (K)',
                yaxis_title='Cross-Validation Accuracy',
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='#444'),
                yaxis=dict(gridcolor='#444')
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Confusion Matrix
            cm = results['confusion_matrix']
            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale='Viridis',
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Negative', 'Positive'],
                y=['Negative', 'Positive']
            )
            fig.update_layout(
                title=f'Confusion Matrix (Accuracy: {results["accuracy"]:.4f})',
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white')
            )
            st.plotly_chart(fig, use_container_width=True)

    def plot_kmeans_results(self):
        """Plot K-Means results with dark theme"""
        if 'kmeans' not in self.results:
            return
            
        results = self.results['kmeans']
        data = self.data_dict['clustering']
        
        # Dimensionality reduction for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(data['X'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Elbow curve and Silhouette scores
            fig = make_subplots(rows=1, cols=2, 
                              subplot_titles=('Elbow Method', 'Silhouette Scores'))
            
            # Elbow curve
            fig.add_trace(
                go.Scatter(x=list(range(2, 8)), y=results['wcss'], 
                          mode='lines+markers', name='WCSS', 
                          line=dict(color='#FF6B6B', width=3),
                          marker=dict(size=8)),
                row=1, col=1
            )
            
            # Silhouette scores
            fig.add_trace(
                go.Scatter(x=list(range(2, 8)), y=results['silhouette_scores'],
                          mode='lines+markers', name='Silhouette', 
                          line=dict(color='#4ECDC4', width=3),
                          marker=dict(size=8)),
                row=1, col=2
            )
            
            fig.update_layout(
                height=400,
                showlegend=False,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white')
            )
            fig.update_xaxes(gridcolor='#444', row=1, col=1)
            fig.update_yaxes(gridcolor='#444', row=1, col=1)
            fig.update_xaxes(gridcolor='#444', row=1, col=2)
            fig.update_yaxes(gridcolor='#444', row=1, col=2)
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # PCA visualization
            fig = px.scatter(
                x=X_pca[:, 0], y=X_pca[:, 1],
                color=results['cluster_labels'].astype(str),
                title=f'K-Means Clustering (K={results["optimal_k"]})',
                labels={'x': 'PC1', 'y': 'PC2', 'color': 'Cluster'},
                color_discrete_sequence=px.colors.qualitative.Vivid
            )
            fig.update_layout(
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='#444'),
                yaxis=dict(gridcolor='#444')
            )
            st.plotly_chart(fig, use_container_width=True)

    def plot_regression_results(self):
        """Plot Regression results with dark theme"""
        if 'multiple_regression' not in self.results:
            return
            
        results = self.results['multiple_regression']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Actual vs Predicted
            fig = px.scatter(
                x=results['y_test'], y=results['predictions'],
                title=f'Actual vs Predicted (R² = {results["r2"]:.4f})',
                labels={'x': 'Actual Severity', 'y': 'Predicted Severity'},
                color_discrete_sequence=['#00D4AA']
            )
            fig.add_trace(
                go.Scatter(x=[results['y_test'].min(), results['y_test'].max()],
                          y=[results['y_test'].min(), results['y_test'].max()],
                          mode='lines', name='Perfect Fit', 
                          line=dict(dash='dash', color='#FF6B6B', width=2))
            )
            fig.update_layout(
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='#444'),
                yaxis=dict(gridcolor='#444')
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': results['feature_names'],
                'coefficient': results['coefficients'],
                'abs_coefficient': np.abs(results['coefficients'])
            }).sort_values('abs_coefficient', ascending=True)
            
            fig = px.bar(
                feature_importance,
                y='feature',
                x='coefficient',
                title='Feature Coefficients',
                orientation='h',
                color='abs_coefficient',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='#444'),
                yaxis=dict(gridcolor='#444'),
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

    def plot_naive_bayes_results(self):
        """Plot Naive Bayes results with dark theme"""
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
                color_continuous_scale='Viridis',
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Negative', 'Positive'],
                y=['Negative', 'Positive']
            )
            fig.update_layout(
                title=f'Confusion Matrix (Accuracy: {results["accuracy"]:.4f})',
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white')
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Probability distribution
            probabilities = results['prediction_probabilities'][:, 1]
            fig = px.histogram(
                x=probabilities,
                nbins=20,
                title='Probability Distribution',
                labels={'x': 'Predicted Probability (Positive)'},
                color_discrete_sequence=['#FFD93D']
            )
            fig.update_layout(
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='#444'),
                yaxis=dict(gridcolor='#444'),
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

    def show_comparison(self):
        """Show algorithm comparison with dark theme"""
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
                text='Score',
                color_discrete_sequence=px.colors.qualitative.Vivid
            )
            fig.update_traces(
                texttemplate='%{text:.4f}', 
                textposition='outside',
                marker_line_color='white',
                marker_line_width=1.5
            )
            fig.update_layout(
                showlegend=False, 
                height=500,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='#444'),
                yaxis=dict(gridcolor='#444')
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Show best algorithm
            best_algo = df_comparison.loc[df_comparison['Score'].idxmax()]
            st.success(f"🏆 **Best Performing Algorithm**: {best_algo['Algorithm']} ({best_algo['Metric']}: {best_algo['Score']:.4f})")

# Initialize the dashboard
dashboard = COVIDDashboard()

# Main dashboard layout
def main():
    # Header with dark theme
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
        <h1 style='color: white; text-align: center; margin: 0;'>🏥 COVID-19 AI Analyzer Dashboard</h1>
        <p style='color: white; text-align: center; margin: 5px 0 0 0; font-size: 18px;'>Comprehensive Machine Learning Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize datasets
    if not dashboard.datasets:
        with st.spinner('Generating COVID-19 datasets...'):
            dashboard.generate_datasets()
    
    # Sidebar with dark theme
    with st.sidebar:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%); padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
            <h2 style='color: white; text-align: center; margin: 0;'>🎛️ Control Panel</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Dataset selection
        dataset_option = st.selectbox(
            "📊 Select Dataset",
            list(dashboard.datasets.keys())
        )
        
        if st.button("🔄 Load Dataset", use_container_width=True):
            with st.spinner(f'Loading {dataset_option}...'):
                if dashboard.prepare_data(dataset_option):
                    st.success(f"✅ {dataset_option} loaded successfully!")
                else:
                    st.error("❌ Failed to load dataset")
        
        st.markdown("---")
        st.subheader("🤖 Machine Learning Algorithms")
        
        # Algorithm buttons with gradient colors and same size
        run_knn = st.button("🧠 K-Nearest Neighbors", key="knn", use_container_width=True)
        run_kmeans = st.button("🔮 K-Means Clustering", key="kmeans", use_container_width=True)
        run_regression = st.button("📈 Multiple Regression", key="regression", use_container_width=True)
        run_naive_bayes = st.button("🎯 Naive Bayes", key="naive_bayes", use_container_width=True)
        
        st.markdown("---")
        
        # Action buttons
        run_all = st.button("🚀 Run All Algorithms", key="all", use_container_width=True)
        show_compare = st.button("🏆 Compare Algorithms", key="compare", use_container_width=True)
    
    # Main content area
    if dashboard.current_dataset:
        st.header(f"📊 Current Dataset: {dashboard.current_dataset}")
        
        # Dataset info with dark styling
        with st.expander("📋 Dataset Information", expanded=True):
            df = dashboard.datasets[dashboard.current_dataset]
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Samples", len(df))
            with col2:
                st.metric("Features", len(df.columns))
            with col3:
                positive_cases = df['covid_positive'].sum()
                st.metric("COVID Positive", f"{positive_cases} ({positive_cases/len(df)*100:.1f}%)")
            with col4:
                avg_severity = df['severity_score'].mean()
                st.metric("Avg Severity", f"{avg_severity:.1f}")
            
            st.dataframe(df.head(10), use_container_width=True)
        
        # Run algorithms based on button clicks
        if run_knn or run_all:
            with st.container():
                st.subheader("🧠 K-Nearest Neighbors Analysis")
                if dashboard.run_knn():
                    dashboard.plot_knn_results()
                    st.success(f"✅ KNN completed with accuracy: {dashboard.results['knn']['accuracy']:.4f}")
        
        if run_kmeans or run_all:
            with st.container():
                st.subheader("🔮 K-Means Clustering Analysis")
                if dashboard.run_kmeans():
                    dashboard.plot_kmeans_results()
                    st.success(f"✅ K-Means completed with silhouette score: {dashboard.results['kmeans']['silhouette_score']:.4f}")
        
        if run_regression or run_all:
            with st.container():
                st.subheader("📈 Multiple Regression Analysis")
                if dashboard.run_regression():
                    dashboard.plot_regression_results()
                    st.success(f"✅ Regression completed with R² score: {dashboard.results['multiple_regression']['r2']:.4f}")
        
        if run_naive_bayes or run_all:
            with st.container():
                st.subheader("🎯 Naive Bayes Analysis")
                if dashboard.run_naive_bayes():
                    dashboard.plot_naive_bayes_results()
                    st.success(f"✅ Naive Bayes completed with accuracy: {dashboard.results['naive_bayes']['accuracy']:.4f}")
        
        # Show comparison
        if show_compare or run_all:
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
        <div style='text-align: center; color: #666;'>
            <p>Built with  using Streamlit | COVID-19 AI Analyzer Dashboard | Dark Mode</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()