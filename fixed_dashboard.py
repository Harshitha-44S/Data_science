# ml_comparison_dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import make_classification, make_blobs, make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report, silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Data Science Algorithms Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for light mode and gradient buttons
st.markdown("""
<style>
    .main {
        background-color: #FFFFFF;
        color: #262730;
    }
    
    .stButton button {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4, #45B7D1, #96CEB4);
        color: white;
        border: none;
        padding: 12px 24px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 25px;
        font-weight: bold;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton button:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
    }
    
    .algorithm-card {
        background-color: #F8F9FA;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #4ECDC4;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .comparison-card {
        background-color: #F8F9FA;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #FF6B6B;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .header-text {
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1, #96CEB4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 20px;
    }
    
    .subtitle {
        text-align: center;
        color: #666666;
        margin-bottom: 40px;
        font-size: 1.2em;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        margin: 5px;
    }
    
    .best-algorithm {
        background: linear-gradient(135deg, #4ECDC4, #44A08D);
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        margin: 5px;
        border: 3px solid #FFD700;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<div class="header-text">🤖 Data Science Algorithms Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Explore, Compare and Select the Best Data Science Algorithm for Your Data</div>', unsafe_allow_html=True)

    # Create columns for buttons
    col1, col2, col3, col4, col5 = st.columns(5)

    # Initialize session state for algorithm selection
    if 'selected_algorithm' not in st.session_state:
        st.session_state.selected_algorithm = None

    # Algorithm buttons
    with col1:
        if st.button('🧠 K-Nearest Neighbors', key='knn'):
            st.session_state.selected_algorithm = 'knn'

    with col2:
        if st.button('🔍 K-Means Clustering', key='kmeans'):
            st.session_state.selected_algorithm = 'kmeans'

    with col3:
        if st.button('📈 Multiple Regression', key='regression'):
            st.session_state.selected_algorithm = 'regression'

    with col4:
        if st.button('🎯 Naive Bayes', key='naive_bayes'):
            st.session_state.selected_algorithm = 'naive_bayes'

    with col5:
        if st.button('🏆 Compare All Algorithms', key='compare'):
            st.session_state.selected_algorithm = 'compare'

    # Algorithm implementations
    if st.session_state.selected_algorithm == 'knn':
        knn_implementation()
    elif st.session_state.selected_algorithm == 'kmeans':
        kmeans_implementation()
    elif st.session_state.selected_algorithm == 'regression':
        regression_implementation()
    elif st.session_state.selected_algorithm == 'naive_bayes':
        naive_bayes_implementation()
    elif st.session_state.selected_algorithm == 'compare':
        compare_algorithms()
    else:
        show_welcome()

def show_welcome():
    st.markdown("""
    <div style='text-align: center; padding: 50px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 15px;'>
        <h2>🚀 Welcome to Data Science Algorithms Dashboard</h2>
        <p style='font-size: 1.2em;'>
            Click on any algorithm to explore it individually, or use the "Compare All Algorithms" 
            to see which one performs best!
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Quick overview cards
    st.subheader("📊 Available Algorithms")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div style='background-color: #F8F9FA; padding: 20px; border-radius: 10px; text-align: center; border-left: 4px solid #FF6B6B;'>
            <h4>🧠 K-Nearest Neighbors</h4>
            <p style='color: #666; font-size: 0.9em;'>Instance-based learning for classification and regression</p>
            <p style='color: #4ECDC4; font-weight: bold;'>Best for: Simple classification tasks</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background-color: #F8F9FA; padding: 20px; border-radius: 10px; text-align: center; border-left: 4px solid #4ECDC4;'>
            <h4>🔍 K-Means Clustering</h4>
            <p style='color: #666; font-size: 0.9em;'>Unsupervised learning for data clustering</p>
            <p style='color: #4ECDC4; font-weight: bold;'>Best for: Customer segmentation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style='background-color: #F8F9FA; padding: 20px; border-radius: 10px; text-align: center; border-left: 4px solid #45B7D1;'>
            <h4>📈 Multiple Regression</h4>
            <p style='color: #666; font-size: 0.9em;'>Predictive modeling with multiple features</p>
            <p style='color: #4ECDC4; font-weight: bold;'>Best for: Numerical predictions</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div style='background-color: #F8F9FA; padding: 20px; border-radius: 10px; text-align: center; border-left: 4px solid #96CEB4;'>
            <h4>🎯 Naive Bayes</h4>
            <p style='color: #666; font-size: 0.9em;'>Probabilistic classification based on Bayes theorem</p>
            <p style='color: #4ECDC4; font-weight: bold;'>Best for: Text classification</p>
        </div>
        """, unsafe_allow_html=True)

def knn_implementation():
    st.markdown('<div class="algorithm-card">', unsafe_allow_html=True)
    st.header("🧠 K-Nearest Neighbors Classification")
    
    # Generate sample data
    X, y = make_classification(
        n_samples=300, 
        n_features=2, 
        n_redundant=0,
        n_informative=2,
        n_clusters_per_class=1,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Parameters
    st.sidebar.header("KNN Parameters")
    n_neighbors = st.sidebar.slider("Number of Neighbors (K)", 1, 15, 5)
    
    # Train model
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot training data
    scatter1 = ax1.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='coolwarm', alpha=0.7)
    ax1.set_title(f'Training Data (K={n_neighbors})')
    ax1.set_xlabel('Feature 1')
    ax1.set_ylabel('Feature 2')
    plt.colorbar(scatter1, ax=ax1)
    
    # Plot test predictions
    scatter2 = ax2.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap='coolwarm', alpha=0.7)
    ax2.set_title(f'Test Predictions (Accuracy: {accuracy:.2f})')
    ax2.set_xlabel('Feature 1')
    ax2.set_ylabel('Feature 2')
    plt.colorbar(scatter2, ax=ax2)
    
    st.pyplot(fig)
    
    # Display metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><h3>Accuracy</h3><h2>{accuracy:.2%}</h2></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h3>Neighbors</h3><h2>{n_neighbors}</h2></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h3>Training Samples</h3><h2>{len(X_train)}</h2></div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def kmeans_implementation():
    st.markdown('<div class="algorithm-card">', unsafe_allow_html=True)
    st.header("🔍 K-Means Clustering")
    
    # Generate sample data
    X, _ = make_blobs(n_samples=300, centers=4, n_features=2, random_state=42, cluster_std=1.5)
    
    # Parameters
    st.sidebar.header("K-Means Parameters")
    n_clusters = st.sidebar.slider("Number of Clusters", 2, 8, 4)
    
    # Train model
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_
    
    # Calculate silhouette score
    silhouette_avg = silhouette_score(X, labels)
    
    # Visualization
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.7)
    plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', s=200, label='Centroids')
    plt.title(f'K-Means Clustering (K={n_clusters})')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    plt.colorbar(scatter)
    
    st.pyplot(plt)
    
    # Display metrics
    inertia = kmeans.inertia_
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><h3>Clusters</h3><h2>{n_clusters}</h2></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h3>Inertia</h3><h2>{inertia:.2f}</h2></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h3>Silhouette Score</h3><h2>{silhouette_avg:.3f}</h2></div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def regression_implementation():
    st.markdown('<div class="algorithm-card">', unsafe_allow_html=True)
    st.header("📈 Multiple Linear Regression")
    
    # Generate sample data
    X, y = make_regression(n_samples=300, n_features=2, noise=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = model.score(X_test, y_test)
    
    # Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Actual vs Predicted
    ax1.scatter(y_test, y_pred, alpha=0.7, color='blue')
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax1.set_xlabel('Actual')
    ax1.set_ylabel('Predicted')
    ax1.set_title(f'Actual vs Predicted (R² = {r2:.2f})')
    
    # Plot 2: Residuals
    residuals = y_test - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.7, color='green')
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('Residuals')
    ax2.set_title('Residual Plot')
    
    st.pyplot(fig)
    
    # Display metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><h3>R² Score</h3><h2>{r2:.3f}</h2></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h3>MSE</h3><h2>{mse:.2f}</h2></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h3>Features</h3><h2>{len(model.coef_)}</h2></div>', unsafe_allow_html=True)
    
    # Show coefficients
    st.subheader("Model Coefficients")
    coef_df = pd.DataFrame({
        'Feature': [f'Feature {i+1}' for i in range(len(model.coef_))],
        'Coefficient': model.coef_
    })
    st.dataframe(coef_df.style.format({'Coefficient': '{:.4f}'}))
    
    st.markdown('</div>', unsafe_allow_html=True)

def naive_bayes_implementation():
    st.markdown('<div class="algorithm-card">', unsafe_allow_html=True)
    st.header("🎯 Naive Bayes Classification")
    
    # Generate sample data
    X, y = make_classification(
        n_samples=300, 
        n_features=2, 
        n_redundant=0,
        n_informative=2,
        n_clusters_per_class=1,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Train model
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    y_pred = nb.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Create visualization with decision boundary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Training data with decision boundary
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = nb.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax1.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    scatter1 = ax1.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='coolwarm', alpha=0.7)
    ax1.set_title('Training Data with Decision Boundary')
    ax1.set_xlabel('Feature 1')
    ax1.set_ylabel('Feature 2')
    plt.colorbar(scatter1, ax=ax1)
    
    # Plot 2: Test predictions
    scatter2 = ax2.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap='coolwarm', alpha=0.7)
    ax2.set_title(f'Test Predictions (Accuracy: {accuracy:.2f})')
    ax2.set_xlabel('Feature 1')
    ax2.set_ylabel('Feature 2')
    plt.colorbar(scatter2, ax=ax2)
    
    st.pyplot(fig)
    
    # Display metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><h3>Accuracy</h3><h2>{accuracy:.2%}</h2></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h3>Classes</h3><h2>{len(np.unique(y))}</h2></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h3>Training Time</h3><h2>Fast</h2></div>', unsafe_allow_html=True)
    
    # Show classification report
    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.format({'precision': '{:.3f}', 'recall': '{:.3f}', 'f1-score': '{:.3f}'}))
    
    st.markdown('</div>', unsafe_allow_html=True)

def compare_algorithms():
    st.markdown('<div class="comparison-card">', unsafe_allow_html=True)
    st.header("🏆 Algorithm Comparison Dashboard")
    st.subheader("Find the Best Performing Algorithm for Classification Tasks")
    
    # Generate sample data for comparison
    X, y = make_classification(
        n_samples=500, 
        n_features=2, 
        n_redundant=0,
        n_informative=2,
        n_clusters_per_class=1,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Train all classification models
    models = {
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB()
    }
    
    results = {}
    
    # Train and evaluate each model
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            'accuracy': accuracy,
            'model': model,
            'predictions': y_pred
        }
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame({
        'Algorithm': list(results.keys()),
        'Accuracy': [results[alg]['accuracy'] for alg in results.keys()],
        'Training Speed': ['Medium', 'Fast'],
        'Best For': ['Simple patterns', 'Text/Probability']
    })
    
    # Find best algorithm
    best_algorithm = comparison_df.loc[comparison_df['Accuracy'].idxmax()]
    
    # Display results in columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Performance Comparison")
        
        # Create bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#FF6B6B' if alg != best_algorithm['Algorithm'] else '#4ECDC4' for alg in comparison_df['Algorithm']]
        bars = ax.bar(comparison_df['Algorithm'], comparison_df['Accuracy'], color=colors, alpha=0.7)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('Accuracy')
        ax.set_title('Algorithm Performance Comparison')
        ax.set_ylim(0, 1)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    with col2:
        st.subheader("🏆 Best Algorithm")
        st.markdown(f"""
        <div style='background: linear-gradient(135deg, #4ECDC4, #44A08D); color: white; padding: 30px; border-radius: 15px; text-align: center; border: 3px solid #FFD700;'>
            <h2>🥇 {best_algorithm['Algorithm']}</h2>
            <h1 style='font-size: 3em; margin: 20px 0;'>{best_algorithm['Accuracy']:.2%}</h1>
            <p style='font-size: 1.2em;'>Accuracy Score</p>
            <p style='font-size: 1.1em; margin-top: 20px;'>Training Speed: {best_algorithm['Training Speed']}</p>
            <p style='font-size: 1.1em;'>Best For: {best_algorithm['Best For']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Detailed comparison table
    st.subheader("📋 Detailed Comparison")
    
    # Style the comparison table
    styled_df = comparison_df.style.format({
        'Accuracy': '{:.2%}'
    }).background_gradient(subset=['Accuracy'], cmap='YlGnBu')
    
    st.dataframe(styled_df)
    
    # Algorithm recommendations
    st.subheader("💡 Algorithm Recommendations")
    
    rec_col1, rec_col2, rec_col3 = st.columns(3)
    
    with rec_col1:
        st.info("""
        **🧠 K-Nearest Neighbors**
        - Good for simple classification
        - Easy to understand and implement
        - Works well with small datasets
        """)
    
    with rec_col2:
        st.success("""
        **🎯 Naive Bayes**
        - Excellent for text classification
        - Very fast training
        - Works well with high dimensions
        """)
    
    with rec_col3:
        st.warning("""
        **📈 When to Use Regression**
        - For predicting continuous values
        - When relationships are linear
        - For forecasting numerical data
        """)
    
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666666;'>"
    "🤖 Machine Learning Dashboard • Built with Streamlit • "
    "Compare algorithms to find the best performer!"
    "</div>", 
    unsafe_allow_html=True
)