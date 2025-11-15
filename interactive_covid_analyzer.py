import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, classification_report, 
                           confusion_matrix, mean_squared_error, r2_score,
                           silhouette_score, roc_curve, auc, precision_recall_curve)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

class InteractiveCOVIDAnalyzer:
    def __init__(self):
        self.dataset = None
        self.current_dataset = None
        self.datasets = {}
        self.models = {}
        self.results = {}
        
    def display_menu(self):
        """Display the main menu"""
        print("\n" + "="*60)
        print("🎛️  INTERACTIVE COVID-19 AI ANALYZER")
        print("="*60)
        print("\n📊 AVAILABLE DATASETS:")
        print("1. COVID-19 Synthetic Data")
        print("2. COVID-19 Symptoms Data") 
        print("3. Patient Demographics Data")
        print("4. Vaccination Impact Data")
        
        print("\n🤖 MACHINE LEARNING ALGORITHMS:")
        print("5. 🧠 K-Nearest Neighbors (KNN)")
        print("6. 🔮 K-Means Clustering")
        print("7. 📈 Multiple Linear Regression")
        print("8. 🎯 Naive Bayes Classifier")
        
        print("\n⚡ ACTIONS:")
        print("9. 🏆 Compare All Algorithms")
        print("10. 🩺 Predict New Patient")
        print("11. 📈 Show Dataset Info")
        print("0. 🚪 Exit")
        
    def run(self):
        """Main execution loop"""
        print("🚀 INITIALIZING INTERACTIVE COVID-19 AI ANALYZER...")
        
        # Generate all datasets
        self.generate_all_datasets()
        
        while True:
            self.display_menu()
            try:
                choice = int(input("\n🎯 Enter your choice (0-11): "))
                
                if choice == 0:
                    print("👋 Thank you for using COVID-19 AI Analyzer!")
                    break
                elif choice == 1:
                    self.load_dataset('COVID-19 Synthetic')
                elif choice == 2:
                    self.load_dataset('COVID-19 Symptoms')
                elif choice == 3:
                    self.load_dataset('Patient Demographics')
                elif choice == 4:
                    self.load_dataset('Vaccination Impact')
                elif choice == 5:
                    self.implement_knn()
                elif choice == 6:
                    self.implement_kmeans()
                elif choice == 7:
                    self.implement_multiple_regression()
                elif choice == 8:
                    self.implement_naive_bayes()
                elif choice == 9:
                    self.comparative_analysis()
                elif choice == 10:
                    self.predict_new_patient()
                elif choice == 11:
                    self.show_dataset_info()
                else:
                    print("❌ Invalid choice! Please try again.")
                    
            except ValueError:
                print("❌ Please enter a valid number!")
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def generate_all_datasets(self):
        """Generate all datasets"""
        print("📊 GENERATING DATASETS...")
        self.generate_covid_synthetic(1000)
        self.generate_symptoms_dataset(800)
        self.generate_demographics_dataset(600)
        self.generate_vaccination_dataset(500)
        
        # Set default dataset
        self.current_dataset = 'COVID-19 Synthetic'
        self.prepare_data()
        print("✅ All datasets generated successfully!")
    
    def generate_covid_synthetic(self, n_samples=1000):
        """Generate synthetic COVID-19 dataset - FIXED VERSION"""
        np.random.seed(42)
        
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
        
        # FIXED: Use simple loop to avoid NumPy DType issues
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
        print(f"✅ Generated COVID-19 Synthetic dataset: {df.shape}")
        return df
    
    def generate_symptoms_dataset(self, n_samples=800):
        """Generate detailed symptoms dataset"""
        np.random.seed(42)
        
        data = {
            'fever': np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
            'cough': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
            'fatigue': np.random.choice([0, 1], n_samples, p=[0.5, 0.5]),
            'breathing_difficulty': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'chest_pain': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'symptom_duration': np.random.randint(1, 21, n_samples),
            'symptom_severity': np.random.randint(1, 11, n_samples),
            'previous_conditions': np.random.randint(0, 4, n_samples),
            'age': np.random.randint(18, 80, n_samples),
            'blood_pressure_systolic': np.random.normal(120, 15, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Generate COVID probability based on symptoms
        symptom_score = (
            df['fever'] * 2 +
            df['cough'] * 1.5 +
            df['fatigue'] * 1 +
            df['breathing_difficulty'] * 2.5 +
            df['chest_pain'] * 2 +
            df['symptom_severity'] * 0.3 +
            (df['age'] / 20) * 0.8
        )
        
        covid_prob = 1 / (1 + np.exp(-(symptom_score - 5)))
        df['covid_positive'] = (covid_prob > 0.5).astype(int)
        df['recovery_time'] = np.maximum(7, symptom_score * 2 + np.random.normal(0, 3, n_samples))
        
        self.datasets['COVID-19 Symptoms'] = df
        print(f"✅ Generated COVID-19 Symptoms dataset: {df.shape}")
        return df
    
    def generate_demographics_dataset(self, n_samples=600):
        """Generate patient demographics dataset"""
        np.random.seed(42)
        
        data = {
            'age': np.random.randint(18, 85, n_samples),
            'gender': np.random.choice([0, 1], n_samples),  # 0: Male, 1: Female
            'bmi': np.random.normal(25, 5, n_samples),
            'smoking_status': np.random.choice([0, 1, 2], n_samples),  # 0: Never, 1: Former, 2: Current
            'diabetes': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'hypertension': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'income_level': np.random.choice([0, 1, 2], n_samples),  # 0: Low, 1: Middle, 2: High
            'healthcare_access': np.random.randint(1, 11, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Generate risk score
        risk_score = (
            df['age'] * 0.1 +
            df['bmi'] * 0.05 +
            df['smoking_status'] * 0.8 +
            df['diabetes'] * 1.2 +
            df['hypertension'] * 1.0 -
            df['healthcare_access'] * 0.3 +
            np.random.normal(0, 2, n_samples)
        )
        
        df['risk_score'] = risk_score
        df['high_risk'] = (risk_score > 15).astype(int)
        df['hospitalization_days'] = np.maximum(0, risk_score * 0.5 + np.random.normal(0, 2, n_samples))
        
        self.datasets['Patient Demographics'] = df
        print(f"✅ Generated Patient Demographics dataset: {df.shape}")
        return df
    
    def generate_vaccination_dataset(self, n_samples=500):
        """Generate vaccination impact dataset"""
        np.random.seed(42)
        
        data = {
            'age': np.random.randint(18, 80, n_samples),
            'vaccine_type': np.random.choice([0, 1, 2, 3], n_samples),  # 0: None, 1: Pfizer, 2: Moderna, 3: AstraZeneca
            'doses_received': np.random.choice([0, 1, 2, 3], n_samples, p=[0.2, 0.1, 0.6, 0.1]),
            'days_since_last_dose': np.random.randint(0, 365, n_samples),
            'previous_infection': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'antibody_level': np.random.exponential(100, n_samples),
            'exposure_frequency': np.random.randint(1, 11, n_samples),
            'mask_usage': np.random.randint(1, 11, n_samples),
            'comorbidity_count': np.random.randint(0, 4, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Calculate protection score
        vaccine_protection = {0: 0, 1: 0.8, 2: 0.85, 3: 0.7}
        
        df['base_protection'] = df['vaccine_type'].map(vaccine_protection)
        df['dose_multiplier'] = df['doses_received'] * 0.3
        df['time_decay'] = np.maximum(0, 1 - (df['days_since_last_dose'] / 365) * 0.5)
        
        protection_score = (
            df['base_protection'] * (1 + df['dose_multiplier']) * df['time_decay'] +
            df['previous_infection'] * 0.4 +
            df['antibody_level'] * 0.001 -
            df['comorbidity_count'] * 0.1 +
            df['mask_usage'] * 0.05
        )
        
        df['protection_score'] = np.clip(protection_score, 0, 1)
        df['infected'] = (np.random.random(n_samples) > df['protection_score']).astype(int)
        df['symptom_severity'] = (1 - df['protection_score']) * 8 + np.random.normal(0, 1, n_samples)
        
        self.datasets['Vaccination Impact'] = df
        print(f"✅ Generated Vaccination Impact dataset: {df.shape}")
        return df
    
    def load_dataset(self, dataset_name):
        """Load the selected dataset"""
        self.current_dataset = dataset_name
        self.prepare_data()
        print(f"✅ Loaded {dataset_name} dataset!")
        self.show_dataset_info()
    
    def show_dataset_info(self):
        """Display information about current dataset"""
        if self.current_dataset not in self.datasets:
            print("❌ No dataset loaded!")
            return
        
        df = self.datasets[self.current_dataset]
        print(f"\n📊 {self.current_dataset} Dataset Info:")
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        print(f"   Target variables available for analysis")
        print("\n   First 5 rows:")
        print(df.head())
    
    def prepare_data(self):
        """Prepare data for algorithms based on current dataset"""
        if self.current_dataset not in self.datasets:
            print("❌ No dataset loaded!")
            return
        
        df = self.datasets[self.current_dataset]
        
        if self.current_dataset == 'COVID-19 Synthetic':
            features_classification = ['age', 'body_temperature', 'cough_intensity', 
                                     'breathing_difficulty', 'oxygen_saturation', 
                                     'vaccination_status', 'white_blood_cells']
            features_regression = ['age', 'body_temperature', 'cough_intensity',
                                 'breathing_difficulty', 'oxygen_saturation',
                                 'comorbidities', 'vaccination_status']
            features_clustering = ['age', 'body_temperature', 'cough_intensity',
                                 'breathing_difficulty', 'oxygen_saturation']
            target_classification = 'covid_positive'
            target_regression = 'severity_score'
            
        elif self.current_dataset == 'COVID-19 Symptoms':
            features_classification = ['fever', 'cough', 'fatigue', 'breathing_difficulty',
                                     'chest_pain', 'symptom_duration', 'symptom_severity', 'age']
            features_regression = ['fever', 'cough', 'fatigue', 'breathing_difficulty',
                                 'chest_pain', 'symptom_severity', 'age']
            features_clustering = ['fever', 'cough', 'fatigue', 'breathing_difficulty',
                                 'symptom_severity', 'age']
            target_classification = 'covid_positive'
            target_regression = 'recovery_time'
            
        elif self.current_dataset == 'Patient Demographics':
            features_classification = ['age', 'gender', 'bmi', 'smoking_status',
                                     'diabetes', 'hypertension', 'income_level',
                                     'healthcare_access']
            features_regression = ['age', 'bmi', 'smoking_status', 'diabetes',
                                 'hypertension', 'income_level', 'healthcare_access']
            features_clustering = ['age', 'bmi', 'smoking_status', 'diabetes',
                                 'hypertension', 'healthcare_access']
            target_classification = 'high_risk'
            target_regression = 'hospitalization_days'
            
        elif self.current_dataset == 'Vaccination Impact':
            features_classification = ['age', 'doses_received', 'days_since_last_dose',
                                     'previous_infection', 'antibody_level',
                                     'exposure_frequency', 'mask_usage', 'comorbidity_count']
            features_regression = ['age', 'doses_received', 'days_since_last_dose',
                                 'previous_infection', 'antibody_level',
                                 'exposure_frequency', 'mask_usage', 'comorbidity_count']
            features_clustering = ['age', 'doses_received', 'days_since_last_dose',
                                 'antibody_level', 'exposure_frequency', 'mask_usage']
            target_classification = 'infected'
            target_regression = 'symptom_severity'
        
        # Prepare data
        X_class = df[features_classification]
        y_class = df[target_classification]
        
        X_reg = df[features_regression]
        y_reg = df[target_regression]
        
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
                'feature_names': features_classification,
                'target_name': target_classification
            },
            'regression': {
                'X_train': X_train_reg_scaled, 'X_test': X_test_reg_scaled,
                'y_train': y_train_reg, 'y_test': y_test_reg,
                'feature_names': features_regression,
                'target_name': target_regression
            },
            'clustering': {
                'X': X_cluster_scaled,
                'feature_names': features_clustering
            },
            'scaler': scaler
        }
        
        print(f"✅ {self.current_dataset} data prepared successfully!")
    
    def implement_knn(self):
        """Implement K-Nearest Neighbors"""
        if not hasattr(self, 'data_dict'):
            print("❌ Please load a dataset first!")
            return
        
        print("\n🧠 IMPLEMENTING K-NEAREST NEIGHBORS...")
        data = self.data_dict['classification']
        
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
        
        # Store results
        self.models['knn_classifier'] = knn_classifier
        self.results['knn'] = {
            'accuracy': accuracy_score(data['y_test'], y_pred),
            'classification_report': classification_report(data['y_test'], y_pred),
            'confusion_matrix': confusion_matrix(data['y_test'], y_pred),
            'optimal_k': optimal_k,
            'k_scores': k_scores
        }
        
        # Display results
        print(f"\n🎯 KNN Results for {self.current_dataset}:")
        print(f"   Optimal K: {optimal_k}")
        print(f"   Accuracy: {self.results['knn']['accuracy']:.4f}")
        print(f"   Best Cross-Validation Score: {max(k_scores):.4f}")
        
        print("\n📊 Classification Report:")
        print(self.results['knn']['classification_report'])
        
        # Create visualization
        self.plot_knn_results(k_range, k_scores)
    
    def plot_knn_results(self, k_range, k_scores):
        """Plot KNN results"""
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(k_range, k_scores, 'b-', marker='o', linewidth=2, markersize=8)
        plt.axvline(x=self.results['knn']['optimal_k'], color='r', linestyle='--', 
                   label=f'Optimal K = {self.results["knn"]["optimal_k"]}')
        plt.xlabel('Number of Neighbors (K)')
        plt.ylabel('Cross-Validation Accuracy')
        plt.title('KNN: Finding Optimal K')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        cm = self.results['knn']['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix\nAccuracy: {self.results["knn"]["accuracy"]:.4f}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        plt.tight_layout()
        plt.show()
    
    def implement_kmeans(self):
        """Implement K-Means Clustering"""
        if not hasattr(self, 'data_dict'):
            print("❌ Please load a dataset first!")
            return
        
        print("\n🔮 IMPLEMENTING K-MEANS CLUSTERING...")
        data = self.data_dict['clustering']
        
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
        
        # Display results
        print(f"\n🎯 K-Means Results for {self.current_dataset}:")
        print(f"   Optimal Clusters: {optimal_k}")
        print(f"   Silhouette Score: {self.results['kmeans']['silhouette_score']:.4f}")
        print(f"   WCSS: {wcss[optimal_k-2]:.2f}")
        
        # Create visualization
        self.plot_kmeans_results(k_range, wcss, silhouette_scores, data, cluster_labels)
    
    def plot_kmeans_results(self, k_range, wcss, silhouette_scores, data, cluster_labels):
        """Plot K-Means results"""
        # Dimensionality reduction for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(data['X'])
        
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.plot(k_range, wcss, 'ro-', linewidth=2, markersize=8)
        plt.xlabel('Number of Clusters')
        plt.ylabel('Within-Cluster Sum of Squares')
        plt.title('Elbow Method')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 2)
        plt.plot(k_range, silhouette_scores, 'bo-', linewidth=2, markersize=8)
        plt.axvline(x=self.results['kmeans']['optimal_k'], color='r', linestyle='--',
                   label=f'Optimal K = {self.results["kmeans"]["optimal_k"]}')
        plt.xlabel('Number of Clusters')
        plt.ylabel('Silhouette Score')
        plt.title('Silhouette Analysis')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 3)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.7, s=50)
        plt.colorbar(scatter)
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.title(f'K-Means Clustering (K={self.results["kmeans"]["optimal_k"]})')
        
        plt.tight_layout()
        plt.show()
    
    def implement_multiple_regression(self):
        """Implement Multiple Linear Regression"""
        if not hasattr(self, 'data_dict'):
            print("❌ Please load a dataset first!")
            return
        
        print("\n📈 IMPLEMENTING MULTIPLE LINEAR REGRESSION...")
        data = self.data_dict['regression']
        
        # Train model
        regression_model = LinearRegression()
        regression_model.fit(data['X_train'], data['y_train'])
        
        # Predictions
        y_pred = regression_model.predict(data['X_test'])
        
        # Store results
        self.models['multiple_regression'] = regression_model
        self.results['multiple_regression'] = {
            'mse': mean_squared_error(data['y_test'], y_pred),
            'r2': r2_score(data['y_test'], y_pred),
            'coefficients': regression_model.coef_,
            'intercept': regression_model.intercept_,
            'predictions': y_pred
        }
        
        # Display results
        print(f"\n🎯 Multiple Regression Results for {self.current_dataset}:")
        print(f"   R² Score: {self.results['multiple_regression']['r2']:.4f}")
        print(f"   Mean Squared Error: {self.results['multiple_regression']['mse']:.4f}")
        print(f"   Intercept: {self.results['multiple_regression']['intercept']:.4f}")
        
        print("\n📋 Feature Coefficients:")
        for feature, coef in zip(data['feature_names'], self.results['multiple_regression']['coefficients']):
            print(f"   {feature}: {coef:.4f}")
        
        # Create visualization
        self.plot_regression_results(data, y_pred)
    
    def plot_regression_results(self, data, y_pred):
        """Plot regression results"""
        y_test = data['y_test']
        residuals = y_test - y_pred
        
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.scatter(y_test, y_pred, alpha=0.7)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Actual vs Predicted')
        
        plt.subplot(1, 3, 2)
        plt.scatter(y_pred, residuals, alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        
        plt.subplot(1, 3, 3)
        feature_importance = pd.DataFrame({
            'feature': data['feature_names'],
            'coefficient': self.results['multiple_regression']['coefficients']
        }).sort_values('coefficient', key=abs, ascending=False)
        
        plt.barh(feature_importance['feature'], feature_importance['coefficient'])
        plt.xlabel('Coefficient Value')
        plt.title('Feature Importance')
        
        plt.tight_layout()
        plt.show()
    
    def implement_naive_bayes(self):
        """Implement Naive Bayes Classifier"""
        if not hasattr(self, 'data_dict'):
            print("❌ Please load a dataset first!")
            return
        
        print("\n🎯 IMPLEMENTING NAIVE BAYES CLASSIFIER...")
        data = self.data_dict['classification']
        
        # Train model
        nb_classifier = GaussianNB()
        nb_classifier.fit(data['X_train'], data['y_train'])
        
        # Predictions
        y_pred = nb_classifier.predict(data['X_test'])
        y_pred_proba = nb_classifier.predict_proba(data['X_test'])
        
        # Store results
        self.models['naive_bayes'] = nb_classifier
        self.results['naive_bayes'] = {
            'accuracy': accuracy_score(data['y_test'], y_pred),
            'classification_report': classification_report(data['y_test'], y_pred),
            'confusion_matrix': confusion_matrix(data['y_test'], y_pred),
            'prediction_probabilities': y_pred_proba
        }
        
        # Display results
        print(f"\n🎯 Naive Bayes Results for {self.current_dataset}:")
        print(f"   Accuracy: {self.results['naive_bayes']['accuracy']:.4f}")
        
        print("\n📊 Classification Report:")
        print(self.results['naive_bayes']['classification_report'])
        
        # Create visualization
        self.plot_naive_bayes_results(data, y_pred, y_pred_proba, nb_classifier)
    
    def plot_naive_bayes_results(self, data, y_pred, y_pred_proba, model):
        """Plot Naive Bayes results"""
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        cm = self.results['naive_bayes']['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        plt.subplot(1, 3, 2)
        probabilities = y_pred_proba[:, 1]
        plt.hist(probabilities, bins=20, alpha=0.7, color='skyblue')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Probability Distribution')
        
        plt.subplot(1, 3, 3)
        # Feature variances
        feature_variances_class0 = model.sigma_[0]
        feature_variances_class1 = model.sigma_[1]
        
        x = np.arange(len(data['feature_names']))
        width = 0.35
        
        plt.bar(x - width/2, feature_variances_class0, width, label='Class 0', alpha=0.7)
        plt.bar(x + width/2, feature_variances_class1, width, label='Class 1', alpha=0.7)
        
        plt.xlabel('Features')
        plt.ylabel('Variance')
        plt.title('Feature Variances by Class')
        plt.xticks(x, data['feature_names'], rotation=45)
        plt.legend()
        
        plt.tight_layout()
        plt.show()
    
    def comparative_analysis(self):
        """Compare performance of all algorithms"""
        if not hasattr(self, 'results') or len(self.results) == 0:
            print("❌ Please run some algorithms first!")
            return
        
        print("\n🏆 COMPARATIVE ANALYSIS")
        print("="*50)
        
        # Create comparison dataframe
        comparison_data = []
        
        if 'knn' in self.results:
            comparison_data.append({
                'Algorithm': 'K-Nearest Neighbors',
                'Accuracy/R²': self.results['knn']['accuracy'],
                'Key Metric': 'Classification Accuracy'
            })
        
        if 'multiple_regression' in self.results:
            comparison_data.append({
                'Algorithm': 'Multiple Regression',
                'Accuracy/R²': self.results['multiple_regression']['r2'],
                'Key Metric': 'R² Score'
            })
        
        if 'naive_bayes' in self.results:
            comparison_data.append({
                'Algorithm': 'Naive Bayes',
                'Accuracy/R²': self.results['naive_bayes']['accuracy'],
                'Key Metric': 'Classification Accuracy'
            })
        
        if 'kmeans' in self.results:
            comparison_data.append({
                'Algorithm': 'K-Means Clustering',
                'Accuracy/R²': self.results['kmeans']['silhouette_score'],
                'Key Metric': 'Silhouette Score'
            })
        
        if not comparison_data:
            print("❌ No results available for comparison!")
            return
        
        df_comparison = pd.DataFrame(comparison_data)
        
        print("\n📊 Performance Summary:")
        print(df_comparison.round(4))
        
        # Find best performing algorithm
        best_algo = df_comparison.loc[df_comparison['Accuracy/R²'].idxmax()]
        print(f"\n🏅 Best Performing Algorithm: {best_algo['Algorithm']}")
        print(f"   {best_algo['Key Metric']}: {best_algo['Accuracy/R²']:.4f}")
        
        # Create comparison visualization
        plt.figure(figsize=(10, 6))
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold']
        bars = plt.bar(df_comparison['Algorithm'], df_comparison['Accuracy/R²'], 
                      color=colors[:len(df_comparison)], alpha=0.7)
        
        plt.ylabel('Performance Score')
        plt.title(f'Algorithm Comparison - {self.current_dataset}')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def predict_new_patient(self):
        """Make predictions for new patient data"""
        if not hasattr(self, 'data_dict'):
            print("❌ Please load a dataset first!")
            return
        
        print("\n🩺 NEW PATIENT PREDICTION")
        print("="*50)
        
        # Generate sample patient data based on current dataset
        if self.current_dataset == 'COVID-19 Synthetic':
            patient_data = [45, 99.5, 7, 6, 95, 1, 8500]  # age, temp, cough, breathing, oxygen, vax, wbc
            feature_names = self.data_dict['classification']['feature_names']
            
        elif self.current_dataset == 'COVID-19 Symptoms':
            patient_data = [1, 1, 1, 0, 0, 7, 8, 45]  # fever, cough, fatigue, breathing, chest_pain, duration, severity, age
            feature_names = self.data_dict['classification']['feature_names']
            
        elif self.current_dataset == 'Patient Demographics':
            patient_data = [65, 1, 28, 2, 1, 1, 0, 3]  # age, gender, bmi, smoking, diabetes, hypertension, income, healthcare
            feature_names = self.data_dict['classification']['feature_names']
            
        elif self.current_dataset == 'Vaccination Impact':
            patient_data = [45, 2, 120, 0, 85, 7, 3, 1]  # age, doses, days, prev_infection, antibody, exposure, mask, comorbidities
            feature_names = self.data_dict['classification']['feature_names']
        
        print("📋 Sample Patient Features:")
        for feature, value in zip(feature_names, patient_data):
            print(f"   {feature}: {value}")
        
        # Make predictions
        predictions = {}
        
        if 'knn_classifier' in self.models:
            patient_scaled = self.data_dict['scaler'].transform([patient_data])
            knn_pred = self.models['knn_classifier'].predict(patient_scaled)[0]
            predictions['KNN'] = 'Positive' if knn_pred == 1 else 'Negative'
            
        if 'naive_bayes' in self.models:
            patient_scaled = self.data_dict['scaler'].transform([patient_data])
            nb_pred = self.models['naive_bayes'].predict(patient_scaled)[0]
            predictions['Naive Bayes'] = 'Positive' if nb_pred == 1 else 'Negative'
            
        if 'multiple_regression' in self.models:
            # Use appropriate features for regression
            reg_features = patient_data[:len(self.data_dict['regression']['feature_names'])]
            patient_reg_scaled = self.data_dict['scaler'].transform([reg_features])
            severity_pred = self.models['multiple_regression'].predict(patient_reg_scaled)[0]
            predictions['Regression Severity'] = f"{severity_pred:.2f}"
            
        if 'kmeans' in self.models:
            # Use clustering features
            cluster_features = patient_data[:len(self.data_dict['clustering']['feature_names'])]
            patient_cluster_scaled = self.data_dict['scaler'].transform([cluster_features])
            cluster_pred = self.models['kmeans'].predict(patient_cluster_scaled)[0]
            predictions['Cluster Assignment'] = f"Cluster {cluster_pred}"
        
        print("\n🎯 Prediction Results:")
        for algo, pred in predictions.items():
            print(f"   {algo}: {pred}")
        
        # Risk assessment
        if 'Regression Severity' in predictions:
            severity = float(predictions['Regression Severity'])
            if severity > 20:
                risk_level = "🔴 HIGH RISK - Immediate medical attention recommended"
            elif severity > 10:
                risk_level = "🟡 MEDIUM RISK - Monitor closely"
            else:
                risk_level = "🟢 LOW RISK - Continue monitoring"
            
            print(f"\n⚠️  Risk Assessment: {risk_level}")

# 🚀 MAIN EXECUTION
if __name__ == "__main__":
    analyzer = InteractiveCOVIDAnalyzer()
    analyzer.run()