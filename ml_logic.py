import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

class StudentPerformanceML:
    def __init__(self, dataframe):
        self.df = dataframe.copy()
        self.processed_df = None
        self.linear_model = None
        self.logistic_model = None
        self.kmeans_model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def clean_data(self):
        # Drop ID column if exists
        cols_to_drop = ['StudentID', 'Unnamed: 0']
        self.df = self.df.drop(columns=[c for c in cols_to_drop if c in self.df.columns])
        
        # Handle numerical missing values
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        imputer_num = SimpleImputer(strategy='mean')
        self.df[num_cols] = imputer_num.fit_transform(self.df[num_cols])
        
        # Handle categorical missing values
        cat_cols = self.df.select_dtypes(include=['object']).columns
        imputer_cat = SimpleImputer(strategy='most_frequent')
        self.df[cat_cols] = imputer_cat.fit_transform(self.df[cat_cols])
        
        # Calculate StudentPerformanceScore if missing but basic scores are present
        if 'StudentPerformanceScore' not in self.df.columns:
            available_scores = [c for c in ['MathScore', 'ReadingScore', 'WritingScore'] if c in self.df.columns]
            if available_scores:
                # Simple average of available scores if the specific weights aren't known
                self.df['StudentPerformanceScore'] = self.df[available_scores].mean(axis=1).round(2)
        
        # Binary target for Logistic Regression (Pass/Fail)
        # Assuming StudentPerformanceScore is the target. Threshold = 60
        if 'StudentPerformanceScore' in self.df.columns:
            self.df['PassStatus'] = (self.df['StudentPerformanceScore'] >= 60).astype(int)
        
        self.processed_df = self.df.copy()
        return self.df

    def prepare_data_for_ml(self):
        df_ml = self.processed_df.copy()
        
        # Label Encoding for categorical columns
        cat_cols = df_ml.select_dtypes(include=['object']).columns
        for col in cat_cols:
            le = LabelEncoder()
            df_ml[col] = le.fit_transform(df_ml[col])
            self.label_encoders[col] = le
            
        return df_ml

    def run_linear_regression(self):
        df_ml = self.prepare_data_for_ml()
        # Features: Everything except scores and labels related to target
        target = 'StudentPerformanceScore'
        drop_cols = [target, 'PassStatus', 'MathScore', 'ReadingScore', 'WritingScore']
        X = df_ml.drop(columns=[c for c in drop_cols if c in df_ml.columns])
        y = df_ml[target]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.linear_model = LinearRegression()
        self.linear_model.fit(X_train, y_train)
        y_pred = self.linear_model.predict(X_test)
        
        metrics = {
            'MAE': mean_absolute_error(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'R2': r2_score(y_test, y_pred)
        }
        return metrics, y_test, y_pred

    def run_logistic_regression(self):
        df_ml = self.prepare_data_for_ml()
        target = 'PassStatus'
        drop_cols = [target, 'StudentPerformanceScore', 'MathScore', 'ReadingScore', 'WritingScore']
        X = df_ml.drop(columns=[c for c in drop_cols if c in df_ml.columns])
        y = df_ml[target]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.logistic_model = LogisticRegression(max_iter=1000)
        self.logistic_model.fit(X_train, y_train)
        y_pred = self.logistic_model.predict(X_test)
        
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1': f1_score(y_test, y_pred),
            'ConfusionMatrix': confusion_matrix(y_test, y_pred)
        }
        return metrics, y_test, y_pred

    def run_kmeans(self, n_clusters=3):
        df_ml = self.prepare_data_for_ml()
        # Use performance and study habits for clustering
        cols_for_clustering = ['WklyStudyHours', 'StudentPerformanceScore']
        X = df_ml[[c for c in cols_for_clustering if c in df_ml.columns]]
        X_scaled = self.scaler.fit_transform(X)
        
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = self.kmeans_model.fit_transform(X_scaled)
        self.processed_df['LearnerCategory'] = self.kmeans_model.labels_
        
        # Map clusters to names (simplified)
        # We can name clusters based on score averages later in the app
        return self.processed_df
