#!/usr/bin/env python3
"""
LendingClub Advanced Feature Engineering Model

This script implements an advanced machine learning model for loan default prediction
with sophisticated feature engineering. It focuses on creating complex financial indicators
and risk ratios to achieve high F1 scores without SMOTE.
"""

import os
import sys
import logging
from datetime import datetime
from typing import Tuple, Dict, Any, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import classification_report, f1_score, roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Sequential, layers, callbacks
from tensorflow.keras.optimizers import Adam
import warnings
import pickle
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    filename='logs/loan_prediction.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class FeatureEngineeredModel:
    """
    Advanced loan default prediction model with sophisticated feature engineering.
    Focuses on creating complex financial indicators and risk ratios.
    """
    
    def __init__(self, data_path: str = 'lending_club_loan_two.csv', random_state: int = 42):
        """
        Initialize the model with data path and random state.
        
        Args:
            data_path: Path to the CSV data file
            random_state: Random seed for reproducibility
        """
        self.data_path = data_path
        self.df: Optional[pd.DataFrame] = None
        self.model: Optional[Sequential] = None
        self.scaler = RobustScaler()
        self.optimal_threshold = 0.5
        self.class_weights: Optional[Dict[int, float]] = None
        
        # Set random seeds for reproducibility
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
        
        # Create necessary directories
        os.makedirs('artifacts', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        
    def load_and_analyze_data(self) -> pd.DataFrame:
        """
        Load data and perform initial analysis.
        
        Returns:
            DataFrame with loaded data
        
        Raises:
            FileNotFoundError: If data file doesn't exist
            ValueError: If data format is invalid
        """
        try:
            logging.info(f"Loading data from {self.data_path}")
            self.df = pd.read_csv(self.data_path)
            
            # Validate data shape
            if self.df.shape[0] == 0:
                raise ValueError("Empty dataset")
                
            logging.info(f"Dataset shape: {self.df.shape}")
            
            # Analyze target distribution
            target_counts = self.df['loan_status'].value_counts()
            for status, count in target_counts.items():
                pct = count / len(self.df) * 100
                logging.info(f"Target {status}: {count:,} ({pct:.1f}%)")
            
            # Calculate class weights
            y_temp = (self.df['loan_status'] == 'Charged Off').astype(int)
            self.class_weights = compute_class_weight('balanced', 
                                                    classes=np.unique(y_temp), 
                                                    y=y_temp)
            self.class_weights = dict(enumerate(self.class_weights))
            logging.info(f"Calculated class weights: {self.class_weights}")
            
            return self.df
            
        except FileNotFoundError:
            logging.error(f"Data file not found: {self.data_path}")
            raise
        except Exception as e:
            logging.error(f"Error in data loading: {str(e)}")
            raise
    
    def advanced_feature_engineering(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Simple but effective feature engineering, focusing on essential transformations.
        
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        try:
            logging.info("Starting feature engineering")
            
            if self.df is None:
                raise ValueError("No data loaded. Call load_and_analyze_data first.")
            
            # Create a copy to avoid modifying original data
            df = self.df.copy()
            
            # Handle missing values simply
            df['emp_length'] = df['emp_length'].fillna('Unknown')
            df['mort_acc'] = df['mort_acc'].fillna(df['mort_acc'].median())
            df['pub_rec_bankruptcies'] = df['pub_rec_bankruptcies'].fillna(0)
            df['revol_util'] = df['revol_util'].fillna(df['revol_util'].median())
            
            # Drop less useful columns
            columns_to_drop = [
                'emp_title', 'title', 'zip_code', 'addr_state', 'earliest_cr_line',
                'initial_list_status', 'last_pymnt_d', 'next_pymnt_d', 'last_credit_pull_d',
                'application_type', 'verification_status_joint', 'sec_app_earliest_cr_line',
                'hardship_flag', 'debt_settlement_flag'
            ]
            df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
            
            # Convert term to integer
            df['term'] = df['term'].apply(lambda x: int(x.split()[0]))
            
            # Create binary target variable (1 for 'Charged Off', 0 for 'Fully Paid')
            target = (df['loan_status'] == 'Charged Off').astype(int)
            
            # Drop target and unnecessary columns
            features = df.drop(['loan_status', 'issue_d'], axis=1)
            
            # Simple employment length conversion
            emp_length_map = {
                '< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3, '4 years': 4,
                '5 years': 5, '6 years': 6, '7 years': 7, '8 years': 8, '9 years': 9,
                '10+ years': 10, 'Unknown': 0
            }
            features['emp_length'] = features['emp_length'].map(emp_length_map)
            
            # One-hot encode categorical variables
            categorical_columns = [
                'home_ownership', 'verification_status', 'purpose', 'grade', 
                'sub_grade'
            ]
            features = pd.get_dummies(
                features, 
                columns=categorical_columns, 
                drop_first=True
            )
            
            # Handle any remaining non-numeric columns
            for col in features.columns:
                if features[col].dtype == 'object':
                    features = features.drop(columns=[col])
            
            logging.info(f"Feature engineering completed. Shape: {features.shape}")
            return features, target
            
        except Exception as e:
            logging.error(f"Error in feature engineering: {str(e)}")
            raise
    
    def prepare_data_without_smote(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        test_size: float = 0.2,
        validation_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for training without using SMOTE.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            test_size: Proportion of data to use for testing
            validation_size: Proportion of training data to use for validation
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
            
        Raises:
            ValueError: If input data is invalid
        """
        try:
            logging.info("Preparing data splits")
            
            # First split: training + validation vs test
            X_train_val, X_test, y_train_val, y_test = train_test_split(
                X, y, 
                test_size=test_size, 
                random_state=42, 
                stratify=y
            )
            
            # Second split: training vs validation
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_val, y_train_val,
                test_size=validation_size,
                random_state=42,
                stratify=y_train_val
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            X_test_scaled = self.scaler.transform(X_test)
            
            logging.info(f"Data split complete. Shapes: train={X_train_scaled.shape}, val={X_val_scaled.shape}, test={X_test_scaled.shape}")
            
            return (
                X_train_scaled, X_val_scaled, X_test_scaled,
                y_train.values, y_val.values, y_test.values
            )
            
        except Exception as e:
            logging.error(f"Error in data preparation: {str(e)}")
            raise
    
    def build_optimized_model(self, input_dim: int) -> Sequential:
        """Build a simple but effective model architecture."""
        try:
            model = Sequential([
                # Input layer
                layers.Dense(64, activation='relu', input_dim=input_dim),
                layers.Dropout(0.3),
                
                # Hidden layer
                layers.Dense(32, activation='relu'),
                layers.Dropout(0.2),
                
                # Output layer
                layers.Dense(1, activation='sigmoid')
            ])
            
            # Use standard Adam optimizer
            optimizer = Adam(learning_rate=0.001)
            
            # Custom F1 metric that handles the shape correctly
            def f1_metric(y_true, y_pred):
                y_pred = tf.cast(tf.greater(y_pred, 0.5), tf.float32)
                true_positives = tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(y_true, 1), tf.equal(y_pred, 1)), tf.float32))
                false_positives = tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(y_true, 0), tf.equal(y_pred, 1)), tf.float32))
                false_negatives = tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(y_true, 1), tf.equal(y_pred, 0)), tf.float32))
                
                precision = true_positives / (true_positives + false_positives + tf.keras.backend.epsilon())
                recall = true_positives / (true_positives + false_negatives + tf.keras.backend.epsilon())
                
                f1 = 2 * precision * recall / (precision + recall + tf.keras.backend.epsilon())
                return f1
            
            model.compile(
                optimizer=optimizer,
                loss='binary_crossentropy',
                metrics=['accuracy', f1_metric]
            )
            
            return model
            
        except Exception as e:
            logging.error(f"Error building model: {str(e)}")
            raise
    
    def train_with_monitoring(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 30,
        batch_size: int = 256
    ) -> Dict[str, Any]:
        """Train model with simple but effective monitoring."""
        try:
            logging.info("Starting model training")
            
            if self.model is None:
                raise ValueError("Model not built. Call build_optimized_model first.")
            
            # Simple F1 monitoring callback
            class F1Callback(callbacks.Callback):
                def __init__(self, validation_data):
                    super(F1Callback, self).__init__()
                    self.validation_data = validation_data
                    self.best_f1 = 0
                    
                def on_epoch_end(self, epoch, logs=None):
                    val_pred = (self.model.predict(self.validation_data[0], verbose=0) > 0.5).astype(int)
                    f1 = f1_score(self.validation_data[1], val_pred)
                    logs = logs or {}
                    logs['val_f1'] = f1
                    if f1 > self.best_f1:
                        self.best_f1 = f1
                        logging.info(f"Epoch {epoch+1}: New best F1 score: {f1:.4f}")
            
            # Define callbacks
            callback_list = [
                callbacks.ModelCheckpoint(
                    'artifacts/best_model.keras',
                    monitor='val_f1',
                    mode='max',
                    save_best_only=True,
                    verbose=1
                ),
                callbacks.EarlyStopping(
                    monitor='val_f1',
                    mode='max',
                    patience=5,
                    restore_best_weights=True,
                    verbose=1
                ),
                callbacks.ReduceLROnPlateau(
                    monitor='val_f1',
                    mode='max',
                    factor=0.5,
                    patience=3,
                    min_lr=0.00001,
                    verbose=1
                ),
                F1Callback(validation_data=(X_val, y_val))
            ]
            
            # Calculate simple class weights
            n_samples = len(y_train)
            n_classes = len(np.unique(y_train))
            class_weights = {
                0: n_samples / (n_classes * np.sum(y_train == 0)),
                1: n_samples / (n_classes * np.sum(y_train == 1))
            }
            
            # Train model
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                class_weight=class_weights,
                callbacks=callback_list,
                verbose=1
            )
            
            # Print final F1 score
            val_pred = (self.model.predict(X_val, verbose=0) > 0.5).astype(int)
            final_f1 = f1_score(y_val, val_pred)
            logging.info(f"Training completed. Final F1 score: {final_f1:.4f}")
            
            return history.history
            
        except Exception as e:
            logging.error(f"Error in model training: {str(e)}")
            raise
            
    def optimize_threshold_advanced(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> float:
        """
        Find optimal prediction threshold using ROC curve analysis.
        
        Args:
            X_val: Validation features
            y_val: Validation targets
            
        Returns:
            Optimal threshold value
            
        Raises:
            ValueError: If model is not trained
        """
        try:
            logging.info("Optimizing prediction threshold")
            
            if self.model is None:
                raise ValueError("Model not trained")
            
            # Get predictions
            y_pred_proba = self.model.predict(X_val)
            
            # Calculate ROC curve
            fpr, tpr, thresholds = roc_curve(y_val, y_pred_proba)
            
            # Find threshold that maximizes TPR - FPR
            optimal_idx = np.argmax(tpr - fpr)
            optimal_threshold = thresholds[optimal_idx]
            
            logging.info(f"Optimal threshold found: {optimal_threshold:.4f}")
            self.optimal_threshold = optimal_threshold
            
            return optimal_threshold
            
        except Exception as e:
            logging.error(f"Error in threshold optimization: {str(e)}")
            raise
            
    def comprehensive_evaluation(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, Any]:
        """
        Perform comprehensive model evaluation.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary containing evaluation metrics
            
        Raises:
            ValueError: If model is not trained
        """
        try:
            logging.info("Starting comprehensive evaluation")
            
            if self.model is None:
                raise ValueError("Model not trained")
            
            # Get predictions
            y_pred_proba = self.model.predict(X_test)
            y_pred = (y_pred_proba > self.optimal_threshold).astype(int)
            
            # Calculate metrics
            metrics = {
                'classification_report': classification_report(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_pred_proba)
            }
            
            # Log results
            logging.info("Evaluation Results:")
            logging.info(f"F1 Score: {metrics['f1']:.4f}")
            logging.info(f"ROC AUC: {metrics['roc_auc']:.4f}")
            logging.info("\nClassification Report:\n" + metrics['classification_report'])
            
            return metrics
            
        except Exception as e:
            logging.error(f"Error in model evaluation: {str(e)}")
            raise
            
    def save_model(self, path: str = 'artifacts/loan_default_model.keras'):
        """
        Save the trained model and scaler.
        
        Args:
            path: Path to save the model
            
        Raises:
            ValueError: If model is not trained
        """
        try:
            if self.model is None:
                raise ValueError("No model to save")
                
            # Save model
            self.model.save(path)
            logging.info(f"Model saved to {path}")
            
            # Save scaler
            scaler_path = path.replace('.keras', '_scaler.pkl')
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            logging.info(f"Scaler saved to {scaler_path}")
            
        except Exception as e:
            logging.error(f"Error saving model: {str(e)}")
            raise
    
    def run_feature_engineering_pipeline(self):
        """Run complete feature engineering pipeline"""
        print("🎯 FEATURE ENGINEERING POWERHOUSE MODEL")
        print("=" * 60)
        print("Goal: 80+ F1 Score with advanced feature engineering")
        print("=" * 60)
        
        # 1. Load and analyze data
        self.load_and_analyze_data()
        
        # 2. Advanced feature engineering
        X, y = self.advanced_feature_engineering()
        
        # 3. Prepare data without SMOTE
        self.prepare_data_without_smote(X, y)
        
        # 4. Build optimized model
        self.build_optimized_model(X.shape[1])
        
        # 5. Train with monitoring
        history = self.train_with_monitoring(self.X_train, self.y_train, self.X_val, self.y_val)
        
        # 6. Optimize threshold
        optimal_threshold = self.optimize_threshold_advanced(self.X_val, self.y_val)
        
        # 7. Final evaluation
        metrics = self.comprehensive_evaluation(self.X_test, self.y_test)
        
        # 8. Save model
        self.save_model()
        
        # 9. Summary
        print("\n" + "=" * 60)
        print("FINAL RESULTS")
        print("=" * 60)
        print(f"🎯 F1 Score: {metrics['f1']:.4f}")
        print(f"📊 AUC-ROC: {metrics['roc_auc']:.4f}")
        print(f"🔧 Optimal Threshold: {optimal_threshold:.4f}")
        print(f"🎯 Target: 0.80")
        
        if metrics['f1'] >= 0.80:
            print("🎉 TARGET ACHIEVED! Advanced feature engineering works!")
        else:
            print(f"📈 Progress: {metrics['f1']/0.80*100:.1f}% of target")
        
        return {
            'f1_score': metrics['f1'],
            'auc': metrics['roc_auc'],
            'threshold': optimal_threshold,
            'model': self.model,
            'f1_history': history['val_f1']
        }

def main():
    """Main execution function."""
    try:
        # Initialize model
        model = FeatureEngineeredModel()
        
        # Load and preprocess data
        df = model.load_and_analyze_data()
        X, y = model.advanced_feature_engineering()
        
        # Prepare data
        X_train, X_val, X_test, y_train, y_val, y_test = model.prepare_data_without_smote(X, y)
        
        # Build and train model
        model.model = model.build_optimized_model(X_train.shape[1])
        history = model.train_with_monitoring(X_train, y_train, X_val, y_val)
        
        # Evaluate model
        metrics = model.comprehensive_evaluation(X_test, y_test)
        
        # Save model
        model.save_model()
        
        # Print summary
        print("\n" + "=" * 50)
        print("TRAINING SUMMARY")
        print("=" * 50)
        print(f"Best Validation F1: {max(history.get('val_f1', [0])):.4f}")
        print(f"Final Test F1: {metrics['f1']:.4f}")
        print("\nDetailed Classification Report:")
        print(metrics['classification_report'])
        
        logging.info("Pipeline completed successfully")
        return model, history, metrics
        
    except Exception as e:
        logging.error(f"Pipeline failed: {str(e)}")
        raise

if __name__ == '__main__':
    model, history, metrics = main()