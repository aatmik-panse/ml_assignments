"""
LendingClub Loan Default Prediction Model

This script implements a machine learning model to predict loan defaults
using LendingClub data. It includes data preprocessing, model training,
and evaluation functionality.

"""

import os
import sys
import logging
from datetime import datetime
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score
from tensorflow.keras.models import Sequential, save_model, load_model
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, Callback
from tensorflow.keras.optimizers import Adam

# Configure logging
logging.basicConfig(
    filename='logs/loan_prediction.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class LoanDefaultPredictor:
    """Main class for loan default prediction."""
    
    def __init__(self, random_state: int = 42):
        """Initialize the predictor with given random state."""
        self.random_state = random_state
        self.scaler = MinMaxScaler()
        self.model = None
        self.feature_columns = None
        
        # Set random seeds for reproducibility
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
        
        # Create necessary directories
        os.makedirs('artifacts', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        
    def load_and_validate_data(self, file_path: str) -> pd.DataFrame:
        """
        Load and validate the dataset.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Validated DataFrame
        """
        try:
            logging.info(f"Loading data from {file_path}")
            df = pd.read_csv(file_path)
            
            # Validate required columns
            required_columns = [
                'loan_amnt', 'term', 'int_rate', 'installment', 'grade',
                'sub_grade', 'home_ownership', 'annual_inc', 'loan_status'
            ]
            
            missing_cols = set(required_columns) - set(df.columns)
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Validate target variable
            valid_loan_status = ['Fully Paid', 'Charged Off']
            invalid_status = set(df['loan_status'].unique()) - set(valid_loan_status)
            if invalid_status:
                raise ValueError(f"Invalid loan status values found: {invalid_status}")
            
            logging.info(f"Data loaded successfully with shape {df.shape}")
            return df
            
        except Exception as e:
            logging.error(f"Error loading data: {str(e)}")
            raise
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Preprocess the data for modeling.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Tuple of features DataFrame and target Series
        """
        try:
            logging.info("Starting data preprocessing")
            
            # Create a copy to avoid modifying original data
            df_processed = df.copy()
            
            # Handle missing values
            df_processed['emp_length'] = df_processed['emp_length'].fillna('Unknown')
            df_processed['mort_acc'] = df_processed['mort_acc'].fillna(df_processed['mort_acc'].median())
            df_processed['pub_rec_bankruptcies'] = df_processed['pub_rec_bankruptcies'].fillna(0)
            df_processed['revol_util'] = df_processed['revol_util'].fillna(df_processed['revol_util'].median())
            
            # Drop less useful columns
            columns_to_drop = ['emp_title', 'title', 'issue_d', 'earliest_cr_line']
            df_processed = df_processed.drop(columns_to_drop, axis=1)
            
            # Convert term to integer
            df_processed['term'] = df_processed['term'].apply(lambda x: int(x.split()[0]))
            
            # Create binary target variable
            target = df_processed['loan_status'].map({'Fully Paid': 1, 'Charged Off': 0})
            
            # Drop target and redundant columns
            features = df_processed.drop(['loan_status', 'address'], axis=1)
            
            # One-hot encode categorical variables
            categorical_columns = features.select_dtypes(include=['object']).columns
            features = pd.get_dummies(features, columns=categorical_columns, drop_first=True)
            
            self.feature_columns = features.columns
            logging.info("Data preprocessing completed successfully")
            
            return features, target
            
        except Exception as e:
            logging.error(f"Error in data preprocessing: {str(e)}")
            raise
    
    def build_model(self, input_shape):
        """Build and compile the neural network model."""
        try:
            model = Sequential([
                Input(shape=(input_shape,)),
                Dense(128, activation='relu'), 
                Dropout(0.4), 
                Dense(64, activation='relu'),
                Dropout(0.3),
                Dense(32, activation='relu'),
                Dropout(0.2),
                Dense(16, activation='relu'),
                Dense(1, activation='sigmoid')
            ])

            # Custom F1 metric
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
                optimizer=Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy', f1_metric]
            )
            return model
        except Exception as e:
            logging.error(f"Error in build_model: {str(e)}")
            raise

    def train_model(self, X_train, y_train, X_val, y_val):
        """Train the neural network model."""
        try:
            # F1 monitoring callback
            class F1Callback(Callback):
                def __init__(self, validation_data):
                    super(F1Callback, self).__init__()
                    self.validation_data = validation_data
                    self.best_f1 = 0
                    
                def on_epoch_end(self, epoch, logs=None):
                    val_pred = (self.model.predict(self.validation_data[0], verbose=0) > 0.5).astype(int)
                    f1 = f1_score(self.validation_data[1], val_pred)
                    logs = logs or {}
                    logs['val_f1_metric'] = f1
                    if f1 > self.best_f1:
                        self.best_f1 = f1
                        logging.info(f"Epoch {epoch+1}: New best F1 score: {f1:.4f}")

            # Custom ModelCheckpoint callback that includes F1 score in filename
            class F1ModelCheckpoint(ModelCheckpoint):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                
                def on_epoch_end(self, epoch, logs=None):
                    f1_score = logs.get('val_f1_metric', 0)
                    self.filepath = f'artifacts/loan_default_model_F1_{f1_score:.4f}_epoch_{epoch+1}.keras'
                    super().on_epoch_end(epoch, logs)

            callbacks_list = [
                F1ModelCheckpoint(
                    'artifacts/loan_default_model.keras',  # This will be overwritten with F1 score
                    monitor='val_f1_metric',
                    mode='max',
                    save_best_only=True,
                    verbose=1
                ),
                EarlyStopping(
                    monitor='val_f1_metric',
                    mode='max',
                    patience=7,  # Increased patience
                    restore_best_weights=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_f1_metric',
                    mode='max',
                    factor=0.2,  # More aggressive LR reduction
                    patience=5,  # Increased patience
                    min_lr=0.00001,
                    verbose=1
                ),
                F1Callback(validation_data=(X_val, y_val))
            ]

            # Calculate class weights with stronger penalty for minority class
            n_samples = len(y_train)
            n_classes = len(np.unique(y_train))
            class_weights = {
                0: 1.0,  # Majority class
                1: (n_samples / (n_classes * np.sum(y_train == 1))) * 1.2  # Increased weight for minority class
            }

            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=50,  # Increased max epochs
                batch_size=128,  # Reduced batch size
                class_weight=class_weights,
                callbacks=callbacks_list,
                verbose=1
            )

            # Print final F1 score
            val_pred = (self.model.predict(X_val, verbose=0) > 0.5).astype(int)
            final_f1 = f1_score(y_val, val_pred)
            logging.info(f"Training completed. Final F1 score: {final_f1:.4f}")

            return history

        except Exception as e:
            logging.error(f"Error in train_model: {str(e)}")
            raise

    def evaluate_model(self, X_test, y_test):
        """Evaluate the model's performance."""
        try:
            # Get predictions
            y_pred = (self.model.predict(X_test, verbose=0) > 0.5).astype(int)
            
            # Calculate metrics
            f1 = f1_score(y_test, y_pred)
            class_report = classification_report(y_test, y_pred)
            
            logging.info(f"\nModel Evaluation Results:")
            logging.info(f"F1 Score: {f1:.4f}")
            logging.info(f"\nClassification Report:\n{class_report}")
            
            return {
                'f1_score': f1,
                'classification_report': class_report
            }
            
        except Exception as e:
            logging.error(f"Error in evaluate_model: {str(e)}")
            raise
    
    def save_model(self, path: str = 'artifacts/loan_default_model.keras'):
        """Save the trained model."""
        try:
            if self.model is None:
                raise ValueError("No trained model to save")
            
            save_model(self.model, path)
            np.save('artifacts/feature_columns.npy', self.feature_columns)
            logging.info(f"Model saved successfully to {path}")
            
        except Exception as e:
            logging.error(f"Error saving model: {str(e)}")
            raise
    
    def load_model(self, path: str = 'artifacts/loan_default_model.keras'):
        """Load a trained model."""
        try:
            self.model = load_model(path)
            self.feature_columns = np.load('artifacts/feature_columns.npy')
            logging.info(f"Model loaded successfully from {path}")
            
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            raise

def main():
    """Main execution function."""
    try:
        # Initialize model
        loan_model = LoanDefaultPredictor()
        
        # Load and preprocess data
        df = loan_model.load_and_validate_data('lending_club_loan_two.csv')
        X, y = loan_model.preprocess_data(df)
        
        # First split: separate test set (20% of data)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Second split: split remaining data into train and validation (80/20 split of remaining data)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
        )
        
        # Scale features
        X_train_scaled = loan_model.scaler.fit_transform(X_train)
        X_val_scaled = loan_model.scaler.transform(X_val)
        X_test_scaled = loan_model.scaler.transform(X_test)
        
        # Build and train model
        loan_model.model = loan_model.build_model(X_train_scaled.shape[1])
        history = loan_model.train_model(X_train_scaled, y_train, X_val_scaled, y_val)
        
        # Evaluate model
        metrics = loan_model.evaluate_model(X_test_scaled, y_test)
        
        # Save model
        loan_model.save_model()
        
        # Print summary
        print("\n" + "=" * 50)
        print("TRAINING SUMMARY")
        print("=" * 50)
        print(f"Best Validation F1: {max(history.history.get('val_f1_metric', [0])):.4f}")
        print(f"Final Test F1: {metrics['f1_score']:.4f}")
        print("\nDetailed Classification Report:")
        print(metrics['classification_report'])
        
        logging.info("Pipeline completed successfully")
        return loan_model, history, metrics
        
    except Exception as e:
        logging.error(f"Pipeline failed: {str(e)}")
        raise

if __name__ == '__main__':
    model, history, metrics = main()
