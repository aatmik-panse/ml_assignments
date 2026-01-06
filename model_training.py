"""
Model training module for loan default prediction.
"""

import os
import logging
import numpy as np
from typing import Dict, Any, Tuple
import tensorflow as tf
from tensorflow.keras.models import Sequential, save_model, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from model_config import MODEL_CONFIG, TRAINING_CONFIG
from utils import plot_training_history, plot_roc_curve, plot_confusion_matrix

class LoanDefaultModel:
    """Class for building and training the loan default prediction model."""
    
    def __init__(self, input_dim: int, random_state: int = 42):
        """
        Initialize the model.
        
        Args:
            input_dim: Number of input features
            random_state: Random seed for reproducibility
        """
        self.input_dim = input_dim
        self.random_state = random_state
        self.model = None
        
        # Set random seeds
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
        
    def build_model(self) -> None:
        """Build the neural network model."""
        try:
            logging.info("Building neural network model")
            
            # Create model
            self.model = Sequential()
            
            # Add input layer
            self.model.add(Dense(
                MODEL_CONFIG['hidden_layers'][0],
                activation=MODEL_CONFIG['activation'],
                input_dim=self.input_dim
            ))
            self.model.add(Dropout(MODEL_CONFIG['dropout_rates'][0]))
            
            # Add hidden layers
            for units, dropout_rate in zip(
                MODEL_CONFIG['hidden_layers'][1:],
                MODEL_CONFIG['dropout_rates'][1:]
            ):
                self.model.add(Dense(units, activation=MODEL_CONFIG['activation']))
                self.model.add(Dropout(dropout_rate))
            
            # Add output layer
            self.model.add(Dense(1, activation=MODEL_CONFIG['output_activation']))
            
            # Compile model
            self.model.compile(
                optimizer=MODEL_CONFIG['optimizer'],
                loss=MODEL_CONFIG['loss'],
                metrics=MODEL_CONFIG['metrics']
            )
            
            logging.info("Model built successfully")
            self.model.summary()
            
        except Exception as e:
            logging.error(f"Error building model: {str(e)}")
            raise
            
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray = None, y_val: np.ndarray = None,
             class_weights: Dict[int, float] = None) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            class_weights: Optional class weights for imbalanced data
            
        Returns:
            Dictionary containing training history and metrics
        """
        try:
            logging.info("Starting model training")
            
            # Create model directory if it doesn't exist
            os.makedirs('artifacts', exist_ok=True)
            
            # Define callbacks
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=TRAINING_CONFIG['early_stopping_patience'],
                    restore_best_weights=True
                ),
                ModelCheckpoint(
                    'artifacts/best_model.keras',
                    monitor='val_loss',
                    save_best_only=True
                )
            ]
            
            # Prepare validation data
            validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
            
            # Train model
            history = self.model.fit(
                X_train, y_train,
                epochs=TRAINING_CONFIG['epochs'],
                batch_size=TRAINING_CONFIG['batch_size'],
                validation_data=validation_data,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=1
            )
            
            # Plot training history
            plot_training_history(history.history, 'reports/training_history.png')
            
            logging.info("Model training completed")
            return {"history": history.history}
            
        except Exception as e:
            logging.error(f"Error training model: {str(e)}")
            raise
            
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the model.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary containing evaluation metrics
        """
        try:
            logging.info("Evaluating model performance")
            
            # Get predictions
            y_pred_proba = self.model.predict(X_test)
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            # Calculate metrics
            metrics = {
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
            
            # Plot ROC curve
            plot_roc_curve(y_test, y_pred_proba, 'reports/roc_curve.png')
            
            # Plot confusion matrix
            plot_confusion_matrix(metrics['confusion_matrix'], 'reports/confusion_matrix.png')
            
            logging.info("Model evaluation completed")
            return metrics
            
        except Exception as e:
            logging.error(f"Error evaluating model: {str(e)}")
            raise
            
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Input features
            
        Returns:
            Array of predictions
        """
        try:
            return self.model.predict(X)
        except Exception as e:
            logging.error(f"Error making predictions: {str(e)}")
            raise
            
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model.
        
        Args:
            filepath: Path to save the model
        """
        try:
            if self.model is None:
                raise ValueError("No trained model to save")
            save_model(self.model, filepath)
            logging.info(f"Model saved to {filepath}")
        except Exception as e:
            logging.error(f"Error saving model: {str(e)}")
            raise
            
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model.
        
        Args:
            filepath: Path to the saved model
        """
        try:
            self.model = load_model(filepath)
            logging.info(f"Model loaded from {filepath}")
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            raise
            
    def get_model_summary(self) -> str:
        """
        Get a string representation of the model architecture.
        
        Returns:
            Model summary string
        """
        if self.model is None:
            raise ValueError("No model available")
            
        # Redirect model summary to string
        from io import StringIO
        import sys
        
        # Store the reference of the standard output
        old_stdout = sys.stdout
        sys.stdout = mystdout = StringIO()
        
        # Print model summary
        self.model.summary()
        
        # Restore the standard output
        sys.stdout = old_stdout
        
        return mystdout.getvalue() 