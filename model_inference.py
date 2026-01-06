"""
Model inference module for loan default prediction.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Union, List
from data_preprocessing import DataPreprocessor
from model_training import LoanDefaultModel
from model_config import FEATURE_CONFIG
from utils import validate_input_data

class LoanDefaultPredictor:
    """Class for making loan default predictions."""
    
    def __init__(self, model_path: str, scaler_path: str, feature_columns_path: str):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to the saved model
            scaler_path: Path to the saved scaler
            feature_columns_path: Path to the saved feature columns
        """
        self.model = None
        self.preprocessor = DataPreprocessor()
        self.feature_columns = None
        
        try:
            # Load model and preprocessing artifacts
            self.load_artifacts(model_path, scaler_path, feature_columns_path)
        except Exception as e:
            logging.error(f"Error initializing predictor: {str(e)}")
            raise
            
    def load_artifacts(self, model_path: str, scaler_path: str,
                      feature_columns_path: str) -> None:
        """
        Load model and preprocessing artifacts.
        
        Args:
            model_path: Path to the saved model
            scaler_path: Path to the saved scaler
            feature_columns_path: Path to the saved feature columns
        """
        try:
            # Load model
            self.model = LoanDefaultModel(input_dim=1)  # Temporary input_dim
            self.model.load_model(model_path)
            
            # Load scaler
            self.preprocessor.load_scaler(scaler_path)
            
            # Load feature columns
            self.feature_columns = np.load(feature_columns_path)
            
            logging.info("Model artifacts loaded successfully")
            
        except Exception as e:
            logging.error(f"Error loading artifacts: {str(e)}")
            raise
            
    def validate_loan_application(self, loan_data: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate loan application data.
        
        Args:
            loan_data: Dictionary containing loan application data
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        required_fields = [
            'loan_amnt', 'term', 'int_rate', 'installment', 'grade',
            'sub_grade', 'home_ownership', 'annual_inc'
        ]
        
        # Check for required fields
        missing_fields = set(required_fields) - set(loan_data.keys())
        if missing_fields:
            return False, f"Missing required fields: {missing_fields}"
            
        # Validate numeric fields
        numeric_fields = ['loan_amnt', 'int_rate', 'installment', 'annual_inc']
        for field in numeric_fields:
            if not isinstance(loan_data[field], (int, float)):
                return False, f"Field '{field}' must be numeric"
                
        # Validate ranges
        if loan_data['loan_amnt'] <= 0:
            return False, "Loan amount must be positive"
        if loan_data['int_rate'] < 0 or loan_data['int_rate'] > 100:
            return False, "Interest rate must be between 0 and 100"
        if loan_data['annual_inc'] <= 0:
            return False, "Annual income must be positive"
            
        return True, "Validation successful"
        
    def preprocess_loan_application(self, loan_data: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess a single loan application.
        
        Args:
            loan_data: Dictionary containing loan application data
            
        Returns:
            Preprocessed feature array
        """
        try:
            # Convert dictionary to DataFrame
            df = pd.DataFrame([loan_data])
            
            # Validate data
            is_valid, message = self.validate_loan_application(loan_data)
            if not is_valid:
                raise ValueError(message)
                
            # Apply preprocessing steps
            df_processed = self.preprocessor._handle_missing_values(df)
            df_processed = self.preprocessor._extract_features(df_processed)
            df_processed = self.preprocessor._encode_categorical_features(df_processed)
            
            # Ensure all expected features are present
            missing_features = set(self.feature_columns) - set(df_processed.columns)
            if missing_features:
                # Add missing columns with zeros
                for feature in missing_features:
                    df_processed[feature] = 0
                    
            # Reorder columns to match training data
            df_processed = df_processed[self.feature_columns]
            
            # Scale features
            X_scaled = self.preprocessor.scaler.transform(df_processed)
            
            return X_scaled
            
        except Exception as e:
            logging.error(f"Error preprocessing loan application: {str(e)}")
            raise
            
    def predict_default_probability(self, loan_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict the probability of loan default.
        
        Args:
            loan_data: Dictionary containing loan application data
            
        Returns:
            Dictionary containing prediction results
        """
        try:
            # Preprocess loan application
            X = self.preprocess_loan_application(loan_data)
            
            # Make prediction
            default_probability = self.model.predict(X)[0][0]
            
            # Prepare response
            response = {
                'default_probability': float(default_probability),
                'will_default': bool(default_probability > 0.5),
                'risk_level': self._get_risk_level(default_probability),
                'loan_amount': loan_data['loan_amnt'],
                'annual_income': loan_data['annual_inc'],
                'debt_to_income': loan_data.get('dti', None),
                'timestamp': pd.Timestamp.now().isoformat()
            }
            
            return response
            
        except Exception as e:
            logging.error(f"Error making prediction: {str(e)}")
            raise
            
    def _get_risk_level(self, probability: float) -> str:
        """
        Convert default probability to risk level.
        
        Args:
            probability: Default probability
            
        Returns:
            Risk level string
        """
        if probability < 0.2:
            return 'Very Low Risk'
        elif probability < 0.4:
            return 'Low Risk'
        elif probability < 0.6:
            return 'Moderate Risk'
        elif probability < 0.8:
            return 'High Risk'
        else:
            return 'Very High Risk'
            
    def batch_predict(self, loan_data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Make predictions for multiple loan applications.
        
        Args:
            loan_data_list: List of dictionaries containing loan application data
            
        Returns:
            List of prediction results
        """
        predictions = []
        for loan_data in loan_data_list:
            try:
                prediction = self.predict_default_probability(loan_data)
                predictions.append(prediction)
            except Exception as e:
                logging.error(f"Error processing loan application: {str(e)}")
                predictions.append({
                    'error': str(e),
                    'loan_amount': loan_data.get('loan_amnt', None),
                    'timestamp': pd.Timestamp.now().isoformat()
                })
        return predictions
        
    def save_prediction(self, prediction: Dict[str, Any], filepath: str) -> None:
        """
        Save prediction results to a file.
        
        Args:
            prediction: Dictionary containing prediction results
            filepath: Path to save the prediction
        """
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'w') as f:
                json.dump(prediction, f, indent=4)
            logging.info(f"Prediction saved to {filepath}")
        except Exception as e:
            logging.error(f"Error saving prediction: {str(e)}")
            raise 