"""
Main script for running the loan default prediction pipeline.
"""

import os
import sys
import logging
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from data_preprocessing import DataPreprocessor
from model_training import LoanDefaultModel
from model_inference import LoanDefaultPredictor
from model_config import (
    DATA_CONFIG,
    MODEL_CONFIG,
    TRAINING_CONFIG,
    FILE_PATHS
)
from logging_config import setup_logging
from utils import create_prediction_report

def main():
    """Main function to run the loan default prediction pipeline."""
    try:
        # Set up logging
        setup_logging()
        logging.info("Starting loan default prediction pipeline")
        
        # Create necessary directories
        os.makedirs('artifacts', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        os.makedirs('reports', exist_ok=True)
        
        # Initialize preprocessor
        preprocessor = DataPreprocessor()
        
        # Load and preprocess data
        logging.info("Loading and preprocessing data")
        df = pd.read_csv(FILE_PATHS['data_file'])
        X, y = preprocessor.preprocess_data(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=DATA_CONFIG['test_size'],
            random_state=DATA_CONFIG['random_state'],
            stratify=y
        )
        
        # Scale features
        X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
        
        # Save preprocessor
        preprocessor.save_scaler(FILE_PATHS['scaler_file'])
        
        # Initialize and train model
        logging.info("Training model")
        model = LoanDefaultModel(
            input_dim=X_train_scaled.shape[1],
            random_state=DATA_CONFIG['random_state']
        )
        model.build_model()
        
        # Calculate class weights for imbalanced data
        class_weights = dict(zip(
            range(len(set(y_train))),
            len(y_train) / (len(set(y_train)) * pd.Series(y_train).value_counts())
        ))
        
        # Train model
        training_results = model.train(
            X_train_scaled, y_train,
            X_val=X_test_scaled, y_val=y_test,
            class_weights=class_weights
        )
        
        # Evaluate model
        logging.info("Evaluating model")
        evaluation_metrics = model.evaluate(X_test_scaled, y_test)
        
        # Save model
        model.save_model(FILE_PATHS['model_file'])
        
        # Save feature columns
        np.save(FILE_PATHS['feature_columns_file'], preprocessor.get_feature_names())
        
        # Generate prediction report
        logging.info("Generating prediction report")
        y_pred_proba = model.predict(X_test_scaled)
        
        # Calculate feature importance
        from sklearn.inspection import permutation_importance
        perm_importance = permutation_importance(
            model.model, X_test_scaled, y_test,
            n_repeats=10,
            random_state=DATA_CONFIG['random_state']
        )
        
        create_prediction_report(
            y_test,
            y_pred_proba,
            preprocessor.get_feature_names(),
            perm_importance.importances_mean,
            evaluation_metrics,
            'reports'
        )
        
        # Test prediction pipeline
        logging.info("Testing prediction pipeline")
        predictor = LoanDefaultPredictor(
            FILE_PATHS['model_file'],
            FILE_PATHS['scaler_file'],
            FILE_PATHS['feature_columns_file']
        )
        
        # Create a sample loan application
        sample_loan = {
            'loan_amnt': 10000,
            'term': 36,
            'int_rate': 10.0,
            'installment': 325.0,
            'grade': 'B',
            'sub_grade': 'B3',
            'home_ownership': 'RENT',
            'annual_inc': 60000,
            'verification_status': 'Verified',
            'purpose': 'debt_consolidation',
            'dti': 15.0,
            'open_acc': 3,
            'pub_rec': 0,
            'revol_bal': 15000,
            'revol_util': 50.0,
            'total_acc': 10,
            'initial_list_status': 'w',
            'application_type': 'Individual',
            'mort_acc': 0,
            'pub_rec_bankruptcies': 0
        }
        
        # Make prediction
        prediction = predictor.predict_default_probability(sample_loan)
        
        # Save prediction
        predictor.save_prediction(
            prediction,
            os.path.join('reports', 'sample_prediction.json')
        )
        
        logging.info("Pipeline completed successfully")
        
    except Exception as e:
        logging.error(f"Pipeline failed: {str(e)}")
        raise

if __name__ == "__main__":
    main() 