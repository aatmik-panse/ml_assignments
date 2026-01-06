"""
Data preprocessing and feature engineering for the loan default prediction model.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging
from model_config import FEATURE_CONFIG

class DataPreprocessor:
    """Class for handling data preprocessing and feature engineering."""
    
    def __init__(self, scaler_type: str = 'minmax'):
        """
        Initialize the preprocessor.
        
        Args:
            scaler_type: Type of scaler to use ('minmax' or 'standard')
        """
        self.scaler = MinMaxScaler() if scaler_type == 'minmax' else StandardScaler()
        self.feature_columns = None
        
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
            df_processed = self._handle_missing_values(df_processed)
            
            # Drop unnecessary columns
            df_processed = df_processed.drop(FEATURE_CONFIG['columns_to_drop'], axis=1)
            
            # Extract and transform features
            df_processed = self._extract_features(df_processed)
            
            # Create binary target variable
            target = df_processed['loan_status'].map({'Fully Paid': 1, 'Charged Off': 0})
            
            # Drop target and redundant columns
            features = df_processed.drop(['loan_status', 'address'], axis=1)
            
            # Encode categorical variables
            features = self._encode_categorical_features(features)
            
            self.feature_columns = features.columns
            logging.info("Data preprocessing completed successfully")
            
            return features, target
            
        except Exception as e:
            logging.error(f"Error in data preprocessing: {str(e)}")
            raise
            
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with handled missing values
        """
        # Employment length
        df['emp_length'] = df['emp_length'].fillna('Unknown')
        
        # Mortgage accounts
        df['mort_acc'] = df['mort_acc'].fillna(df['mort_acc'].median())
        
        # Public record bankruptcies
        df['pub_rec_bankruptcies'] = df['pub_rec_bankruptcies'].fillna(0)
        
        # Revolving utilization
        df['revol_util'] = df['revol_util'].fillna(df['revol_util'].median())
        
        return df
        
    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract and transform features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with extracted features
        """
        # Convert term to integer (remove 'months')
        df['term'] = df['term'].apply(lambda x: int(x.split()[0]))
        
        # Convert interest rate to numeric
        df['int_rate'] = df['int_rate'].astype(float)
        
        # Extract zip code from address
        df['zip_code'] = df['address'].apply(lambda x: x.split()[-1])
        
        # Create debt-to-income ratio categories
        df['dti_category'] = pd.cut(
            df['dti'],
            bins=[0, 10, 20, 30, 40, 100],
            labels=['Very Low', 'Low', 'Moderate', 'High', 'Very High']
        )
        
        # Create loan-to-income ratio
        df['loan_to_income'] = df['loan_amnt'] / df['annual_inc']
        
        # Create payment-to-income ratio
        df['payment_to_income'] = df['installment'] / (df['annual_inc'] / 12)
        
        # Create utilization features
        df['credit_utilization'] = df['revol_bal'] / df['annual_inc']
        df['avg_loan_per_acc'] = df['loan_amnt'] / df['total_acc']
        
        return df
        
    def _encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded categorical features
        """
        # Get categorical columns
        categorical_columns = df.select_dtypes(include=['object', 'category']).columns
        
        # One-hot encode categorical variables
        df_encoded = pd.get_dummies(
            df,
            columns=categorical_columns,
            drop_first=True  # Drop first category to avoid multicollinearity
        )
        
        return df_encoded
        
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Scale features using the initialized scaler.
        
        Args:
            X_train: Training features
            X_test: Testing features (optional)
            
        Returns:
            Tuple of scaled training and testing features
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled, None
        
    def get_feature_names(self) -> List[str]:
        """
        Get the list of feature names after preprocessing.
        
        Returns:
            List of feature names
        """
        if self.feature_columns is None:
            raise ValueError("No features available. Run preprocess_data first.")
        return list(self.feature_columns)
        
    def save_scaler(self, filepath: str) -> None:
        """
        Save the fitted scaler to a file.
        
        Args:
            filepath: Path to save the scaler
        """
        import joblib
        joblib.dump(self.scaler, filepath)
        
    def load_scaler(self, filepath: str) -> None:
        """
        Load a fitted scaler from a file.
        
        Args:
            filepath: Path to the saved scaler
        """
        import joblib
        self.scaler = joblib.load(filepath) 