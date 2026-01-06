"""
Configuration parameters for the loan default prediction model.
"""

# Data preprocessing parameters
DATA_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'validation_split': 0.2
}

# Model architecture parameters
MODEL_CONFIG = {
    'hidden_layers': [64, 32, 16],
    'dropout_rates': [0.3, 0.2],
    'activation': 'relu',
    'output_activation': 'sigmoid',
    'optimizer': 'adam',
    'loss': 'binary_crossentropy',
    'metrics': ['accuracy']
}

# Training parameters
TRAINING_CONFIG = {
    'batch_size': 256,
    'epochs': 30,
    'early_stopping_patience': 5
}

# Feature engineering parameters
FEATURE_CONFIG = {
    'categorical_columns': [
        'grade',
        'sub_grade',
        'emp_length',
        'home_ownership',
        'verification_status',
        'purpose',
        'initial_list_status',
        'application_type'
    ],
    'numerical_columns': [
        'loan_amnt',
        'term',
        'int_rate',
        'installment',
        'annual_inc',
        'dti',
        'open_acc',
        'pub_rec',
        'revol_bal',
        'revol_util',
        'total_acc',
        'mort_acc',
        'pub_rec_bankruptcies'
    ],
    'columns_to_drop': [
        'emp_title',
        'title',
        'issue_d',
        'earliest_cr_line',
        'address'
    ]
}

# Model evaluation parameters
EVALUATION_CONFIG = {
    'metrics': [
        'accuracy',
        'precision',
        'recall',
        'f1',
        'roc_auc'
    ],
    'threshold': 0.5
}

# File paths
FILE_PATHS = {
    'data_file': 'lending_club_loan_two.csv',
    'model_file': 'artifacts/loan_default_model.keras',
    'scaler_file': 'artifacts/loan_data_scaler.pkl',
    'feature_columns_file': 'artifacts/feature_columns.npy'
}

# Logging configuration
LOGGING_CONFIG = {
    'log_dir': 'logs',
    'log_level': 'INFO',
    'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'date_format': '%Y-%m-%d %H:%M:%S'
} 