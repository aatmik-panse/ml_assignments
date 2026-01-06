import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import pickle
import logging
import os

# --- 1. SETUP LOGGING ---
def setup_logging():
    """Configures the logging for the script."""
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # Create handlers
    c_handler = logging.StreamHandler()
    f_handler = logging.FileHandler('logs/loan_prediction.log', mode='w')
    c_handler.setLevel(logging.INFO)
    f_handler.setLevel(logging.INFO)

    # Create formatters and add it to handlers
    log_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    c_handler.setFormatter(log_format)
    f_handler.setFormatter(log_format)

    # Add handlers to the logger
    logger.addHandler(c_handler)
    logger.addHandler(f_handler)
    
    return logger

# --- CUSTOM CALLBACK FOR F1 SCORE ---
class F1ScoreCallback(tf.keras.callbacks.Callback):
    def __init__(self, validation_data):
        super().__init__()
        self.validation_data = validation_data
        self.f1_history = []
        self.logger = logging.getLogger(__name__)

    def on_epoch_end(self, epoch, logs=None):
        val_predict = (self.model.predict(self.validation_data[0], verbose=0) > 0.5).astype(int)
        _val_f1 = f1_score(self.validation_data[1], val_predict, average='binary')
        self.f1_history.append(_val_f1)
        self.logger.info(f" — val_f1: {_val_f1:.4f}")


# --- 2. DATA PREPROCESSING FUNCTION ---
def preprocess_data(df, logger):
    """Cleans, feature engineers, and preprocesses the raw dataframe."""
    logger.info("Starting data preprocessing and feature engineering...")

    # Handle missing values
    logger.info("Handling missing values...")
    df.dropna(subset=['revol_util', 'pub_rec_bankruptcies', 'title', 'emp_title', 'emp_length'], inplace=True)
    total_acc_avg = df.groupby('total_acc')['mort_acc'].mean()
    def fill_mort_acc(total_acc, mort_acc):
        if np.isnan(mort_acc):
            return total_acc_avg.get(total_acc, df['mort_acc'].mean())
        else:
            return mort_acc
    df['mort_acc'] = df.apply(lambda x: fill_mort_acc(x['total_acc'], x['mort_acc']), axis=1)

    # Feature Engineering & Encoding
    logger.info("Performing feature engineering and encoding...")
    df['loan_repaid'] = df['loan_status'].map({'Fully Paid':1, 'Charged Off':0})
    df['term'] = df['term'].apply(lambda term: int(term.split()[0]))
    df['earliest_cr_year'] = df['earliest_cr_line'].apply(lambda date: int(date.split('-')[1]))
    df['zip_code'] = df['address'].apply(lambda address:address.split()[-1])

    # One-Hot Encoding
    categorical_cols = ['sub_grade', 'verification_status', 'application_type', 'initial_list_status', 'purpose', 'home_ownership', 'zip_code']
    dummies = pd.get_dummies(df[categorical_cols], drop_first=True, dtype=int)
    df = df.drop(categorical_cols, axis=1)
    df = pd.concat([df, dummies], axis=1)

    # Final Cleanup
    df = df.drop([
        'loan_status', 'grade', 'earliest_cr_line', 'issue_d', 'address',
        'emp_title', 'emp_length', 'title'
    ], axis=1)
    
    logger.info(f"Data preprocessing complete. Final feature count: {len(df.columns) - 1}")
    return df

# --- 3. MODEL TRAINING FUNCTION ---
def train_model(df, logger):
    """Splits data, scales features, and trains the neural network."""
    logger.info("Preparing data for model training...")
    X = df.drop('loan_repaid', axis=1).values
    y = df['loan_repaid'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=101)

    # Scale features
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Handle class imbalance
    logger.info("Calculating class weights for imbalance...")
    class_weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights_dict = dict(enumerate(class_weights))

    # Build the Keras model
    logger.info("Building the Keras model architecture...")
    model = Sequential()
    model.add(Dense(X_train.shape[1], activation='relu', input_shape=(X_train.shape[1],)))
    model.add(Dropout(0.4))
    model.add(Dense(40, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(20, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Instantiate the F1 callback
    f1_callback = F1ScoreCallback(validation_data=(X_test, y_test))

    # Train the model
    logger.info("Starting model training...")
    history = model.fit(x=X_train, y=y_train, epochs=30, batch_size=256,
                        validation_data=(X_test, y_test),
                        class_weight=class_weights_dict,
                        callbacks=[f1_callback],
                        verbose=1)
    logger.info("Model training complete.")

    # Save model and scaler
    os.makedirs('artifacts', exist_ok=True)
    model.save('artifacts/loan_default_model.keras')
    with open('artifacts/loan_data_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    logger.info("Model and scaler saved to 'artifacts/' directory.")
    
    return model, X_test, y_test, history, f1_callback

# --- 4. MODEL EVALUATION FUNCTION ---
def evaluate_model(model, X_test, y_test, history, f1_callback, logger):
    """Evaluates the model and saves reports and plots."""
    logger.info("Evaluating model performance...")
    predictions = (model.predict(X_test) > 0.5).astype(int)

    # Generate and save classification report
    report = classification_report(y_test, predictions, target_names=['Charged Off', 'Fully Paid'])
    os.makedirs('reports', exist_ok=True)
    with open('reports/classification_report.txt', 'w') as f:
        f.write(report)
    logger.info("Classification report saved to 'reports/'.")
    print("\n--- Classification Report ---")
    print(report)

    # Generate and log confusion matrix
    cm = confusion_matrix(y_test, predictions)
    logger.info(f"Confusion Matrix:\n{cm}")
    print("\n--- Confusion Matrix ---")
    print(cm)

    # Save performance plots
    logger.info("Saving performance plots to 'reports/'...")
    losses = pd.DataFrame(history.history)
    plt.figure(figsize=(10, 5))
    plt.plot(losses['loss'], label='Training Loss')
    plt.plot(losses['val_loss'], label='Validation Loss')
    plt.title('Model Loss Over Epochs')
    plt.legend()
    plt.savefig('reports/model_loss.png')
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(losses['accuracy'], label='Training Accuracy')
    plt.plot(losses['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy Over Epochs')
    plt.legend()
    plt.savefig('reports/model_accuracy.png')
    plt.close()

    # Save F1 score plot
    plt.figure(figsize=(10, 5))
    plt.plot(f1_callback.f1_history, marker='o', linestyle='--')
    plt.title('Validation F1 Score Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.grid(True)
    plt.savefig('reports/model_f1_score.png')
    plt.close()
    
    logger.info("Plots saved successfully.")

# --- 5. MAIN EXECUTION ---
def main():
    """Main function to run the entire ML pipeline."""
    logger = setup_logging()
    logger.info("--- Loan Default Prediction Script Started ---")

    # Load data
    try:
        logger.info("Loading dataset: lending_club_loan_two.csv")
        raw_df = pd.read_csv('lending_club_loan_two.csv')
    except FileNotFoundError:
        logger.error("Dataset not found. Please ensure 'lending_club_loan_two.csv' is in the correct directory.")
        return

    # Preprocess data
    processed_df = preprocess_data(raw_df, logger)

    # Train model
    model, X_test, y_test, history, f1_callback = train_model(processed_df, logger)

    # Evaluate model
    evaluate_model(model, X_test, y_test, history, f1_callback, logger)

    logger.info("--- Loan Default Prediction Script Finished ---")

if __name__ == '__main__':
    main()
