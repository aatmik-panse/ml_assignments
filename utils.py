"""
Utility functions for the loan default prediction project.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc

def save_dict_to_json(dictionary: Dict[str, Any], filepath: str) -> None:
    """
    Save a dictionary to a JSON file.
    
    Args:
        dictionary: Dictionary to save
        filepath: Path to save the JSON file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(dictionary, f, indent=4)

def load_dict_from_json(filepath: str) -> Dict[str, Any]:
    """
    Load a dictionary from a JSON file.
    
    Args:
        filepath: Path to the JSON file
        
    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)

def save_pickle(obj: Any, filepath: str) -> None:
    """
    Save an object to a pickle file.
    
    Args:
        obj: Object to save
        filepath: Path to save the pickle file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(filepath: str) -> Any:
    """
    Load an object from a pickle file.
    
    Args:
        filepath: Path to the pickle file
        
    Returns:
        Loaded object
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def plot_training_history(history: Dict[str, list], save_path: str = None) -> None:
    """
    Plot training history metrics.
    
    Args:
        history: Training history dictionary
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(12, 5))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], label='Training')
    plt.plot(history['val_accuracy'], label='Validation')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Training')
    plt.plot(history['val_loss'], label='Validation')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def plot_roc_curve(y_true: np.ndarray, y_pred: np.ndarray, save_path: str = None) -> float:
    """
    Plot ROC curve and return AUC score.
    
    Args:
        y_true: True labels
        y_pred: Predicted probabilities
        save_path: Optional path to save the plot
        
    Returns:
        AUC score
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    
    if save_path:
        plt.savefig(save_path)
    plt.close()
    
    return roc_auc

def plot_confusion_matrix(cm: np.ndarray, save_path: str = None) -> None:
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix array
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def calculate_model_size(model_path: str) -> str:
    """
    Calculate the size of a saved model file.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        String representation of file size
    """
    size_bytes = os.path.getsize(model_path)
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"

def validate_input_data(df: pd.DataFrame, required_columns: list) -> Tuple[bool, str]:
    """
    Validate input data for required columns and data types.
    
    Args:
        df: Input DataFrame
        required_columns: List of required column names
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check for required columns
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        return False, f"Missing required columns: {missing_cols}"
    
    # Check for null values in required columns
    null_cols = df[required_columns].columns[df[required_columns].isnull().any()].tolist()
    if null_cols:
        return False, f"Null values found in columns: {null_cols}"
    
    return True, "Data validation successful"

def generate_feature_importance_plot(feature_names: list, importance_scores: np.ndarray,
                                  save_path: str = None) -> None:
    """
    Generate feature importance plot.
    
    Args:
        feature_names: List of feature names
        importance_scores: Array of importance scores
        save_path: Optional path to save the plot
    """
    # Sort features by importance
    indices = np.argsort(importance_scores)[::-1]
    
    plt.figure(figsize=(12, 8))
    plt.title("Feature Importances")
    plt.bar(range(len(indices)), importance_scores[indices])
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def create_prediction_report(y_true: np.ndarray, y_pred: np.ndarray,
                           feature_names: list, importance_scores: np.ndarray,
                           metrics: Dict[str, float], save_dir: str) -> None:
    """
    Create a comprehensive prediction report with visualizations.
    
    Args:
        y_true: True labels
        y_pred: Predicted probabilities
        feature_names: List of feature names
        importance_scores: Feature importance scores
        metrics: Dictionary of evaluation metrics
        save_dir: Directory to save the report files
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save metrics to JSON
    save_dict_to_json(metrics, os.path.join(save_dir, 'metrics.json'))
    
    # Generate ROC curve
    roc_auc = plot_roc_curve(y_true, y_pred, os.path.join(save_dir, 'roc_curve.png'))
    
    # Generate confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred > 0.5)
    plot_confusion_matrix(cm, os.path.join(save_dir, 'confusion_matrix.png'))
    
    # Generate feature importance plot
    generate_feature_importance_plot(feature_names, importance_scores,
                                  os.path.join(save_dir, 'feature_importance.png'))
    
    # Create summary markdown report
    report_path = os.path.join(save_dir, 'prediction_report.md')
    with open(report_path, 'w') as f:
        f.write("# Loan Default Prediction Report\n\n")
        f.write("## Model Performance Metrics\n")
        for metric, value in metrics.items():
            f.write(f"- {metric}: {value:.4f}\n")
        f.write(f"\n## ROC AUC Score: {roc_auc:.4f}\n")
        f.write("\n## Visualizations\n")
        f.write("- ROC Curve: ![ROC Curve](roc_curve.png)\n")
        f.write("- Confusion Matrix: ![Confusion Matrix](confusion_matrix.png)\n")
        f.write("- Feature Importance: ![Feature Importance](feature_importance.png)\n") 