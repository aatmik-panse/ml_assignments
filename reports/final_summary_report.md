# LendingClub Loan Default Prediction - Final Report

This report summarizes the performance of the trained neural network model.

## 1. Performance Metrics

**ROC-AUC Score:** 0.8939

### Classification Report
```
              precision    recall  f1-score   support

 Charged Off       0.81      0.51      0.62     14039
  Fully Paid       0.89      0.97      0.93     60086

    accuracy                           0.88     74125
   macro avg       0.85      0.74      0.78     74125
weighted avg       0.88      0.88      0.87     74125

```

### Confusion Matrix
```
[[ 7095  6944]
 [ 1628 58458]]
```

**True Negatives (Correctly Rejected):** 7095 | **False Positives (Wrongly Approved):** 6944
**False Negatives (Wrongly Rejected):** 1628 | **True Positives (Correctly Approved):** 58458

## 2. Interpretation and Reporting

### Feature Importance (Qualitative Analysis)
- **Financial Strength:** Features like `sub_grade`, `int_rate`, `annual_inc`, and `dti` are traditionally strong indicators of risk. The model likely relies heavily on these.
- **Credit History:** `earliest_cr_year`, `pub_rec_bankruptcies`, and `mort_acc` provide insight into a borrower's long-term financial stability and are crucial for prediction.
*(Note: For a quantitative analysis, techniques like SHAP or Permutation Importance would be required.)*

### Limitations and Future Improvements
- **Model Instability:** The validation metrics fluctuated during training. While `ModelCheckpoint` helps, further tuning of the learning rate or using a different optimizer could lead to more stable convergence.
- **Feature Engineering:** More advanced features could be created, such as the ratio of `revol_bal` to `annual_inc` or the length of the borrower's credit history.
- **Alternative Models:** For tabular data, Gradient Boosting models (like XGBoost or LightGBM) often provide superior performance and better interpretability. These should be explored as a benchmark.
