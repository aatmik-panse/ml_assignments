# LendingClub Loan Default Prediction

## Project Overview
This project implements a machine learning solution for predicting loan defaults using LendingClub data. The model helps identify borrowers likely to default on their loans based on information available at the time of loan application.

## Project Structure
```
Project NN CV/
├── artifacts/              # Model artifacts and saved models
├── logs/                  # Log files
├── reports/              # Generated analysis reports
└── src/                 # Source code
```

## Features
- Data preprocessing and validation
- Feature engineering
- Neural network model for prediction
- Model evaluation and metrics
- Logging and error handling
- Model persistence

## Requirements
- Python 3.8+
- Dependencies listed in `project_requirements.txt`

## Installation
1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r project_requirements.txt
   ```

## Usage
1. Run the main script:
   ```bash
   python loan_predictor.py
   ```
2. For interactive exploration, use the Jupyter notebook:
   ```bash
   jupyter notebook LendingClub_Loan_Default_Prediction_v2.ipynb
   ```

## Model Architecture
- Input layer: Matches feature dimensions
- Hidden layers: 64 → 32 → 16 neurons with ReLU activation
- Dropout layers for regularization
- Output layer: Single neuron with sigmoid activation
- Optimizer: Adam
- Loss: Binary crossentropy

## Performance Metrics
- Accuracy: >85% (target)
- High recall to minimize missed defaults
- ROC-AUC and Precision-Recall curves
- Confusion matrix analysis

## Data Description
The dataset contains ~396,000 loan records with features including:
- Loan characteristics (amount, term, interest rate)
- Borrower information (employment, income)
- Credit history (credit lines, revolving balance)
- Target variable: loan_status (Fully Paid vs Charged Off)

## Contributing
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments
- LendingClub for providing the dataset
- Contributors and maintainers

## Contact
For questions and feedback, please open an issue in the repository. 