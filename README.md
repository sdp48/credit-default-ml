# Credit Card Default Prediction – Machine Learning Pipeline
This project builds an end-to-end machine learning pipeline to predict whether a customer will default on their next credit card payment using real financial data.

## Dataset
The dataset contains real customer credit and payment history records.

Each row represents one customer.

The target variable is:
- `default.payment.next.month`
  - 1 = customer will default
  - 0 = customer will not default

Example feature groups include:
- credit limit and demographics
- past repayment status
- recent bill amounts
- recent payment amounts

The `ID` column is an identifier and is not used as a model feature.

## Project Structure

```
credit-default-ml-pipeline/
├─ data/
│ └─ UCI_Credit_card.csv
├─ main.py
└─ README.md
```

## Project Workflow
1. Load and clean the data using pandas and NumPy
2. Remove duplicate rows and basic invalid values using pandas and NumPy
3. Split the data into training and testing sets
4. Preprocess numeric features using a scikit-learn pipeline
   - missing value imputation
   - feature scaling
5. Train two models using `fit()` (with class weighting to address class imbalance):
   - Logistic Regression
   - Random Forest
6. Evaluate the models using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - ROC-AUC
7. Select the best model based on ROC-AUC
8. Visualize performance using matplotlib:
   - Confusion matrix
   - ROC curve
9. Generate example predictions and default risk probabilities for new customers

## Libraries Used
- pandas
- numpy
- scikit-learn
- matplotlib

## Environment Setup
From the project root directory:
### 1. Create a virtual environment

```bash
python3 -m venv .venv
```

### 2. Activate the Virtual Environment

```bash
source .venv/bin/activate
```
### 3. Install required libraries

```bash
pip install pandas numpy scikit-learn matplotlib
```
## How to Run
After activating the virtual environment, run:

```bash
python main.py
```

This will:
- train both models
- print evaluation metrics to the terminal
- display a confusion matrix
- display a ROC curve
- print example default predictions and risk probabilities

## Results Summary

In this project, a Random Forest model achieved the highest ROC-AUC and was selected as the final model.

The final Random Forest model achieved a ROC-AUC of approximately 0.77.

The model produces both:
- a predicted class (default or not)
- a probability score that represents the customer’s estimated default risk

These probability scores can be used to rank customers by risk and to flag high-risk customers for review.

## Notes
- This dataset represents customers from a single financial institution and region.  
- The pipeline is designed to be retrained on other institutions’ customer data.