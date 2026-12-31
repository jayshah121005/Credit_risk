# Credit Risk Assessment Using Machine Learning and SHAP

## Project Overview

The **Credit Risk Assessment System** is a machine learning-based project designed to predict the possibility of a loan applicant defaulting on a loan.

The system uses multiple XGBoost models to classify applicants into Low Risk and High Risk categories. It also uses SHAP (SHapley Additive exPlanations) to help explain model predictions and understand which features influence credit risk.

## Objectives

- Predict the credit default risk of loan applicants.
- Classify applicants into Low Risk and High Risk categories.
- Use XGBoost for machine learning predictions.
- Apply SHAP for model interpretability.
- Improve prediction reliability using probability calibration and an optimized classification threshold.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- FastAPI
- Joblib
- SciPy
- Jupyter Notebook

## Machine Learning Model

The project uses an ensemble of five XGBoost models.

The models process applicant information and generate calibrated default probabilities. The average probability is compared against an optimized threshold to determine the final risk category.

**Classification:**
- Low Risk: Probability is below the threshold.
- High Risk: Probability is equal to or above the threshold.

The current classification
