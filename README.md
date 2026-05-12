# Credit Card Default Prediction

## Business Problem
Financial institutions lose significant revenue when clients default on credit card payments. This project builds a machine learning model to identify high-risk clients before a default occurs, enabling proactive intervention and smarter credit decisions.

## Dataset
- Source: UCI Machine Learning Repository - Default of Credit Card Clients
- 30,000+ client records
- Features include payment history, bill amounts, demographics, and credit limits

## Approach
Applied the SEMMA (Sample, Explore, Modify, Model, Assess) methodology with a stratified 64/16/20 train/validation/test split.

## Models Trained
- Logistic Regression
- Decision Tree
- Gradient Boosted Tree (Tuned)
- Bootstrap Forest
- Neural Network
- Linear Discriminant Analysis
- K-Nearest Neighbors
- Naive Bayes

## Results
| Model | Accuracy | AUC-ROC |
|---|---|---|
| Tuned Gradient Boosted Tree | 81.78% | 0.7874 |

## Key Findings
- Recent payment behavior was the single strongest predictor of default, accounting for 42.6% of feature importance
- Demographics ranked at the bottom of feature importance; payment behavior matters far more than who someone is
- Naive Bayes achieved the highest recall (~60%), valuable in credit lending, where missed defaults are more costly than false alarms

## Files
- `Group_4a_Project_2_Final.ipynb` — Full Python notebook with modeling code
- `Executive Summary Predictive Modeling Group 4A.pdf` — Executive summary of findings
- `Default of Credit Card Clients - Predictive Analysis_Group 4A.pptx` — Presentation deck

## Tools
Python, scikit-learn, pandas, SEMMA methodology
