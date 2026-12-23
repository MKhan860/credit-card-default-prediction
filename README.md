# Credit Card Default Prediction

Predicting which credit card clients will default on their next payment, and identifying what actually drives that risk.

## Business Problem

Financial institutions lose significant revenue when clients default on credit card payments. This project builds a machine learning model to identify high-risk clients before a default occurs, enabling proactive intervention and smarter credit decisions.

## Dataset

[UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Taiwan, 2005)

- 30,000 client records (29,932 after cleaning)
- 23 predictor features across four groups: demographics, payment history, bill amounts, payment amounts
- 22% default rate, so accuracy alone is misleading — a model predicting "no default" every time scores 78%

## Approach

SEMMA (Sample, Explore, Modify, Model, Assess) with a stratified 64/16/20 train/validation/test split. Eight classification algorithms tuned via `GridSearchCV` with 3-fold and 5-fold cross-validation, evaluated on accuracy, precision, recall, F1 and AUC-ROC.

## Model Performance

Sorted by AUC-ROC, the metric chosen over accuracy because of the class imbalance.

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| **Boosted Tree (tuned)** | 0.8248 | 0.6745 | 0.4043 | 0.5056 | **0.7874** |
| Bootstrap Forest | 0.8242 | 0.6698 | 0.4072 | 0.5064 | 0.7782 |
| Logistic Regression | 0.8240 | 0.6823 | 0.3845 | 0.4919 | 0.7761 |
| Discriminant Analysis (LDA) | 0.8252 | 0.6783 | 0.4015 | 0.5044 | 0.7741 |
| Decision Tree | 0.8250 | 0.6880 | 0.3845 | 0.4933 | 0.7629 |
| Naive Bayes | 0.7555 | 0.4601 | **0.5975** | 0.5199 | 0.7624 |
| Neural Network | 0.7981 | 0.5721 | 0.3516 | 0.4355 | 0.7365 |
| K-Nearest Neighbors (k=9) | 0.7636 | 0.4017 | 0.1367 | 0.2039 | 0.6333 |

The tuned Boosted Tree had the strongest ability to separate defaulters from non-defaulters across all probability thresholds. On the test set it correctly identified 478 of 1,326 actual defaulters while staying 95% accurate on non-defaulters.

Naive Bayes is worth noting separately: it caught the most defaulters (recall 0.5975) but was wrong about half the time it flagged someone (precision 0.4601). Which model you deploy depends on what a false alarm costs relative to a missed default.

## Key Findings

![Feature importance: recent payment behavior dominates default risk](feature-importance.png)

**Behavior beats profile.** The single most recent month's payment delay accounted for 42.6% of total feature importance. The top three predictors were all recent payment history.

Demographic attributes — age, education, marital status — ranked at the bottom. What someone recently did predicts what they will do next far better than who they are.

That finding has a practical consequence: an early warning system built on repayment delays is more useful than one built on customer segments, and it updates every billing cycle.

## Files

| File | What it is |
|---|---|
| `Group_4a_Project_2_Final.ipynb` | Full Python notebook with the modeling code |
| `Executive Summary Predictive Modeling Group 4A.pdf` | Executive summary of findings |
| `Default of Credit Card Clients - Predictive Analysis_Group 4A.pptx` | Presentation deck |

## Tools

Python, scikit-learn, pandas, numpy, SEMMA methodology

## Notes

Course project for OPIM 5604 (Predictive Modeling), University of Connecticut, April 2026. Completed as a four-person team; I owned the modeling and evaluation section (model selection, tuning, performance comparison, and feature importance analysis) and presented it.
