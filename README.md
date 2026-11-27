# Datheon Machine Learning & Data Science Internship

**Intern:** Meer Arslan Khan
**Program:** Machine Learning & Data Science (virtual, 4 weeks)
**Tools:** Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, matplotlib, seaborn, Jupyter

This repository contains my completed internship tasks. Each task is a self-contained Jupyter Notebook with code, plots and a short conclusion.

## Repository Structure

```
├── Task1_Iris_Classification/
│   └── task1_iris.ipynb
├── Task2_House_Price_Prediction/
│   └── task2_housing.ipynb
├── Task3_Customer_Churn/
│   └── Task3_Customer_Churn_Classifier.ipynb
├── requirements.txt
└── README.md
```

## Results at a Glance

| Task | Problem | Models | Key Result |
|------|---------|--------|------------|
| 1 | Multi-class classification (Iris) | Logistic Regression, Decision Tree | 93.33% test accuracy (both models) |
| 2 | Housing price prediction (regression) | OLS, Ridge, Lasso | Best R² = **ADD_VALUE**, RMSE = **ADD_VALUE** |
| 3 | Customer churn prediction | Random Forest, XGBoost | XGBoost test ROC-AUC = **0.844** |

---

## Task 1: Multi-Class Benchmark Classification (Iris)

**Goal:** Build a clean classification pipeline and compare two simple models.

**Approach:**
1. Loaded the Iris dataset and split it 80/20 into train and test sets.
2. Scaled the features with `StandardScaler`.
3. Trained a Logistic Regression model and a Decision Tree.
4. Evaluated both with accuracy, precision, recall and F1-score.
5. Plotted a confusion matrix heatmap and the decision boundaries.

**Result:** Both models reached **93.33% test accuracy**. Iris is a small, clean dataset, so even simple models separate the three flower classes well. The decision boundary plot shows Logistic Regression drawing straight lines, while the Decision Tree draws blocky, rectangular regions.

---

## Task 2: Real Estate Housing Price Prediction (Ridge & Lasso)

**Goal:** Predict house prices on the California Housing dataset and see how regularization changes a regression model.

**Approach:**
1. Loaded `housing.csv` and handled missing values and the categorical `ocean_proximity` column.
2. Scaled the numeric features and split the data into train and test sets.
3. Trained three models: plain Linear Regression (OLS), Ridge (L2) and Lasso (L1).
4. Compared them using RMSE, MAE and R².
5. Plotted residuals to check how well each model fits.

**Result:** ADD 2-3 SENTENCES HERE, for example which model scored best, and whether Lasso removed any features. Ridge shrinks all coefficients smoothly, while Lasso can push weak ones to exactly zero, which acts as automatic feature selection.

---

## Task 3: Predictive Customer Churn Classifier (Random Forest & XGBoost)

**Goal:** Predict which telecom customers will leave, handle the heavy class imbalance, and reach a ROC-AUC above 0.80.

**Approach:**
1. Loaded the Telco Customer Churn dataset (7,043 customers).
2. Cleaned `TotalCharges`: converted it to numeric and filled the 11 blank rows (new customers with tenure 0) with 0.
3. Checked the imbalance: only about 26.5% of customers churn.
4. Encoded categorical features with `OneHotEncoder`.
5. Balanced the classes with **SMOTE**, placed inside the cross-validation pipeline so no synthetic data leaks into validation folds.
6. Trained Random Forest and XGBoost with stratified 5-fold cross-validation.
7. Evaluated on a held-out 20% test set with a ROC curve, confusion matrix and top-10 feature importances.

**Results:**

| Model | CV ROC-AUC | Test ROC-AUC |
|-------|-----------|--------------|
| Random Forest | 0.840 | 0.836 |
| XGBoost | 0.844 | 0.844 |

Both models beat the required 0.80 target. The strongest churn signal is a **month-to-month contract**, followed by having no tech support, no online security, paying by electronic check, and short tenure. Churn-class recall is about 0.57 to 0.58, so the models still miss some churners. Lowering the decision threshold would catch more of them at the cost of precision.

---



Open any notebook and choose **Run All**. Tasks 2 and 3 download their datasets from public URLs, so an internet connection is needed.