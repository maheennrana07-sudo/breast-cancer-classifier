"""
Breast Cancer Tumour Classifier (Python, scikit-learn)
Author: Maheen Nawaz Rana

Goal: predict whether a tumour is malignant or benign from 30 measurements
of cell nuclei (Wisconsin Diagnostic Breast Cancer dataset).

Same ideas as my MATLAB labs (classification, cross-validation, confusion
matrix), rebuilt in Python and extended to compare three different models.

Run:  pip install scikit-learn pandas matplotlib
      python breast_cancer_classifier.py
"""

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# 1. Load and explore the data -------------------------------------------
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target          # target: 0 = malignant, 1 = benign
print(f"Samples: {X.shape[0]}, features: {X.shape[1]}")
print("Class balance:\n", y.map({0: 'malignant', 1: 'benign'}).value_counts(), "\n")

# 2. Split into training and test sets (stratified keeps class balance) --
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# 3. Define three models. Scaling matters for Logistic Regression and KNN,
#    so each is wrapped in a pipeline (scaler + model) to avoid data leakage.
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)),
    "K-Nearest Neighbours": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE),
}

# 4. Compare models with 5-fold cross-validation on the training set -----
print("5-fold cross-validation accuracy (training set):")
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5)
    cv_results[name] = scores.mean()
    print(f"  {name:22s} {scores.mean():.3f} (+/- {scores.std():.3f})")

best_name = max(cv_results, key=cv_results.get)
best_model = models[best_name]
print(f"\nBest model by cross-validation: {best_name}")

# 5. Final evaluation on the untouched test set --------------------------
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)
test_acc = (y_pred == y_test).mean()
print(f"Test accuracy: {test_acc:.3f}\n")
print(classification_report(y_test, y_pred,
                            target_names=["malignant", "benign"]))

# 6. Confusion matrix figure ---------------------------------------------
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["malignant", "benign"]).plot(
    cmap="Blues")
plt.title(f"{best_name} - confusion matrix (test set)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

# 7. Which measurements matter most? (Random Forest feature importance) --
rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
rf.fit(X_train, y_train)
importance = pd.Series(rf.feature_importances_, index=X.columns)
importance.nlargest(10).sort_values().plot(kind="barh", color="#2D6A8A")
plt.title("Top 10 most important features (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

print("Top 5 features:\n", importance.nlargest(5).round(3))
print("\nSaved: confusion_matrix.png, feature_importance.png")
