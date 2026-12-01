# Breast Cancer Tumour Classifier

A machine learning project that predicts whether a tumour is **malignant** or **benign** from 30 measurements of cell nuclei, using the Wisconsin Diagnostic Breast Cancer dataset (569 samples).

## What it does
- Compares three models: Logistic Regression, K-Nearest Neighbours and Random Forest
- Uses feature scaling (pipelines, so there is no data leakage) and 5-fold cross-validation
- Evaluates the best model on a held-out test set (**98.2% accuracy**)
- Produces a confusion matrix and a feature-importance chart

## Results
| Model | CV accuracy |
|---|---|
| Logistic Regression | 98.0% |
| K-Nearest Neighbours | 96.7% |
| Random Forest | 96.0% |

![Confusion matrix](confusion_matrix.png)
![Feature importance](feature_importance.png)

## Run it
```bash
pip install -r requirements.txt
python breast_cancer_classifier.py
```

## Author
Maheen Nawaz Rana, Artificial Intelligence Systems student, Vilnius Tech
