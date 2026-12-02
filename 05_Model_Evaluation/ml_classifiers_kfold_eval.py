# -*- coding: utf-8 -*-
"""
classifiers.py - SVM/KNN/GB/RF classifiers + k-fold evaluation harness

Basis: 모델_아키텍처_분석.md ("Model Architecture Analysis", a Korean-language
doc in 07_Document), Table 4 (Analysis 1-6, SVM/KNN/GB/RF comparison),
Table 6 (Model 3/4 k-fold=5,10,15 Accuracy/Recall/Precision/F1-score)

[Values not specified in the paper, decided by this project - see DEVIATIONS.md]
- Each classifier's detailed hyperparameters (SVM kernel/C/gamma, KNN's K,
  GB/RF tree count, etc.): not specified at all in the paper. Uses
  scikit-learn defaults and states this explicitly.
- Metric computation: accuracy_score, and precision/recall/f1 default to
  weighted-average given the class imbalance (Control 110, Prodromal 58, PD
  135) (keeping the convention this project has used in prior sessions too).
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def get_classifiers():
    """The 4 classifiers mentioned in Table 4. Hyperparameters not specified in the paper -> uses sklearn defaults."""
    return {
        "SVM": SVC(),
        "KNN": KNeighborsClassifier(),
        "GB": GradientBoostingClassifier(),
        "RF": RandomForestClassifier(),
    }


def evaluate_classifier(clf, X_train, y_train, X_test, y_test):
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def kfold_evaluate(X, y, kfold_splits, clf_name="GB"):
    """
    kfold_splits: takes a list of (train_idx, test_idx) in the style of
                  dataset.get_kfold_splits(), or (X_train,y_train,X_test,y_test)
                  tuples, and produces the k-fold average performance.
    clf_name: one of the keys from get_classifiers(). Per the paper's text, GB generally performs best (Table 4).
    """
    results = []
    for fold_i, (train_idx, test_idx) in enumerate(kfold_splits):
        clf = get_classifiers()[clf_name]
        metrics = evaluate_classifier(clf, X[train_idx], y[train_idx], X[test_idx], y[test_idx])
        metrics["fold"] = fold_i
        results.append(metrics)

    agg = {
        k: float(np.mean([r[k] for r in results]))
        for k in ("accuracy", "precision", "recall", "f1")
    }
    return agg, results


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 20))
    y = rng.integers(0, 3, size=60)
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(X, y))
    agg, per_fold = kfold_evaluate(X, y, splits, clf_name="GB")
    print("5-fold GB avg:", agg)
