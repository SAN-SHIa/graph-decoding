"""Frozen-embedding linear probes (author protocol and tuned protocol)."""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


def scores(y, prediction):
    return {"accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0))}


def fit_lr(train_x, train_y, c=1.0, max_iter=1000):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier = LogisticRegression(C=c, random_state=0, max_iter=max_iter).fit(train_x, train_y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return classifier, converged


def linear_probes(embedding, labels, masks):
    """Primary: literal author C=1, raw embedding, max_iter=1000.

    Secondary: training-only scaling, C selected only by validation accuracy.
    The encoder is already frozen; test labels are accessed only for final scores.
    """
    y = labels.cpu().numpy()
    idx = {key: value.cpu().numpy() for key, value in masks.items()}
    x = np.asarray(embedding, dtype=np.float64)
    classifier, converged = fit_lr(x[idx["train"]], y[idx["train"]])
    author_prediction = classifier.predict(x)
    author = {key: scores(y[idx[key]], author_prediction[idx[key]]) for key in ("val", "test")}
    author.update({"C": 1.0, "scaling": "none", "converged": converged})
    scaler = StandardScaler().fit(x[idx["train"]])
    standardized = scaler.transform(x)
    candidates = []
    best = None
    for c in (0.01, 0.1, 1.0, 10.0, 100.0):
        clf, converged = fit_lr(standardized[idx["train"]], y[idx["train"]], c, max_iter=3000)
        validation = scores(y[idx["val"]], clf.predict(standardized[idx["val"]]))
        candidates.append({"C": c, **validation, "converged": converged})
        if best is None or validation["accuracy"] > best[0]:
            best = (validation["accuracy"], c, clf, converged, validation)
    _, c, clf, converged, validation = best
    tuned_prediction = clf.predict(standardized)
    tuned = {"C": c, "scaling": "standardize_fit_train_only", "converged": converged,
             "val": validation, "test": scores(y[idx["test"]], tuned_prediction[idx["test"]]),
             "validation_grid": candidates}
    return {"author": author, "tuned": tuned}, {
        "author_predictions": author_prediction, "tuned_predictions": tuned_prediction,
    }
