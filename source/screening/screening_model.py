"""Dementia screening classifiers from the PMU-C 12-month report, evaluated with numpy alone.

    random forest        healthy (HC) vs impaired (MCI or AZ)   -> p_impaired
    logistic regression  HC / MCI / AZ                           -> p_three_class, columns = model["three_class"]["classes"]

The model file is model_numpy.json from skeleton-extraction models/report2 (DVC). It holds the fitted pipelines as plain
arrays (median impute -> standard scale -> classifier), so no scikit-learn or pickle is needed. The training script checks
this file against scikit-learn on every fit (max difference < 1e-9).

Input X: one row per participant. Each value is the median of a feature over that participant's TUG rounds, with columns in
model["features"] order. NaN means missing; the median is imputed, as in training. The report only scored rows with
at least model["min_features"] values present.
"""
import json

import numpy as np


def parse(m):
    """Turn a model dict (json.load of model_numpy.json) into arrays."""
    for part in (m["two_class"], m["three_class"]):
        for k in ("impute", "mean", "scale", "coef", "intercept"):
            if k in part:
                part[k] = np.asarray(part[k], dtype=float)
    for t in m["two_class"]["trees"]:
        for k in ("left", "right", "feature"):
            t[k] = np.asarray(t[k], dtype=np.int64)
        t["threshold"] = np.asarray(t["threshold"], dtype=float)
        t["proba"] = np.asarray(t["proba"], dtype=float)
    return m


def load(path):
    with open(path) as fh:
        return parse(json.load(fh))


def _standardise(part, X):
    return (np.where(np.isnan(X), part["impute"], X) - part["mean"]) / part["scale"]


def predict(m, X):
    """Return (p_impaired, p_three_class) for X of shape (n, len(m["features"]))."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    rows = np.arange(len(X))
    two, three = m["two_class"], m["three_class"]
    Z = _standardise(two, X).astype(np.float32).astype(float)  # trees split on float32 values, as in scikit-learn
    p = np.zeros((len(X), len(two["classes"])))
    for t in two["trees"]:
        node = np.zeros(len(X), dtype=np.int64)
        inner = t["left"][node] != -1
        while inner.any():
            left = Z[rows, t["feature"][node]] <= t["threshold"][node]
            node = np.where(inner, np.where(left, t["left"][node], t["right"][node]), node)
            inner = t["left"][node] != -1
        p += t["proba"][node]
    p /= len(two["trees"])
    s = _standardise(three, X) @ three["coef"].T + three["intercept"]
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return p[:, two["classes"].index(two["positive_class"])], e / e.sum(axis=1, keepdims=True)
