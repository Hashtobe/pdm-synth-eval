from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from pdm_synth_eval.core.normalize import MetricResult, score_identity


def _split(real_X: pd.DataFrame, real_y: pd.Series, task_type: str):
    if task_type == "classification":
        counts = pd.Series(real_y).value_counts()
        if len(counts) > 1 and int(counts.min()) >= 2:
            return train_test_split(
                real_X, real_y, test_size=0.3, random_state=42, stratify=real_y
            )
        # Stratifizierung scheitert an Klassen mit nur einer Beobachtung.
        rare = sorted(counts[counts < 2].index.tolist())
        logging.getLogger("pdm-eval").warning(
            "Baseline split: stratification not possible, classes with <2 members: %s. "
            "Falling back to an unstratified split.",
            rare,
        )
    return train_test_split(real_X, real_y, test_size=0.3, random_state=42)


def _classification_scores(model, X_test, y_test) -> Dict[str, float]:
    proba = None
    try:
        proba = model.predict_proba(X_test)[:, 1]
    except Exception:
        proba = None
    pred = model.predict(X_test)
    out = {}
    # ROC-AUC nur bei zwei Klassen, sonst makro-gemittelter F1.
    if proba is not None and len(np.unique(y_test)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_test, proba))
    out["f1"] = float(f1_score(y_test, pred, average="binary" if len(np.unique(y_test)) == 2 else "macro"))
    return out


def _regression_scores(model, X_test, y_test) -> Dict[str, float]:
    pred = model.predict(X_test)
    out = {
        "rmse": float(mean_squared_error(y_test, pred, squared=False)),
        "r2": float(r2_score(y_test, pred)),
    }
    return out


def _pick_utility_score(task_type: str, scores: Dict[str, float]) -> float:
    # Skalarer Kennwert, der in den Modul-Score eingeht.
    if task_type == "classification":
        return float(scores.get("roc_auc", scores.get("f1", 0.0)))
    if "r2" in scores:
        return float(max(0.0, min(1.0, (scores["r2"] + 1.0) / 2.0)))
    rmse = float(scores.get("rmse", 0.0))
    return float(1.0 / (1.0 + rmse))


def tstr(real_X: pd.DataFrame, real_y: pd.Series, syn_X: pd.DataFrame, syn_y: pd.Series, task_type: str) -> MetricResult:
    X_test_real = real_X
    y_test_real = real_y

    if task_type == "classification":
        model = RandomForestClassifier(n_estimators=300, random_state=42)
        model.fit(syn_X, syn_y)
        scores = _classification_scores(model, X_test_real, y_test_real)
        scalar = _pick_utility_score(task_type, scores)
        return MetricResult("tstr", raw=scalar, score=score_identity(scalar), details=scores)

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(syn_X, syn_y)
    scores = _regression_scores(model, X_test_real, y_test_real)
    scalar = _pick_utility_score(task_type, scores)
    return MetricResult("tstr", raw=scalar, score=score_identity(scalar), details=scores)


def trts(real_X: pd.DataFrame, real_y: pd.Series, syn_X: pd.DataFrame, syn_y: pd.Series, task_type: str) -> MetricResult:
    if task_type == "classification":
        model = RandomForestClassifier(n_estimators=300, random_state=42)
        model.fit(real_X, real_y)
        scores = _classification_scores(model, syn_X, syn_y)
        scalar = _pick_utility_score(task_type, scores)
        return MetricResult("trts", raw=scalar, score=score_identity(scalar), details=scores)

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(real_X, real_y)
    scores = _regression_scores(model, syn_X, syn_y)
    scalar = _pick_utility_score(task_type, scores)
    return MetricResult("trts", raw=scalar, score=score_identity(scalar), details=scores)


def baseline_real(real_X: pd.DataFrame, real_y: pd.Series, task_type: str) -> MetricResult:
    X_train, X_test, y_train, y_test = _split(real_X, real_y, task_type)
    if task_type == "classification":
        model = RandomForestClassifier(n_estimators=300, random_state=42)
        model.fit(X_train, y_train)
        scores = _classification_scores(model, X_test, y_test)
        scalar = _pick_utility_score(task_type, scores)
        return MetricResult("baseline_real", raw=scalar, score=score_identity(scalar), details=scores)

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    scores = _regression_scores(model, X_test, y_test)
    scalar = _pick_utility_score(task_type, scores)
    return MetricResult("baseline_real", raw=scalar, score=score_identity(scalar), details=scores)


def run(real_X: pd.DataFrame, syn_X: pd.DataFrame, real_y: Optional[pd.Series], syn_y: Optional[pd.Series], task_type: Optional[str]) -> Dict[str, MetricResult]:
    if real_y is None or syn_y is None or task_type is None:
        return {
            "baseline_real": MetricResult("baseline_real", raw=0.0, score=0.0, details={"error": "target/task_type not provided"}),
            "tstr": MetricResult("tstr", raw=0.0, score=0.0, details={"error": "target/task_type not provided"}),
            "trts": MetricResult("trts", raw=0.0, score=0.0, details={"error": "target/task_type not provided"}),
        }

    if task_type == "classification":
        real_y2 = pd.Series(real_y).astype(int)
        syn_y2 = pd.Series(syn_y).astype(int)
    else:
        real_y2 = pd.to_numeric(pd.Series(real_y), errors="coerce").fillna(0.0)
        syn_y2 = pd.to_numeric(pd.Series(syn_y), errors="coerce").fillna(0.0)

    return {
        "baseline_real": baseline_real(real_X, real_y2, task_type),
        "tstr": tstr(real_X, real_y2, syn_X, syn_y2, task_type),
        "trts": trts(real_X, real_y2, syn_X, syn_y2, task_type),
    }
