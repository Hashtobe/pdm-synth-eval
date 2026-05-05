from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from pdm_synth_eval.core.normalize import MetricResult, score_inverse_distance


def dcr_mean(real: pd.DataFrame, syn: pd.DataFrame) -> MetricResult:
    """Distance to Closest Record (DCR): average NN distance of synthetic to real.

    Interpretation (prototype): larger distance -> lower re-identification risk.
    We convert to score in [0,1] where larger distance -> larger score.
    """
    n = min(len(real), len(syn), 5000)
    if n < 2:
        return MetricResult(name="dcr_mean", raw=0.0, score=1.0, details={"note": "too_few_rows"})

    real_s = real.sample(n=n, random_state=42).values
    syn_s = syn.sample(n=n, random_state=42).values

    nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
    nn.fit(real_s)
    distances, _ = nn.kneighbors(syn_s, n_neighbors=1)
    avg = float(np.mean(distances))
    # Here avg is already in standardized feature space; typical values ~0..few
    score = float(avg / (avg + 1.0))
    return MetricResult(name="dcr_mean", raw=avg, score=score, details={"n": int(n)})


def real_vs_syn_discriminator_auc(real: pd.DataFrame, syn: pd.DataFrame) -> MetricResult:
    """Train a classifier to distinguish real vs synthetic.

    Higher AUC => easier to distinguish => synthetic is less realistic.
    This is NOT a formal privacy guarantee; treat as diagnostic.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    n = min(len(real), len(syn), 5000)
    if n < 50:
        return MetricResult(name="disc_auc", raw=0.5, score=0.5, details={"note": "too_few_rows"})

    r = real.sample(n=n, random_state=42)
    s = syn.sample(n=n, random_state=42)
    X = pd.concat([r, s], axis=0).reset_index(drop=True)
    y = np.array([1] * len(r) + [0] * len(s))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, proba))
    # score: closer to 0.5 is better, closer to 1.0 is worse.
    score = float(1.0 - min(1.0, (auc - 0.5) / 0.5))
    return MetricResult(name="disc_auc", raw=auc, score=score, details={"n": int(n)})


def run(real: pd.DataFrame, syn: pd.DataFrame) -> Dict[str, MetricResult]:
    return {
        "dcr": dcr_mean(real, syn),
        "disc": real_vs_syn_discriminator_auc(real, syn),
    }
