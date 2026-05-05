from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from pdm_synth_eval.core.aggregate import weighted_sum
from pdm_synth_eval.core.dataset import Meta
from pdm_synth_eval.metrics import drift, privacy, statistical, temporal, utility


def _module_payload(metric_results: Dict[str, Any]) -> Dict[str, Any]:
    # metric_results: name -> MetricResult
    metrics = []
    scores = {}
    for _k, mr in metric_results.items():
        metrics.append({"name": mr.name, "raw": float(mr.raw), "score": float(mr.score), "details": mr.details})
        scores[mr.name] = float(mr.score)
    module_score = sum(scores.values()) / len(scores) if scores else 0.0
    return {"score": float(module_score), "metrics": metrics}


def evaluate_framework(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    schema: Dict[str, Any],
    usecase_weights: Dict[str, float],
    meta: Optional[Meta] = None,
    raw_real_df: Optional[pd.DataFrame] = None,
    raw_syn_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Run all 5 modules and return a JSON-serializable result.
Die Funktion evaluate_framework führt die eigentliche Bewertung durch.
Sie ruft intern alle Bewertungsmodule auf,
darunter statistische Ähnlichkeit, zeitliche Struktur,
Utility, Drift und Privacy, und berechnet daraus einen Gesamtscore.
    """

    # Module 1: Statistical similarity
    m1 = statistical.run(real, synthetic)

    # Module 2: Temporal / time-structure diagnostics (proxy on feature series)
    m2 = temporal.run(real, synthetic)

    # Module 3: Utility (requires target)
    y_real = None
    y_syn = None
    task_type = None
    target = schema.get("target")
    task_type = schema.get("task_type")
    if target and raw_real_df is not None and raw_syn_df is not None:
        y_real = raw_real_df[target]
        y_syn = raw_syn_df[target]
    m3 = utility.run(real, synthetic, y_real, y_syn, task_type)

    # Module 4: Drift
    m4 = drift.run(real, synthetic)

    # Module 5: Privacy
    m5 = privacy.run(real, synthetic)

    modules = {
        "statistical": _module_payload(m1),
        "temporal": _module_payload(m2),
        "utility": _module_payload(m3),
        "drift": _module_payload(m4),
        "privacy": _module_payload(m5),
    }

    module_scores = {k: float(v["score"]) for k, v in modules.items()}
    total = weighted_sum(module_scores, usecase_weights)

    return {
        "total_score": float(total),
        "usecase_weights": usecase_weights,
        "modules": modules,
        "schema": {
            "continuous_features": schema.get("continuous_features", []),
            "categorical_features": schema.get("categorical_features", []),
            "target": schema.get("target"),
            "task_type": schema.get("task_type"),
            "id_column": schema.get("id_column"),
            "time_column": schema.get("time_column"),
            "window_column": schema.get("window_column"),
        },
    }
