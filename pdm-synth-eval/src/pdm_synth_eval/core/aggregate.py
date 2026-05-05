from __future__ import annotations

from typing import Dict

import numpy as np


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    w = {k: float(v) for k, v in weights.items()}
    s = sum(w.values())
    if s <= 0:
        raise ValueError("Weight sum must be > 0")
    return {k: v / s for k, v in w.items()}


def weighted_sum(scores: Dict[str, float], weights: Dict[str, float]) -> float:
    w = normalize_weights(weights)
    total = 0.0
    for k, weight in w.items():
        if k not in scores:
            raise KeyError(f"Missing score for '{k}'")
        total += float(scores[k]) * float(weight)
    return float(np.clip(total, 0.0, 1.0))
