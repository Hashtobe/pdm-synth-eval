from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from pdm_synth_eval.core.normalize import MetricResult, score_inverse_distance


def windowed_mean_mse(real: pd.DataFrame, syn: pd.DataFrame, n_windows: int = 10) -> MetricResult:
    n = min(len(real), len(syn))
    if n < 5:
        return MetricResult(name="windowed_mean_mse", raw=0.0, score=1.0, details={"note": "too_few_rows"})

    real = real.iloc[:n]
    syn = syn.iloc[:n]

    # split indices into windows
    idx = np.array_split(np.arange(n), n_windows)
    r_means = []
    s_means = []
    for w in idx:
        if len(w) == 0:
            continue
        r_means.append(real.iloc[w].mean(axis=0).values)
        s_means.append(syn.iloc[w].mean(axis=0).values)

    r_means = np.vstack(r_means)
    s_means = np.vstack(s_means)

    mse = float(np.mean((r_means - s_means) ** 2))
    score = score_inverse_distance(mse, alpha=5.0)

    return MetricResult(
        name="windowed_mean_mse",
        raw=mse,
        score=score,
        details={"n": int(n), "n_windows": int(n_windows)},
    )


def run(real: pd.DataFrame, syn: pd.DataFrame) -> Dict[str, MetricResult]:
    return {"windowed_mean": windowed_mean_mse(real, syn, n_windows=10)}
