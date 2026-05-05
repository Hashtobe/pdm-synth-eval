from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from pdm_synth_eval.core.normalize import MetricResult, score_inverse_distance


def _acf(x: np.ndarray, nlags: int = 40) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - float(np.mean(x))
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return np.zeros(nlags + 1, dtype=float)
    acf_vals = [1.0]
    for lag in range(1, nlags + 1):
        if lag >= len(x):
            acf_vals.append(0.0)
        else:
            acf_vals.append(float(np.dot(x[:-lag], x[lag:]) / denom))
    return np.array(acf_vals, dtype=float)


def acf_l2(real: pd.DataFrame, syn: pd.DataFrame, nlags: int = 40) -> MetricResult:
    diffs: List[float] = []
    for col in real.columns:
        r = _acf(real[col].values, nlags=nlags)
        s = _acf(syn[col].values, nlags=nlags)
        diffs.append(float(np.linalg.norm(r - s)))
    raw = float(np.mean(diffs)) if diffs else 0.0
    return MetricResult(
        name="acf_l2",
        raw=raw,
        score=score_inverse_distance(raw, alpha=0.5),
        details={"nlags": int(nlags), "per_feature": dict(zip(real.columns.tolist(), diffs))},
    )


def fft_mag_l2(real: pd.DataFrame, syn: pd.DataFrame, n_freq: int = 128) -> MetricResult:
    diffs: List[float] = []
    for col in real.columns:
        r = np.abs(np.fft.rfft(real[col].values))
        s = np.abs(np.fft.rfft(syn[col].values))
        r = r[:n_freq]
        s = s[:n_freq]
        # Pad if needed
        if len(r) < n_freq:
            r = np.pad(r, (0, n_freq - len(r)))
        if len(s) < n_freq:
            s = np.pad(s, (0, n_freq - len(s)))
        diffs.append(float(np.linalg.norm(r - s)))
    raw = float(np.mean(diffs)) if diffs else 0.0
    return MetricResult(
        name="fft_mag_l2",
        raw=raw,
        score=score_inverse_distance(raw, alpha=0.05),
        details={"n_freq": int(n_freq), "per_feature": dict(zip(real.columns.tolist(), diffs))},
    )


def run(real: pd.DataFrame, syn: pd.DataFrame) -> Dict[str, MetricResult]:
    return {
        "acf": acf_l2(real, syn, nlags=40),
        "fft": fft_mag_l2(real, syn, n_freq=128),
    }
