from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics.pairwise import rbf_kernel

from pdm_synth_eval.core.normalize import MetricResult, score_inverse_distance, score_one_minus


def ks_mean_stat(real: pd.DataFrame, syn: pd.DataFrame) -> MetricResult:
    stats: List[float] = []
    for col in real.columns:
        stat, _p = ks_2samp(real[col].values, syn[col].values)
        stats.append(float(stat))
    raw = float(np.mean(stats)) if stats else 0.0
    return MetricResult(
        name="ks_mean_stat",
        raw=raw,
        score=score_one_minus(raw),
        details={"per_feature": dict(zip(real.columns.tolist(), stats))},
    )


def wasserstein_mean(real: pd.DataFrame, syn: pd.DataFrame) -> MetricResult:
    dists: List[float] = []
    for col in real.columns:
        dist = wasserstein_distance(real[col].values, syn[col].values)
        dists.append(float(dist))
    raw = float(np.mean(dists)) if dists else 0.0
    return MetricResult(
        name="wasserstein_mean",
        raw=raw,
        score=score_inverse_distance(raw, alpha=1.0),
        details={"per_feature": dict(zip(real.columns.tolist(), dists))},
    )


def corr_frobenius(real: pd.DataFrame, syn: pd.DataFrame) -> MetricResult:
    if real.shape[1] < 2:
        return MetricResult(name="corr_frobenius", raw=0.0, score=1.0, details={})
    r = np.nan_to_num(real.corr().values)
    s = np.nan_to_num(syn.corr().values)
    diff = float(np.linalg.norm(r - s, ord="fro"))
    return MetricResult(
        name="corr_frobenius",
        raw=diff,
        score=score_inverse_distance(diff, alpha=0.5),
        details={"frobenius": diff},
    )


def mmd_rbf(real: pd.DataFrame, syn: pd.DataFrame, gamma: float | None = None) -> MetricResult:
    # Teilstichprobe aus Laufzeitgründen, die Kernelmatrix wächst quadratisch.
    n = min(len(real), len(syn), 2000)
    r = real.sample(n=n, random_state=42).values
    s = syn.sample(n=n, random_state=42).values

    if gamma is None:
        # Median-Heuristik auf den realen Daten bestimmt die Kernelbreite.
        m = min(n, 500)
        rs = r[:m]
        d2 = np.sum((rs[:, None, :] - rs[None, :, :]) ** 2, axis=2)
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        gamma = 1.0 / (2.0 * med) if med > 0 else 1.0

    k_rr = rbf_kernel(r, r, gamma=gamma)
    k_ss = rbf_kernel(s, s, gamma=gamma)
    k_rs = rbf_kernel(r, s, gamma=gamma)
    raw = float(k_rr.mean() + k_ss.mean() - 2.0 * k_rs.mean())
    return MetricResult(
        name="mmd_rbf",
        raw=raw,
        score=score_inverse_distance(raw, alpha=5.0),
        details={"gamma": float(gamma), "n": int(n)},
    )


def run(real: pd.DataFrame, syn: pd.DataFrame) -> Dict[str, MetricResult]:
    return {
        "ks": ks_mean_stat(real, syn),
        "wasserstein": wasserstein_mean(real, syn),
        "corr": corr_frobenius(real, syn),
        "mmd": mmd_rbf(real, syn),
    }
