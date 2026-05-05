from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np


class MetricResult:
    def __init__(self, name: str, raw: float, score: float, details: Dict):
   
       
        self.name = name
        self.raw = raw
        self.score = score
        self.details = details

    def __repr__(self):
        
        return (
            f"MetricResult("
            f"name={self.name!r}, "
            f"raw={self.raw:.6f}, "
            f"score={self.score:.6f}, "
            f"details={self.details}"
            f")"
        )

    def to_dict(self):
       
        return {
            "name": self.name,
            "raw": self.raw,
            "score": self.score,
            "details": self.details,
        }



def score_inverse_distance(distance: float, alpha: float = 1.0, clip: bool = True) -> float:
   
    d = float(distance)
    if d < 0:
        d = 0.0
    s = 1.0 / (1.0 + alpha * d)
    return float(np.clip(s, 0.0, 1.0) if clip else s)


def score_one_minus(x: float, clip: bool = True) -> float:
    s = 1.0 - float(x)
    return float(np.clip(s, 0.0, 1.0) if clip else s)


def score_identity(x: float, clip: bool = True) -> float:
    s = float(x)
    return float(np.clip(s, 0.0, 1.0) if clip else s)
