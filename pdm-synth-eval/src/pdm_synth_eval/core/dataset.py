from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class Meta:
    feature_columns: List[str]
    continuous: List[str]
    categorical: List[str]
    target: Optional[str]
    task_type: Optional[str]
    id_column: Optional[str]
    time_column: Optional[str]
    window_column: Optional[str]
    scaler: StandardScaler
    encoder: OneHotEncoder


def _ensure_columns(df: pd.DataFrame, cols: List[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def load_and_prepare(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    schema: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, Meta]:
    

    real_df = real_df.copy()
    synthetic_df = synthetic_df.copy()

    cont = list(schema.get("continuous_features", []))
    cat = list(schema.get("categorical_features", []))
    target = schema.get("target")
    task_type = schema.get("task_type")
    id_col = schema.get("id_column")
    time_col = schema.get("time_column")
    win_col = schema.get("window_column")

    required = cont + cat
    if target:
        required += [target]
    for c in [id_col, time_col, win_col]:
        if c:
            required += [c]

    _ensure_columns(real_df, required)
    _ensure_columns(synthetic_df, required)

    # Sort by (id, time) if available to make drift/temporal evaluations reproducible
    sort_cols = []
    if id_col:
        sort_cols.append(id_col)
    if time_col:
        sort_cols.append(time_col)
    if sort_cols:
        real_df = real_df.sort_values(sort_cols).reset_index(drop=True)
        synthetic_df = synthetic_df.sort_values(sort_cols).reset_index(drop=True)

    # Keep only schema columns (avoid extra cols drifting into evaluation)
    keep_cols = list(dict.fromkeys(required))
    real_df = real_df[keep_cols]
    synthetic_df = synthetic_df[keep_cols]

    # Target extraction
    y_real = None
    y_syn = None
    if target:
        y_real = real_df[target]
        y_syn = synthetic_df[target]

    # Feature extraction
    drop_cols = [c for c in [target, id_col, time_col, win_col] if c]
    X_real_raw = real_df.drop(columns=drop_cols, errors="ignore")
    X_syn_raw = synthetic_df.drop(columns=drop_cols, errors="ignore")

    # Basic type handling
    for c in cont:
        X_real_raw[c] = pd.to_numeric(X_real_raw[c], errors="coerce")
        X_syn_raw[c] = pd.to_numeric(X_syn_raw[c], errors="coerce")

    for c in cat:
        X_real_raw[c] = X_real_raw[c].astype(str)
        X_syn_raw[c] = X_syn_raw[c].astype(str)

    # Impute missing values simply (prototype)
    for c in cont:
        m = float(np.nanmedian(X_real_raw[c].values))
        X_real_raw[c] = X_real_raw[c].fillna(m)
        X_syn_raw[c] = X_syn_raw[c].fillna(m)

    for c in cat:
        X_real_raw[c] = X_real_raw[c].fillna("__MISSING__")
        X_syn_raw[c] = X_syn_raw[c].fillna("__MISSING__")

    # Scale continuous on REAL, then apply to both
    scaler = StandardScaler()
    X_real_cont = pd.DataFrame(index=X_real_raw.index)
    X_syn_cont = pd.DataFrame(index=X_syn_raw.index)
    if cont:
        X_real_cont = pd.DataFrame(
            scaler.fit_transform(X_real_raw[cont]),
            columns=cont,
            index=X_real_raw.index,
        )
        X_syn_cont = pd.DataFrame(
            scaler.transform(X_syn_raw[cont]),
            columns=cont,
            index=X_syn_raw.index,
        )
    else:
        scaler.fit(np.zeros((1, 1)))

    # One-hot encode categorical on REAL, apply to both
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_real_cat = pd.DataFrame(index=X_real_raw.index)
    X_syn_cat = pd.DataFrame(index=X_syn_raw.index)
    if cat:
        real_ohe = encoder.fit_transform(X_real_raw[cat])
        syn_ohe = encoder.transform(X_syn_raw[cat])
        cat_names = encoder.get_feature_names_out(cat).tolist()
        X_real_cat = pd.DataFrame(real_ohe, columns=cat_names, index=X_real_raw.index)
        X_syn_cat = pd.DataFrame(syn_ohe, columns=cat_names, index=X_syn_raw.index)
    else:
        encoder.fit(np.array([["__NONE__"]]))

    X_real = pd.concat([X_real_cont, X_real_cat], axis=1)
    X_syn = pd.concat([X_syn_cont, X_syn_cat], axis=1)

    meta = Meta(
        feature_columns=X_real.columns.tolist(),
        continuous=cont,
        categorical=cat,
        target=target,
        task_type=task_type,
        id_column=id_col,
        time_column=time_col,
        window_column=win_col,
        scaler=scaler,
        encoder=encoder,
    )

   
    return X_real, X_syn, meta
