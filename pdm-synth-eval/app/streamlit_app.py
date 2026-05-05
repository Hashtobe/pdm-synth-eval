import json

import pandas as pd
import streamlit as st
import yaml

from pdm_synth_eval.core.dataset import load_and_prepare
from pdm_synth_eval.core.framework import evaluate_framework

st.set_page_config(page_title="PdM Synth Eval", layout="wide")
st.title("Evaluationsframework für synthetische PdM-Daten")

st.sidebar.header("Input")
real_file = st.sidebar.file_uploader("Real CSV", type=["csv"])
syn_file = st.sidebar.file_uploader("Synthetic CSV", type=["csv"])
schema_file = st.sidebar.file_uploader("Schema YAML", type=["yaml", "yml"])

st.sidebar.header("Gewichte")
default_w = {
    "statistical": 0.20,
    "temporal": 0.30,
    "utility": 0.30,
    "drift": 0.15,
    "privacy": 0.05,
}
weights = {}
for k, v in default_w.items():
    weights[k] = st.sidebar.slider(k, 0.0, 1.0, float(v), 0.05)

normalize = st.sidebar.checkbox("Normalisieren (Summe=1)", value=True)
run = st.sidebar.button("Evaluate")

if run:
    if not (real_file and syn_file and schema_file):
        st.error("Bitte Real CSV, Synthetic CSV und Schema YAML hochladen.")
        st.stop()

    real_df = pd.read_csv(real_file)
    syn_df = pd.read_csv(syn_file)
    schema = yaml.safe_load(schema_file)

    X_real, X_syn, meta = load_and_prepare(real_df, syn_df, schema)

    w = {k: float(v) for k, v in weights.items()}
    if normalize:
        s = sum(w.values())
        if s <= 0:
            st.error("Summe der Gewichte muss > 0 sein.")
            st.stop()
        w = {k: v / s for k, v in w.items()}

    result = evaluate_framework(
        real=X_real,
        synthetic=X_syn,
        schema=schema,
        usecase_weights=w,
        meta=meta,
        raw_real_df=real_df,
        raw_syn_df=syn_df,
    )

    st.subheader("Scores")
    st.write({"total_score": result["total_score"]})

    score_row = {m: payload["score"] for m, payload in result["modules"].items()}
    score_row["total"] = result["total_score"]
    st.dataframe(pd.DataFrame([score_row]), use_container_width=True)

    st.subheader("Module Details")
    tabs = st.tabs(list(result["modules"].keys()))
    for tab, name in zip(tabs, result["modules"].keys()):
        with tab:
            st.json(result["modules"][name])

    st.subheader("Export")
    st.download_button(
        "Download results.json",
        data=json.dumps(result, indent=2).encode("utf-8"),
        file_name="results.json",
        mime="application/json",
    )
