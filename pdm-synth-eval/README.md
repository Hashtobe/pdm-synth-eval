# PdM Synth Eval (Prototyp)

Prototypische Implementierung eines **Evaluationsframeworks für synthetisch erzeugte Predictive-Maintenance-Daten**.

## Features
- 5 Module: **Statistik**, **Zeitstruktur**, **Utility**, **Drift**, **Privacy**
- Ergebnis als **JSON** + optionaler Markdown-Report
- **CLI** (reproduzierbar) und optionale **GUI** (Streamlit)

## Installation (lokal)
```bash
pip install -e .
```

Optional GUI:
```bash
pip install -e .[gui]
```

## Quickstart (CLI)
```bash
pdm-eval --real data/real.csv --synthetic data/synthetic.csv --schema config/schema.example.yaml --usecase anomaly --out results/results.json
```

## GUI (Streamlit)
```bash
streamlit run app/streamlit_app.py
```

## Hinweise
- Das Framework ist bewusst **prototypisch**. Es priorisiert Nachvollziehbarkeit und Reproduzierbarkeit.
- Utility setzt ein `target` im Schema voraus.
