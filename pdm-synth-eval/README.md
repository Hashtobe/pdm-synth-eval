# PdM Synth Eval (Prototyp)

Prototypische Implementierung eines **Evaluationsframeworks für synthetisch erzeugte
Predictive-Maintenance-Daten**. Begleitcode zur Bachelorarbeit
*„Evaluationsframework für synthetisch erzeugte Predictive-Maintenance-Daten"*
(HAW Hamburg, Department Informatik).

Das Framework bewertet einen synthetischen Datensatz gegen seinen realen Referenz-
datensatz entlang von fünf Qualitätsdimensionen und aggregiert die Ergebnisse zu
einem gewichteten Gesamtscore in `[0, 1]`, wobei 1 die bestmögliche Bewertung ist.

> **Hinweis zum Charakter der Implementierung**
> Der Prototyp dient dem Nachweis, dass sich die Bewertungslogik operationalisieren
> lässt. Er ist **keine Benchmark-Suite**. Je Modul ist eine exemplarische Auswahl an
> Metriken umgesetzt; die Grenzen sind unten unter *Bekannte Grenzen* dokumentiert.

---

## Inhalt

- [Voraussetzungen](#voraussetzungen)
- [Installation](#installation)
- [Schnellstart](#schnellstart)
- [CLI-Optionen](#cli-optionen)
- [Stichprobenziehung: `--sample_mode`](#stichprobenziehung---sample_mode)
- [Schema-Datei](#schema-datei)
- [Use-Case-Gewichte](#use-case-gewichte)
- [Ausgabe](#ausgabe)
- [Module und Metriken](#module-und-metriken)
- [GUI](#gui-streamlit)
- [Reproduzierbarkeit](#reproduzierbarkeit)
- [Bekannte Grenzen](#bekannte-grenzen)

---

## Voraussetzungen

- Python **≥ 3.10**
- Abhängigkeiten (werden bei der Installation mitinstalliert): `numpy`, `pandas`,
  `scipy`, `scikit-learn`, `pyyaml`, `matplotlib`
- Arbeitsspeicher: für den mitgelieferten Datensatz mit `--nrows 20000` genügen
  ca. 2 GB. Ohne `--nrows` siehe [Bekannte Grenzen](#bekannte-grenzen).

## Installation

Wichtig: Das Projektverzeichnis mit der `pyproject.toml` ist der **innere** Ordner
`pdm-synth-eval/pdm-synth-eval/`, nicht das Repository-Wurzelverzeichnis.

**Windows (PowerShell)**

```powershell
cd <Pfad-zum-Repo>\pdm-synth-eval\pdm-synth-eval
pip install -e .
```

**Linux / macOS**

```bash
cd <Pfad-zum-Repo>/pdm-synth-eval/pdm-synth-eval
pip install -e .
```

Optional mit GUI-Abhängigkeiten:

```bash
pip install -e ".[gui]"
```

## Schnellstart

Alle folgenden Befehle werden aus dem inneren Projektverzeichnis heraus ausgeführt,
weil die Standardpfade (`config/usecases.yaml`, `results/`) relativ dazu aufgelöst
werden.

**Windows (PowerShell) — als eine einzige Zeile eingeben:**

```powershell
python -m pdm_synth_eval.cli --real data/real.csv.csv --synthetic data/synthetic.csv.csv --schema data/schema.yaml --usecase anomaly --nrows 20000 --out results/results.json --out_md results/report.md --debug
```

**Linux / macOS:**

```bash
python -m pdm_synth_eval.cli \
  --real data/real.csv.csv \
  --synthetic data/synthetic.csv.csv \
  --schema data/schema.yaml \
  --usecase anomaly \
  --nrows 20000 \
  --out results/results.json \
  --out_md results/report.md \
  --debug
```

In PowerShell funktioniert `\` **nicht** als Zeilenumbruch. Entweder alles in eine
Zeile schreiben oder den Backtick `` ` `` als Fortsetzungszeichen verwenden.

Nach `pip install -e .` steht zusätzlich das Kommando `pdm-eval` zur Verfügung.
Der Aufruf über `python -m pdm_synth_eval.cli` ist gleichwertig und funktioniert
auch dann, wenn das Skriptverzeichnis von pip nicht in der `PATH`-Variable liegt.

**Ohne Installation** (z. B. wenn `pip install -e .` in einem synchronisierten
Ordner scheitert):

```powershell
$env:PYTHONPATH="src"
python src\pdm_synth_eval\cli.py --real data/real.csv.csv --synthetic data/synthetic.csv.csv --schema data/schema.yaml --usecase anomaly --nrows 20000 --out results/results.json --debug
```

## CLI-Optionen

| Option | Pflicht | Default | Bedeutung |
|---|---|---|---|
| `--real` | ja | – | Pfad zur CSV mit den realen Daten |
| `--synthetic` | ja | – | Pfad zur CSV mit den synthetischen Daten |
| `--schema` | ja | – | Pfad zur Schema-YAML (siehe unten) |
| `--usecase` | ja | – | Schlüssel aus `usecases.yaml`: `anomaly`, `rul` oder `data_sharing` |
| `--usecases_config` | nein | `config/usecases.yaml` | Datei mit den Gewichtungsprofilen |
| `--out` | nein | `results/results.json` | Zielpfad für das Ergebnis-JSON |
| `--out_md` | nein | – | Zielpfad für den Markdown-Report (wird nur geschrieben, wenn gesetzt) |
| `--nrows` | nein | – | Nur N Zeilen je Datensatz auswerten. Ohne Angabe: vollständige Datensätze |
| `--sample_mode` | nein | `random` | Wie `--nrows` gezogen wird: `random` oder `head` |
| `--seed` | nein | `42` | Zufallsseed für `--sample_mode random` |
| `--debug` | nein | aus | Ausführliches Logging inkl. Stacktrace bei Fehlern |

## Stichprobenziehung: `--sample_mode`

Diese Option entscheidet, **welche** N Zeilen ausgewertet werden, wenn `--nrows`
gesetzt ist. Sie ist methodisch relevant, nicht nur eine Performance-Einstellung.

**`random` (Standard)** zieht N Zeilen zufällig aus dem vollständigen Datensatz,
mit festem Seed. Beide Seiten werden dadurch auf vergleichbarer Grundlage gezogen.
**Das ist die Einstellung, die für jede inhaltliche Auswertung zu verwenden ist.**

**`head`** nimmt die ersten N Zeilen in Dateireihenfolge. Diese Einstellung
existiert nur, um frühere Läufe reproduzieren zu können.

> **Warnung zu `head`**
> Ist eine der beiden Dateien sortiert, ist der Ausschnitt nicht repräsentativ für
> seinen Gesamtdatensatz, und die beiden Seiten sind nicht vergleichbar. Beim
> mitgelieferten Brückendatensatz ist genau das der Fall: `real.csv.csv` ist nach
> `Bridge_id` sortiert, sodass die ersten 20.000 Zeilen den vollständigen
> Zeitreihen von nur rund 1.500 Bauwerken entsprechen, während dieselbe Anzahl
> Zeilen aus `synthetic.csv.csv` über rund 19.000 Bauwerke streut. Die gemessenen
> Abweichungen spiegeln dann überwiegend die Stichprobenziehung wider und nicht die
> Qualität der synthetischen Daten. Das Programm gibt bei `head` eine entsprechende
> Warnung aus.

## Schema-Datei

Die Schema-YAML beschreibt, wie die Spalten der CSV zu interpretieren sind.
`data/schema.yaml` passt zu den mitgelieferten Daten, `config/schema.example.yaml`
ist eine kommentierte Vorlage für eigene Datensätze.

```yaml
continuous_features:      # numerische Merkmale, werden z-standardisiert
  - sensor_mean
  - sensor_std

categorical_features:     # kategoriale Merkmale, werden one-hot kodiert
  - machine_type
  - regime

target: label             # optional, aber Voraussetzung für Modul 3 (Utility)
task_type: classification # classification | regression

id_column: asset_id       # optional, Sortierschlüssel
time_column: timestamp    # optional, Sortierschlüssel
window_column: window_id  # optional
```

Hinweise:

- Standardisierung und One-Hot-Kodierung werden **auf den realen Daten gefittet**
  und anschließend auf beide Seiten angewendet. Der reale Datensatz definiert also
  den Referenzraum.
- Sind `id_column` und `time_column` gesetzt, werden beide Datensätze danach
  sortiert, bevor die Metriken berechnet werden.
- Fehlt `target` oder `task_type`, liefert Modul 3 den Score `0.0` mit einem
  Fehlerhinweis in `details`.
- Kategorien, die nur in den synthetischen Daten vorkommen, werden vom Encoder
  ignoriert (`handle_unknown="ignore"`).

## Use-Case-Gewichte

`config/usecases.yaml` enthält die Gewichtungsprofile. Die Gewichte werden vor der
Aggregation auf die Summe 1 normiert, müssen sich also nicht exakt zu 1 addieren.

| Profil | Statistik | Zeitstruktur | Utility | Drift | Privacy |
|---|---|---|---|---|---|
| `anomaly` | 0,20 | 0,30 | 0,30 | 0,15 | 0,05 |
| `rul` | 0,15 | 0,25 | 0,30 | 0,25 | 0,05 |
| `data_sharing` | 0,25 | 0,15 | 0,10 | 0,10 | 0,40 |

Eigene Profile lassen sich ergänzen; jeder Block muss alle fünf Schlüssel
`statistical`, `temporal`, `utility`, `drift`, `privacy` enthalten.

## Ausgabe

`--out` schreibt ein JSON mit folgender Struktur:

```jsonc
{
  "total_score": 0.397,            // gewichtete Linearkombination der Modulscores
  "usecase_weights": { ... },      // die tatsächlich verwendeten Gewichte
  "modules": {
    "statistical": {
      "score": 0.644,              // ungewichtetes Mittel der Metrik-Scores
      "metrics": [
        { "name": "ks_mean_stat",
          "raw": 0.1025,           // Rohwert der Metrik
          "score": 0.8975,         // auf [0,1] normierter Wert
          "details": { ... } }     // u. a. Werte je Merkmal
      ]
    }
    // temporal, utility, drift, privacy analog
  },
  "schema": { ... },
  "run_config": {                  // Provenance des Laufs
    "n_rows_evaluated": 20000,
    "subsampled": true,
    "sample_mode": "random",
    "seed": 42
  }
}
```

`run_config` dokumentiert, auf welcher Datengrundlage das Ergebnis entstanden ist.
Beim Zitieren einzelner Zahlen ist dieser Block mit zu berücksichtigen.

`--out_md` schreibt zusätzlich einen kompakten Markdown-Report mit Gesamtscore,
Modulscores und Metrikdetails.

## Module und Metriken

Der Score eines Moduls ist das **ungewichtete arithmetische Mittel** der Scores
seiner Metriken. Der Gesamtscore ist die mit den Use-Case-Gewichten gebildete
Linearkombination der fünf Modulscores.

| Modul | Metrik | Rohwert | Normierung auf `[0,1]` |
|---|---|---|---|
| 1 Statistik | `ks_mean_stat` | mittlere KS-Statistik über alle Spalten | `1 − raw` |
| 1 Statistik | `wasserstein_mean` | mittlere 1-Wasserstein-Distanz | `1/(1 + 1,0·raw)` |
| 1 Statistik | `corr_frobenius` | Frobenius-Norm der Differenz der Korrelationsmatrizen | `1/(1 + 0,5·raw)` |
| 1 Statistik | `mmd_rbf` | MMD mit RBF-Kernel, Median-Heuristik, Teilstichprobe n ≤ 2000 | `1/(1 + 5,0·raw)` |
| 2 Zeitstruktur | `acf_l2` | mittlere L2-Distanz der ACF-Vektoren über 40 Lags | `1/(1 + 0,5·raw)` |
| 2 Zeitstruktur | `fft_mag_l2` | mittlere L2-Distanz der Betragsspektren über 128 Frequenzen | `1/(1 + 0,05·raw)` |
| 3 Utility | `baseline_real` | RandomForest, Train real / Test real (70/30) | identisch übernommen |
| 3 Utility | `tstr` | RandomForest, Train synthetic / Test real | identisch übernommen |
| 3 Utility | `trts` | RandomForest, Train real / Test synthetic | identisch übernommen |
| 4 Drift | `windowed_mean_mse` | MSE zwischen den Mittelwerten von 10 aufeinanderfolgenden Fenstern | `1/(1 + 5,0·raw)` |
| 5 Privacy | `dcr_mean` | mittlere Distanz zum nächstgelegenen realen Datensatz, n ≤ 5000 | `raw/(1 + raw)` |
| 5 Privacy | `disc_auc` | ROC-AUC eines RandomForest real-vs-synthetic, n ≤ 5000 | `1 − (max(AUC, 1−AUC) − 0,5)/0,5` |

Kennzahl der Utility-Metriken ist bei binären Zielvariablen der ROC-AUC, sonst der
makro-gemittelte F1-Score. Bei Regression wird `r²` auf `[0,1]` abgebildet.

Richtung der Normierung: Bei `dcr_mean` bedeutet ein **größerer** Rohwert einen
besseren Score, weil ein größerer Abstand zum nächsten realen Datensatz ein
geringeres Rückführbarkeitsrisiko bedeutet. Bei allen übrigen Distanzmetriken
bedeutet ein größerer Rohwert einen schlechteren Score.

## GUI (Streamlit)

```bash
streamlit run app/streamlit_app.py
```

Die Oberfläche nimmt reale CSV, synthetische CSV und Schema-YAML als Upload
entgegen, erlaubt das Einstellen der fünf Gewichte per Schieberegler und bietet das
Ergebnis als JSON zum Download an. Sie führt **keine** Teilstichprobenziehung durch
und wertet immer die vollständigen hochgeladenen Dateien aus.

## Reproduzierbarkeit

- Alle stochastischen Komponenten sind auf `random_state=42` festgelegt:
  Teilstichproben für MMD, DCR und Diskriminator, der Train-Test-Split der
  Utility-Baseline sowie sämtliche RandomForest-Modelle.
- Mit identischen Eingabedateien, identischem Schema, identischem `--usecase` und
  identischen Stichprobenparametern ist ein Lauf bitgenau wiederholbar.
- Wird `--nrows` mit `--sample_mode random` verwendet, bestimmt `--seed`, welche
  Zeilen gezogen werden. Ein geänderter Seed verändert die Ergebniszahlen.

## Bekannte Grenzen

- **Teilmetriken je Modul.** Modul 2 setzt ACF und FFT um; DTW, Kreuzkorrelation
  und Peak-Metriken sind konzeptionell vorgesehen. Modul 4 setzt ausschließlich die
  fensterbasierte Mittelwertabweichung um. Modul 5 setzt DCR und Diskriminator-AUC
  um; Membership- und Attribute-Inference sind nicht implementiert.
- **Zeitliche Metriken auf tabellarischen Daten.** ACF, FFT und die fensterbasierte
  Driftmessung werden spaltenweise über die Zeilenreihenfolge berechnet. Erzeugt
  das generative Modell keine belastbare Zeilenordnung, sind die Ergebnisse dieser
  Module als Funktionsnachweis der Bewertungslogik zu lesen und nicht als
  Qualitätsaussage.
- **Skalenabhängigkeit von `fft_mag_l2`.** Der Gleichanteil des Betragsspektrums
  ist proportional zu Merkmalsmittelwert und Sequenzlänge. Der Rohwert wächst
  dadurch mit der Zeilenzahl; der Faktor `α = 0,05` ist auf eine Größenordnung von
  etwa 20.000 Zeilen abgestimmt.
- **Baseline im Utility-Modulscore.** `baseline_real` hängt nicht von den
  synthetischen Daten ab, geht aber gleichgewichtet in den Modulscore ein. Der
  Modulscore besitzt dadurch eine Untergrenze von `baseline/3`. Für eine
  konservative Betrachtung sind `tstr` und `trts` getrennt auszuwerten.
- **Speicherbedarf ohne `--nrows`.** Modul 3 trainiert drei RandomForests mit je
  300 unbeschränkt tiefen Bäumen. Auf Datensätzen in der Größenordnung von einer
  Million Zeilen ist der Speicherbedarf eines einzelnen Waldes zweistellig in GB.
  Für solche Datenmengen ist `--nrows` mit `--sample_mode random` zu verwenden.
- **Keine formalen Datenschutzgarantien.** Die Privacy-Metriken sind empirische
  Indikatoren und ersetzen keine Differential-Privacy-Analyse.

## Lizenz

MIT, siehe `LICENSE`.
