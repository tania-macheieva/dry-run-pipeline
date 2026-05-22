# Data Project — Variant 13 (Reproducibility Module)

## Description

This project implements a reproducible classification pipeline with built-in support for a **dry-run mode** (Variant 13).

**Variant 13 Logic:** When `dry_run: true` is set in the configuration file (or the `--dry-run` flag is passed via CLI), the pipeline only performs data loading and generates a preliminary report, skipping the model training stage entirely.

---

## Project Structure

```

variant13_project/
├── data/
│   ├── raw/            ← input file: variant13.csv
│   └── processed/
├── artifacts/
│   └── run_/
│       ├── models/        ← model.joblib
│       ├── metrics/       ← metrics.json
│       ├── predictions/   ← predictions.csv
│       └── reports/       ← report.md / dry_run_report.md
├── logs/              ← run_.log
├── src/
│   ├── **init**.py
│   ├── config.py
│   ├── logger.py
│   ├── io.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── pipeline.py
├── configs/
│   └── config.yaml
├── requirements.txt
├── Makefile
└── run.py

```

---

## Installation

Set up a virtual environment and install the required dependencies:

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

```

---

## Usage

### Full Mode (Training + Evaluation)

To run the complete pipeline including model training and evaluation:

```bash
python run.py --config configs/config.yaml

```

### Dry-Run Mode (Data Loading + Reporting Only)

To run the pipeline without training the model, you can use one of the following options:

```bash
# Option 1: Via CLI flag
python run.py --config configs/config.yaml --dry-run

# Option 2: Via Configuration (set dry_run: true in configs/config.yaml)
python run.py --config configs/config.yaml

```

### Automation via Makefile

You can also use the shortcut commands provided in the `Makefile`:

```bash
make run          # Run the full pipeline
make dry-run      # Run in dry-run mode
make clean        # Clean up generated artifacts and logs

```

---

## Input Data Specification

The input file `data/raw/variant13.csv` must contain the following columns:

- `age` (numerical)
- `hours` (numerical)
- `absences` (numerical)
- `group` (categorical)
- `city` (categorical)
- `passed` (target variable: 0 or 1)

---

## Output Artifacts

After execution, the following outputs are generated based on the chosen mode:

- `logs/run_<id>.log` — Complete execution log.
- `artifacts/run_<id>/models/model.joblib` — Saved trained model object.
- `artifacts/run_<id>/metrics/metrics.json` — Model performance evaluation metrics.
- `artifacts/run_<id>/predictions/predictions.csv` — Model predictions on the dataset.
- `artifacts/run_<id>/reports/report.md` — Execution report (generated in Full Mode).
- `artifacts/run_<id>/reports/dry_run_report.md` — Preliminary report (generated in Dry-Run Mode).
- `artifacts/run_<id>/reports/config_snapshot.yaml` — A backup snapshot of the configuration used for the run.

```

```
