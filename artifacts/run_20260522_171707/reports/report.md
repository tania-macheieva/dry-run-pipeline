# Report: run_20260522_171707

## Configuration
- Input: data/raw/variant13.csv
- Task: classification
- Target: passed
- Num cols: ['age', 'hours', 'absences']
- Cat cols: ['group', 'city']
- Model: logreg
- Seed: 42
- Test size: 0.2
- Dry-run: False

## Data
- Shape (after dedup): (300, 6)
- Target distribution: {1: 202, 0: 98}
- Train / Test: 240 / 60

## Metrics
- accuracy: 0.6333
- precision: 0.6552
- recall: 0.9500
- f1: 0.7755
- roc_auc: 0.5125

## Artifacts
- Model: artifacts\run_20260522_171707\models\model.joblib
- Metrics: artifacts\run_20260522_171707\metrics\metrics.json
- Predictions: artifacts\run_20260522_171707\predictions\predictions.csv
- Log: logs\run_20260522_171707.log