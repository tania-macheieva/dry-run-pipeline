# DRY-RUN Report: run_20260422_192828

> **Режим dry-run**: тренування та оцінка моделі не виконувались.
> Звіт містить лише результати завантаження та аналізу даних.

## Configuration
- Config file: configs/_tmp_dry_run_config.yaml
- Task: classification
- Target column: passed
- Num cols: ['age', 'hours', 'absences']
- Cat cols: ['group', 'city']
- Model (planned): logreg
- Params (planned): {'max_depth': None, 'max_iter': 200, 'n_estimators': 200, 'seed': 42}

## Data Overview
- Shape: (300, 6)
- Columns: ['age', 'hours', 'absences', 'group', 'city', 'passed']
- Missing values: {'age': 0, 'hours': 0, 'absences': 0, 'group': 0, 'city': 0, 'passed': 0}
- Target distribution: {1: 202, 0: 98}

## Data Types
- age: int64
- hours: float64
- absences: int64
- group: str
- city: str
- passed: int64

## Numeric Summary
                  age       hours    absences
    count  300.000000  300.000000  300.000000
    mean    30.816667    5.629000    9.126667
    std      8.185336    2.599908    5.837598
    min     18.000000    1.000000    0.000000
    25%     24.000000    3.375000    4.000000
    50%     30.000000    5.550000    9.000000
    75%     38.000000    7.700000   14.000000
    max     44.000000   10.000000   19.000000

## Next Steps (if dry_run=false)
- Preprocessing: StandardScaler + OneHotEncoder
- Model training: logreg
- Evaluation: accuracy, precision, recall, f1, roc_auc
- Artifacts: model.joblib, metrics.json, predictions.csv