import json
import platform
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SKPipeline

from .config import Config
from .logger import setup_logger
from .io import ensure_dirs, load_csv, save_csv
from .preprocess import build_preprocessor
from .train import build_model
from .evaluate import evaluate


def run_pipeline(config_path: str):
    cfg = Config.load(config_path)

    seed = int(cfg.get("project", "seed", default=42))
    np.random.seed(seed)

    run_id_mode = cfg.get("project", "run_id_mode", default="timestamp")
    run_id = cfg.get("project", "run_id", default="run_local")
    if run_id_mode == "timestamp":
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    dry_run: bool = bool(cfg.get("dry_run", default=False))

    artifacts_dir = cfg.get("output", "artifacts_dir", default="artifacts")
    logs_dir = cfg.get("output", "logs_dir", default="logs")

    run_dir = Path(artifacts_dir) / f"run_{run_id}"
    ensure_dirs(
        str(run_dir / "models"),
        str(run_dir / "predictions"),
        str(run_dir / "metrics"),
        str(run_dir / "reports"),
        logs_dir,
    )

    logger, log_file = setup_logger(logs_dir, run_id)
    logger.info(f"START pipeline | run_id={run_id} | dry_run={dry_run}")
    logger.info(f"Python: {platform.python_version()} | Platform: {platform.platform()}")
    logger.info(f"Config: {config_path} | Seed: {seed} | Log: {log_file}")

    input_csv = cfg.get("data", "input_csv")
    target = cfg.get("data", "target")
    num_cols = cfg.get("data", "num_cols", default=[])
    cat_cols = cfg.get("data", "cat_cols", default=[])
    test_size = float(cfg.get("data", "test_size", default=0.2))

    task = cfg.get("model", "task")
    model_name = cfg.get("model", "name")
    params = cfg.get("model", "params", default={})
    params["seed"] = seed

    df = load_csv(input_csv)
    logger.info(f"Loaded data: shape={df.shape}, columns={list(df.columns)}")
    df = df.drop_duplicates().copy()
    logger.info(f"After dedup: shape={df.shape}")

    needed = set([target] + list(num_cols) + list(cat_cols))
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    class_dist = df[target].value_counts().to_dict()
    logger.info(f"Target distribution: {class_dist}")
    logger.info(f"Missing values per column: {df.isnull().sum().to_dict()}")

    if dry_run:
        logger.info("DRY-RUN mode: skipping training and evaluation.")
        _save_dry_run_report(
            run_dir=run_dir,
            run_id=run_id,
            config_path=config_path,
            cfg=cfg,
            df=df,
            target=target,
            num_cols=num_cols,
            cat_cols=cat_cols,
            class_dist=class_dist,
            task=task,
            model_name=model_name,
            params=params,
            logger=logger,
        )
        logger.info(f"DRY-RUN COMPLETE | artifacts: {run_dir}")
        return

    X = df[list(num_cols) + list(cat_cols)].copy()
    y = df[target].copy()

    strat = y if task == "classification" and y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strat
    )
    logger.info(f"Split: train={len(X_train)}, test={len(X_test)} | test_size={test_size}")

    pre = build_preprocessor(num_cols, cat_cols)
    model = build_model(task, model_name, params)

    pipe = SKPipeline([
        ("preprocess", pre),
        ("model", model),
    ])

    pipe.fit(X_train, y_train)
    logger.info("Model trained successfully.")

    y_pred = pipe.predict(X_test)
    y_proba = None
    if task == "classification" and hasattr(pipe.named_steps["model"], "predict_proba"):
        y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = evaluate(task, y_test, y_pred, y_proba)
    logger.info(f"Metrics: {metrics}")

    model_path = run_dir / "models" / "model.joblib"
    joblib.dump(pipe, model_path)
    logger.info(f"Model saved: {model_path}")

    metrics_path = run_dir / "metrics" / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    pred_df = X_test.copy()
    pred_df["y_true"] = y_test.values
    pred_df["y_pred"] = y_pred
    if y_proba is not None:
        pred_df["y_proba"] = y_proba
    save_csv(pred_df, str(run_dir / "predictions" / "predictions.csv"))

    report = [
        f"# Report: run_{run_id}",
        f"",
        f"## Configuration",
        f"- Input: {input_csv}",
        f"- Task: {task}",
        f"- Target: {target}",
        f"- Num cols: {num_cols}",
        f"- Cat cols: {cat_cols}",
        f"- Model: {model_name}",
        f"- Seed: {seed}",
        f"- Test size: {test_size}",
        f"- Dry-run: {dry_run}",
        f"",
        f"## Data",
        f"- Shape (after dedup): {df.shape}",
        f"- Target distribution: {class_dist}",
        f"- Train / Test: {len(X_train)} / {len(X_test)}",
        f"",
        f"## Metrics",
    ]
    for k, v in metrics.items():
        report.append(f"- {k}: {v:.4f}" if v is not None else f"- {k}: N/A")
    report += [
        f"",
        f"## Artifacts",
        f"- Model: {model_path}",
        f"- Metrics: {metrics_path}",
        f"- Predictions: {run_dir / 'predictions' / 'predictions.csv'}",
        f"- Log: {log_file}",
    ]

    (run_dir / "reports" / "report.md").write_text("\n".join(report), encoding="utf-8")
    (run_dir / "reports" / "config_snapshot.yaml").write_text(
        Path(config_path).read_text(encoding="utf-8"), encoding="utf-8"
    )

    logger.info(f"PIPELINE COMPLETE | artifacts: {run_dir}")


def _save_dry_run_report(
    run_dir, run_id, config_path, cfg, df, target,
    num_cols, cat_cols, class_dist, task, model_name, params, logger
):
    report = [
        f"# DRY-RUN Report: run_{run_id}",
        f"",
        f"> **Режим dry-run**: тренування та оцінка моделі не виконувались.",
        f"> Звіт містить лише результати завантаження та аналізу даних.",
        f"",
        f"## Configuration",
        f"- Config file: {config_path}",
        f"- Task: {task}",
        f"- Target column: {target}",
        f"- Num cols: {num_cols}",
        f"- Cat cols: {cat_cols}",
        f"- Model (planned): {model_name}",
        f"- Params (planned): {params}",
        f"",
        f"## Data Overview",
        f"- Shape: {df.shape}",
        f"- Columns: {list(df.columns)}",
        f"- Missing values: {df.isnull().sum().to_dict()}",
        f"- Target distribution: {class_dist}",
        f"",
        f"## Data Types",
    ]
    for col, dtype in df.dtypes.items():
        report.append(f"- {col}: {dtype}")

    report += [
        f"",
        f"## Numeric Summary",
    ]
    desc = df[list(num_cols)].describe().to_string()
    for line in desc.split("\n"):
        report.append(f"    {line}")

    report += [
        f"",
        f"## Next Steps (if dry_run=false)",
        f"- Preprocessing: StandardScaler + OneHotEncoder",
        f"- Model training: {model_name}",
        f"- Evaluation: accuracy, precision, recall, f1, roc_auc",
        f"- Artifacts: model.joblib, metrics.json, predictions.csv",
    ]

    (run_dir / "reports" / "dry_run_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    (run_dir / "reports" / "config_snapshot.yaml").write_text(
        Path(config_path).read_text(encoding="utf-8"), encoding="utf-8"
    )
    logger.info(f"Dry-run report saved to: {run_dir / 'reports' / 'dry_run_report.md'}")
