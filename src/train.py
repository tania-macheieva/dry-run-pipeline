from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def build_model(task: str, name: str, params: dict):
    if task == "classification":
        if name == "logreg":
            return LogisticRegression(
                max_iter=params.get("max_iter", 200),
                random_state=params.get("seed", 42)
            )
        if name == "rf":
            return RandomForestClassifier(
                n_estimators=params.get("n_estimators", 200),
                max_depth=params.get("max_depth", None),
                random_state=params.get("seed", 42),
                n_jobs=-1
            )
    raise ValueError(f"Unknown task/model: task={task}, name={name}")
