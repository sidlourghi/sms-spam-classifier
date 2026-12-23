"""Simplicity rules, fixed before any validation score was seen."""

CV_AP_SLACK = 0.01
MESSAGE_SLACK = 2
PR_AUC_SLACK = 0.01

_REPRESENTATION_RANK = {"word": 0, "char": 1, "both": 2}
_MODEL_RANK = {"naive_bayes": 0, "logistic_regression": 1, "linear_svm": 2}


def complexity(row: dict) -> tuple[int, int, int]:
    """Fewer feature blocks, then words before characters, then the simpler model."""
    blocks = (2 if row["representation"] == "both" else 1) + bool(row["features"])
    return blocks, _REPRESENTATION_RANK[row["representation"]], _MODEL_RANK[row["model"]]


def pick_cv_config(rows: list[dict]) -> dict:
    """Simplest setup of one model whose CV PR-AUC is close to that model's best."""
    best = max(row["ap_mean"] for row in rows)
    return min((r for r in rows if r["ap_mean"] >= best - CV_AP_SLACK), key=complexity)


def pick_final(rows: list[dict], message_slack: int = MESSAGE_SLACK) -> dict:
    """Simplest finalist close to the best on validation recall and PR-AUC."""
    best_tp = max(row["tp"] for row in rows)
    best_auc = max(row["pr_auc"] for row in rows)
    close = [
        row
        for row in rows
        if row["tp"] >= best_tp - message_slack and row["pr_auc"] >= best_auc - PR_AUC_SLACK
    ]
    # If no finalist is close on both, fall back to the best recall.
    return min(close, key=complexity) if close else max(rows, key=lambda r: (r["tp"], r["pr_auc"]))
