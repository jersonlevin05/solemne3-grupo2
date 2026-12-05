"""Reusable preparation and logistic-model pipeline for the Group 2 project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SEED = 2
TARGET = "y"
POSITIVE = "yes"
SUCCESS_RECALL = 0.70
NUMERIC = [
    "age",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
CATEGORICAL = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
    "pdays_group",
]
ENGINEERED = ["age_band", "financial_load", "previous_contacts_band"]
RAW_INPUTS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]


def load_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


def clean_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(keep="first").copy()


def stratified_sample(df: pd.DataFrame, fraction: float = 0.80, seed: int = SEED) -> pd.DataFrame:
    """Sample each target class at the same rate, then preserve source order."""
    return (
        df.groupby(TARGET, group_keys=False, sort=True)
        .sample(frac=fraction, random_state=seed)
        .sort_index()
        .copy()
    )


def split_stratified(
    df: pd.DataFrame, train_fraction: float, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Approximate stratification while keeping identical model inputs together."""
    groups = predictor_groups(df)
    summary = pd.DataFrame({"group": groups, "positive": df[TARGET].eq(POSITIVE).astype(int)}).groupby("group").positive.agg(["size", "sum"])
    # Stratify groups by size and class composition (negative, positive, mixed).
    summary["stratum"] = np.select([summary["sum"].eq(0), summary["sum"].eq(summary["size"])], ["no", "yes"], default="mixed")
    rng = np.random.RandomState(seed)
    selected = []
    for _, block in summary.groupby(["size", "stratum"], sort=True):
        ids = rng.permutation(block.index.to_numpy())
        selected.extend(ids[:round(len(ids) * (1 - train_fraction))].tolist())
    mask = groups.isin(selected)
    return df.loc[~mask].copy(), df.loc[mask].copy()


def predictor_groups(df: pd.DataFrame) -> pd.Series:
    """Group on the exact base-model representation, excluding target and future fields."""
    numeric, categorical = feature_columns(False)
    return pd.util.hash_pandas_object(engineer(df, False)[numeric + categorical], index=False)


def overlap_audit(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    a, b = predictor_groups(left), predictor_groups(right)
    return {"shared_groups": int(len(set(a) & set(b))),
            "right_rows_matching_left": int(b.isin(a).sum())}


def engineer(df: pd.DataFrame, include_ai_features: bool) -> pd.DataFrame:
    """Use only attributes available when planning a call; duration/campaign are excluded."""
    out = df.copy()
    out["pdays_group"] = np.select(
        [
            out["pdays"].eq(999),
            out["pdays"].le(30),
            out["pdays"].le(180),
        ],
        ["never", "0-30 days", "31-180 days"],
        default="181+ days",
    )
    out = out.drop(columns=["duration", "campaign", "pdays"], errors="ignore")
    if include_ai_features:
        out["age_band"] = pd.cut(
            df["age"],
            bins=[0, 25, 40, 60, np.inf],
            labels=["17-25", "26-40", "41-60", "61+"],
            include_lowest=True,
        ).astype(str)
        housing = df["housing"].astype(str).str.lower()
        loan = df["loan"].astype(str).str.lower()
        out["financial_load"] = np.select(
            [
                housing.eq("unknown") | loan.eq("unknown"),
                housing.eq("yes") & loan.eq("yes"),
                housing.eq("yes") & loan.ne("yes"),
                housing.ne("yes") & loan.eq("yes"),
            ],
            ["unknown", "both loans", "housing only", "personal only"],
            default="no known loan",
        )
        out["previous_contacts_band"] = np.select(
            [df["previous"].eq(0), df["previous"].le(2)],
            ["0", "1-2"],
            default="3+",
        )
    return out


def feature_columns(include_ai_features: bool) -> tuple[list[str], list[str]]:
    categorical = CATEGORICAL + (ENGINEERED if include_ai_features else [])
    return NUMERIC.copy(), categorical


def fit_preprocessor(
    train_df: pd.DataFrame, include_ai_features: bool
) -> dict[str, Any]:
    x = engineer(train_df, include_ai_features)
    numeric, categorical = feature_columns(include_ai_features)
    means = x[numeric].astype(float).mean()
    scales = x[numeric].astype(float).std(ddof=0).replace(0, 1.0)
    categorical_frame = x[categorical].astype(str)
    dummies = pd.get_dummies(categorical_frame, prefix=categorical, dtype=float)
    return {
        "include_ai_features": include_ai_features,
        "numeric": numeric,
        "categorical": categorical,
        "means": means.to_dict(),
        "scales": scales.to_dict(),
        "dummy_columns": list(dummies.columns),
        "feature_names": numeric + list(dummies.columns),
    }


def transform(df: pd.DataFrame, preprocessor: dict[str, Any]) -> np.ndarray:
    x = engineer(df, bool(preprocessor["include_ai_features"]))
    numeric = preprocessor["numeric"]
    categorical = preprocessor["categorical"]
    numeric_frame = x[numeric].astype(float)
    means = pd.Series(preprocessor["means"])
    scales = pd.Series(preprocessor["scales"])
    numeric_array = ((numeric_frame - means) / scales).to_numpy(dtype=float)
    dummy_frame = pd.get_dummies(x[categorical].astype(str), prefix=categorical, dtype=float)
    dummy_frame = dummy_frame.reindex(columns=preprocessor["dummy_columns"], fill_value=0.0)
    return np.column_stack([numeric_array, dummy_frame.to_numpy(dtype=float)])


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -35, 35)
    return 1.0 / (1.0 + np.exp(-values))


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    regularization: float,
    positive_weight_factor: float = 1.0,
    max_iter: int = 100,
) -> tuple[np.ndarray, int]:
    """Balanced, L2-regularized logistic regression solved by Newton iterations."""
    n, p = x.shape
    design = np.column_stack([np.ones(n), x])
    positive = max(int(y.sum()), 1)
    negative = max(n - positive, 1)
    class_weights = np.where(
        y == 1,
        n / (2.0 * positive) * positive_weight_factor,
        n / (2.0 * negative),
    )
    class_weights = class_weights / class_weights.mean()
    beta = np.zeros(p + 1, dtype=float)
    penalty = np.eye(p + 1, dtype=float) * regularization
    penalty[0, 0] = 0.0
    for iteration in range(1, max_iter + 1):
        probability = _sigmoid(design @ beta)
        grad = (design.T @ (class_weights * (probability - y))) / n + penalty @ beta
        curvature = class_weights * probability * (1.0 - probability)
        hessian = (design.T * curvature) @ design / n + penalty
        hessian.flat[:: p + 2] += 1e-8
        step = np.linalg.solve(hessian, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-6:
            return beta, iteration
    return beta, max_iter


def scores(x: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return _sigmoid(np.column_stack([np.ones(len(x)), x]) @ beta)


def binary_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (probability >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision_yes = tp / (tp + fp) if tp + fp else 0.0
    recall_yes = tp / (tp + fn) if tp + fn else 0.0
    f1_yes = 2 * precision_yes * recall_yes / (precision_yes + recall_yes) if precision_yes + recall_yes else 0.0
    precision_no = tn / (tn + fn) if tn + fn else 0.0
    recall_no = tn / (tn + fp) if tn + fp else 0.0
    f1_no = 2 * precision_no * recall_no / (precision_no + recall_no) if precision_no + recall_no else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
    return {
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy,
        "precision_yes": precision_yes,
        "recall_yes": recall_yes,
        "f1_yes": f1_yes,
        "precision_no": precision_no,
        "recall_no": recall_no,
        "f1_no": f1_no,
        "balanced_accuracy": (recall_yes + recall_no) / 2.0,
    }


def _select_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, dict[str, Any]]:
    candidates = np.arange(0.05, 0.951, 0.01)
    options = [binary_metrics(y, probability, float(t)) for t in candidates]
    eligible = [m for m in options if m["recall_yes"] >= SUCCESS_RECALL]
    if eligible:
        # Respect the group's priority: among thresholds meeting the recall goal,
        # prefer the one that avoids the most unnecessary contacts.
        chosen = max(eligible, key=lambda m: (m["precision_yes"], m["f1_yes"], m["threshold"]))
    else:
        chosen = max(options, key=lambda m: (m["recall_yes"], m["precision_yes"], m["threshold"]))
    return chosen["threshold"], chosen


def _fit_prepared(
    fit_df: pd.DataFrame,
    include_ai_features: bool,
    regularization: float,
    positive_weight_factor: float,
) -> tuple[dict[str, Any], np.ndarray, int]:
    preprocessor = fit_preprocessor(fit_df, include_ai_features)
    x = transform(fit_df, preprocessor)
    y = fit_df[TARGET].eq(POSITIVE).to_numpy(dtype=int)
    beta, iterations = fit_logistic(x, y, regularization, positive_weight_factor)
    return preprocessor, beta, iterations


def train_variant(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    include_ai_features: bool,
    regularization_values: tuple[float, ...] = (0.01, 0.1, 1.0),
    positive_weight_values: tuple[float, ...] = (1.0, 1.5, 2.0),
) -> dict[str, Any]:
    fit_df, validation_df = split_stratified(train_df, 0.80, SEED)
    y_validation = validation_df[TARGET].eq(POSITIVE).to_numpy(dtype=int)
    candidates: list[dict[str, Any]] = []
    for regularization in regularization_values:
        for positive_weight_factor in positive_weight_values:
            prep, beta, iterations = _fit_prepared(
                fit_df, include_ai_features, regularization, positive_weight_factor
            )
            p_validation = scores(transform(validation_df, prep), beta)
            threshold, validation_metrics = _select_threshold(y_validation, p_validation)
            candidates.append(
                {
                    "regularization": regularization,
                    "positive_weight_factor": positive_weight_factor,
                    "threshold": threshold,
                    "validation_metrics": validation_metrics,
                    "validation_f1": validation_metrics["f1_yes"],
                    "validation_precision": validation_metrics["precision_yes"],
                    "validation_recall": validation_metrics["recall_yes"],
                    "validation_iterations": iterations,
                }
            )
    eligible = [c for c in candidates if c["validation_recall"] >= SUCCESS_RECALL]
    if eligible:
        selected = max(
            eligible,
            key=lambda c: (
                c["validation_precision"],
                c["validation_f1"],
                c["validation_recall"],
                c["regularization"],
                c["positive_weight_factor"],
            ),
        )
    else:
        selected = max(candidates, key=lambda c: (c["validation_recall"], c["validation_precision"]))

    prep, beta, iterations = _fit_prepared(
        train_df,
        include_ai_features,
        selected["regularization"],
        selected["positive_weight_factor"],
    )
    y_test = test_df[TARGET].eq(POSITIVE).to_numpy(dtype=int)
    p_test = scores(transform(test_df, prep), beta)
    test_metrics = binary_metrics(y_test, p_test, selected["threshold"])
    model = {
        "model_name": "logistic_with_engineered_features" if include_ai_features else "logistic_base",
        "include_ai_features": include_ai_features,
        "preprocessor": prep,
        "coefficients": beta.tolist(),
        "regularization": float(selected["regularization"]),
        "positive_weight_factor": float(selected["positive_weight_factor"]),
        "threshold": float(selected["threshold"]),
        "selected_validation_metrics": selected["validation_metrics"],
        "training_iterations": int(iterations),
        "validation_grid": candidates,
        "test_metrics": test_metrics,
    }
    return {"model": model, "test_probability": p_test, "test_y": y_test}


def evaluate_baseline(test_df: pd.DataFrame) -> dict[str, Any]:
    y = test_df[TARGET].eq(POSITIVE).to_numpy(dtype=int)
    return binary_metrics(y, np.zeros(len(y), dtype=float), 0.5)


def save_model(model: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(model, indent=2), encoding="utf-8")


def load_model(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict_record(record: pd.DataFrame, model: dict[str, Any]) -> dict[str, Any]:
    if len(record) != 1:
        raise ValueError("Se requiere exactamente un registro.")
    missing = [column for column in RAW_INPUTS if column not in record.columns]
    if missing:
        raise ValueError("Faltan campos obligatorios: " + ", ".join(missing))
    row = record[RAW_INPUTS].copy()
    prep = model["preprocessor"]
    probability = float(scores(transform(row, prep), np.asarray(model["coefficients"]))[0])
    predicted = "yes" if probability >= float(model["threshold"]) else "no"
    return {
        "class": predicted,
        "score_yes": probability,
        "threshold": float(model["threshold"]),
    }


def train_project(data_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = load_data(data_path)
    clean = clean_exact_duplicates(raw)
    sample_before_dedup = stratified_sample(raw, 0.80, SEED)
    sample_duplicates = int(sample_before_dedup.duplicated().sum())
    sample = clean_exact_duplicates(sample_before_dedup)
    sample_path = output_dir / "data" / "muestra_grupo2.csv"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(sample_path, index=False, sep=";")
    train_df, test_df = split_stratified(sample, 0.70, SEED)

    assert overlap_audit(train_df, test_df)["shared_groups"] == 0
    assert overlap_audit(*split_stratified(train_df, 0.80, SEED))["shared_groups"] == 0
    baseline = evaluate_baseline(test_df)
    base_result = train_variant(train_df, test_df, include_ai_features=False)
    engineered_result = train_variant(train_df, test_df, include_ai_features=True)
    selection_candidates = [base_result["model"], engineered_result["model"]]
    eligible = [
        model
        for model in selection_candidates
        if model["selected_validation_metrics"]["recall_yes"] >= SUCCESS_RECALL
    ]
    if eligible:
        chosen = max(
            eligible,
            key=lambda model: (
                model["selected_validation_metrics"]["precision_yes"],
                model["selected_validation_metrics"]["f1_yes"],
            ),
        )
    else:
        chosen = max(
            selection_candidates,
            key=lambda model: (
                model["selected_validation_metrics"]["recall_yes"],
                model["selected_validation_metrics"]["precision_yes"],
                model["selected_validation_metrics"]["f1_yes"],
            ),
        )
    model_path = output_dir / "model.json"
    save_model(chosen, model_path)

    target_counts_full = raw[TARGET].value_counts().to_dict()
    target_counts_clean = clean[TARGET].value_counts().to_dict()
    target_counts_sample = sample[TARGET].value_counts().to_dict()
    split = {
        "raw_records": len(raw),
        "exact_duplicates": int(raw.duplicated().sum()),
        "unique_records": len(clean),
        "sample_records_before_dedup": len(sample_before_dedup),
        "sample_duplicates_removed": sample_duplicates,
        "sample_records": len(sample),
        "train_records": len(train_df),
        "test_records": len(test_df),
        "target_counts_full": target_counts_full,
        "target_counts_clean": target_counts_clean,
        "target_counts_sample": target_counts_sample,
        "target_pct_full": (raw[TARGET].value_counts(normalize=True) * 100).round(4).to_dict(),
        "target_pct_sample": (sample[TARGET].value_counts(normalize=True) * 100).round(4).to_dict(),
        "sample_fraction_before_dedup": len(sample_before_dedup) / len(raw),
        "sample_fraction_after_dedup_vs_unique": len(sample) / len(clean),
        "sample_seed": SEED,
        "train_target_counts": train_df[TARGET].value_counts().to_dict(),
        "test_target_counts": test_df[TARGET].value_counts().to_dict(),
        "predictor_overlap_train_test": overlap_audit(train_df, test_df),
        "predictor_overlap_fit_validation": overlap_audit(*split_stratified(train_df, 0.80, SEED)),
        "split_seed": SEED,
    }
    result = {
        "split": split,
        "success_recall_threshold": SUCCESS_RECALL,
        "baseline": baseline,
        "base_model": base_result["model"]["test_metrics"],
        "engineered_model": engineered_result["model"]["test_metrics"],
        "selected_model_name": chosen["model_name"],
        "selected_model": chosen["test_metrics"],
        "base_model_regularization": base_result["model"]["regularization"],
        "engineered_model_regularization": engineered_result["model"]["regularization"],
        "base_model_positive_weight_factor": base_result["model"]["positive_weight_factor"],
        "engineered_model_positive_weight_factor": engineered_result["model"]["positive_weight_factor"],
        "base_threshold": base_result["model"]["threshold"],
        "engineered_threshold": engineered_result["model"]["threshold"],
        "base_validation_grid": base_result["model"]["validation_grid"],
        "engineered_validation_grid": engineered_result["model"]["validation_grid"],
        "target_rate_by_contact": (pd.crosstab(sample["contact"], sample[TARGET], normalize="index") * 100).round(4).to_dict(),
        "target_rate_by_poutcome": (pd.crosstab(sample["poutcome"], sample[TARGET], normalize="index") * 100).round(4).to_dict(),
        "model_path": "model.json",
        "sample_path": "data/muestra_grupo2.csv",
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (output_dir / "model.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    outputs = train_project(project_dir / "data" / "bank-additional-full.csv", project_dir)
    print(json.dumps({
        "modelo_elegido": outputs["selected_model_name"],
        "muestra": outputs["split"]["sample_records"],
        "prueba": outputs["split"]["test_records"],
        "recall_si": outputs["selected_model"]["recall_yes"],
        "precision_si": outputs["selected_model"]["precision_yes"],
    }, indent=2))

