"""Tabular baseline, per-unit metrics, cheat-floor checks, and LLM evaluation for Engine Health."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..core import code_provenance, write_json
from .dataset import (
    NCMAPSS_FLIGHT_VARS,
    NCMAPSS_SENSORS,
    format_reference_explanation,
    load_processed_windows,
)
from .reward import (
    ALL_COMPONENTS,
    WEAR_BANDS,
    WEAR_INDEX,
    component_set_f1,
    score_engine_explanation,
    wear_band_score,
)


def _featurize(rows: Sequence[dict[str, Any]], *, include_sensors: bool = True) -> Any:
    import numpy as np

    matrix = []
    for row in rows:
        vec = [float(row["flight_means"][name]) for name in NCMAPSS_FLIGHT_VARS]
        vec += [float(row["flight_stds"][name]) for name in NCMAPSS_FLIGHT_VARS]
        if include_sensors:
            vec += [float(row["sensor_zscores"][name]) for name in NCMAPSS_SENSORS]
            vec += [float(row["sensor_deltas"][name]) for name in NCMAPSS_SENSORS]
            vec += [float(row["sensor_residual_stds"][name]) for name in NCMAPSS_SENSORS]
        matrix.append(vec)
    return np.asarray(matrix, dtype=np.float64)


def _evaluate_predictions(
    rows: Sequence[dict[str, Any]],
    pred_components: Sequence[list[str]],
    pred_wear: Sequence[str],
) -> dict[str, Any]:
    f1s = []
    exact = 0
    wear_exact = 0
    wear_soft = []
    wear_mae = []
    for row, p_comp, p_wear in zip(rows, pred_components, pred_wear, strict=True):
        t_comp = list(row["components"])
        t_wear = str(row["wear_band"])
        f1s.append(component_set_f1(p_comp, t_comp))
        if p_comp == t_comp:
            exact += 1
        if p_wear == t_wear:
            wear_exact += 1
        wear_soft.append(wear_band_score(p_wear, t_wear))
        wear_mae.append(abs(WEAR_INDEX[p_wear] - WEAR_INDEX[t_wear]))

    n = len(rows)
    return {
        "windows": n,
        "component_sample_f1": round(sum(f1s) / n, 4),
        "component_exact_match": round(exact / n, 4),
        "wear_band_accuracy": round(wear_exact / n, 4),
        "wear_band_soft_score": round(sum(wear_soft) / n, 4),
        "wear_band_mae": round(sum(wear_mae) / n, 4),
    }


def _per_unit_metrics(
    rows: Sequence[dict[str, Any]],
    pred_components: Sequence[list[str]],
    pred_wear: Sequence[str],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[tuple[dict[str, Any], list[str], str]]] = defaultdict(list)
    for row, p_comp, p_wear in zip(rows, pred_components, pred_wear, strict=True):
        grouped[row["unit_key"]].append((row, p_comp, p_wear))
    return {
        unit_key: _evaluate_predictions(
            [item[0] for item in items],
            [item[1] for item in items],
            [item[2] for item in items],
        )
        for unit_key, items in sorted(grouped.items())
    }


def _fit_and_predict_tabular(
    train_rows: Sequence[dict[str, Any]],
    eval_splits: dict[str, Sequence[dict[str, Any]]],
    active_components: Sequence[str],
    *,
    include_sensors: bool,
    seed: int,
) -> dict[str, tuple[list[list[str]], list[str]]]:
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier

    x_train = _featurize(train_rows, include_sensors=include_sensors)
    comp_models: dict[str, Any] = {}
    for comp in active_components:
        y = np.array([1 if comp in row["components"] else 0 for row in train_rows], dtype=np.int64)
        if len(set(y.tolist())) < 2:
            comp_models[comp] = int(y[0])
        else:
            clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=seed)
            clf.fit(x_train, y)
            comp_models[comp] = clf

    y_wear_train = np.array([WEAR_INDEX[row["wear_band"]] for row in train_rows], dtype=np.int64)
    wear_clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=seed)
    wear_clf.fit(x_train, y_wear_train)

    outputs: dict[str, tuple[list[list[str]], list[str]]] = {}
    for split_name, rows in eval_splits.items():
        x_mat = _featurize(rows, include_sensors=include_sensors)
        comp_preds: dict[str, list[int]] = {}
        for comp, model in comp_models.items():
            if isinstance(model, int):
                comp_preds[comp] = [model] * len(x_mat)
            else:
                comp_preds[comp] = [int(v) for v in model.predict(x_mat)]
        predicted_sets = []
        for idx in range(len(x_mat)):
            active = [comp for comp in active_components if comp_preds[comp][idx] == 1]
            predicted_sets.append(active or ["healthy"])
        wear_preds = [WEAR_BANDS[int(v)] for v in wear_clf.predict(x_mat)]
        outputs[split_name] = (predicted_sets, wear_preds)
    return outputs


def t50_rule_metrics(
    rows: Sequence[dict[str, Any]], active_components: Sequence[str]
) -> dict[str, Any]:
    # Simple 1-feature T50 z-score heuristic floor (exposes when models barely beat T50 alone).
    p_comps, p_wears = [], []
    for row in rows:
        z = abs(float(row["sensor_zscores"].get("T50", 0.0)))
        if z < 3.0:
            p_comps.append(["healthy"])
            p_wears.append("nominal")
        else:
            p_comps.append(_turbine_prediction(active_components))
            p_wears.append("early" if z < 10.0 else ("moderate" if z < 24.0 else "severe"))
    return _evaluate_predictions(rows, p_comps, p_wears)


def _turbine_prediction(active_components: Sequence[str]) -> list[str]:
    """Keep the DS02 shortcut fixed when new fault types appear."""
    return [c for c in active_components if c in ("hpt", "lpt")] or list(active_components)


def constant_early_reward(row: dict[str, Any]) -> float:
    """Predict turbine faults with early wear, copying only observed readings."""
    prediction = dict(
        row, components=_turbine_prediction(row["active_components"]), wear_band="early"
    )
    return score_engine_explanation(row, format_reference_explanation(prediction))["reward"]


def run_tabular_baseline(
    processed_dir: Path,
    output_dir: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate sensor tabular model alongside per-unit breakdown and cheat/conditions-only floors."""
    summary = json.loads((processed_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    active_components = tuple(summary.get("active_components") or ALL_COMPONENTS)

    train_rows = load_processed_windows(processed_dir, "train")
    dev_rows = load_processed_windows(processed_dir, "dev")
    test_rows = load_processed_windows(processed_dir, "test")

    eval_splits = {"dev": dev_rows, "test": test_rows}
    sensor_preds = _fit_and_predict_tabular(
        train_rows, eval_splits, active_components, include_sensors=True, seed=seed
    )
    cond_only_preds = _fit_and_predict_tabular(
        train_rows, eval_splits, active_components, include_sensors=False, seed=seed
    )

    # Constant majority cheat floor (from train labels only).
    majority_combo = Counter(tuple(row["components"]) for row in train_rows).most_common(1)[0][0]
    majority_wear = Counter(row["wear_band"] for row in train_rows).most_common(1)[0][0]

    def floor_metrics(rows: Sequence[dict[str, Any]], comp: list[str], wear: str) -> dict[str, Any]:
        return _evaluate_predictions(rows, [comp] * len(rows), [wear] * len(rows))

    dev_comp, dev_wear = sensor_preds["dev"]
    test_comp, test_wear = sensor_preds["test"]
    cond_dev_comp, cond_dev_wear = cond_only_preds["dev"]
    cond_test_comp, cond_test_wear = cond_only_preds["test"]

    report = {
        "model": "HistGradientBoostingClassifier",
        "active_components": list(active_components),
        "feature_count": len(NCMAPSS_FLIGHT_VARS) * 2 + len(NCMAPSS_SENSORS) * 3,
        "train_windows": len(train_rows),
        "dev_windows": len(dev_rows),
        "test_windows": len(test_rows),
        "dev_metrics": _evaluate_predictions(dev_rows, dev_comp, dev_wear),
        "test_metrics": _evaluate_predictions(test_rows, test_comp, test_wear),
        "per_unit_dev": _per_unit_metrics(dev_rows, dev_comp, dev_wear),
        "per_unit_test": _per_unit_metrics(test_rows, test_comp, test_wear),
        "cheat_floors": {
            "constant_healthy_test": floor_metrics(test_rows, ["healthy"], "nominal"),
            "constant_majority_train_test": floor_metrics(
                test_rows, list(majority_combo), majority_wear
            ),
            "conditions_only_no_sensors_dev": _evaluate_predictions(
                dev_rows, cond_dev_comp, cond_dev_wear
            ),
            "conditions_only_no_sensors_test": _evaluate_predictions(
                test_rows, cond_test_comp, cond_test_wear
            ),
            "single_feature_t50_rule_dev": t50_rule_metrics(dev_rows, active_components),
            "single_feature_t50_rule_test": t50_rule_metrics(test_rows, active_components),
        },
        "dataset_limitations": summary.get("dataset_limitations", []),
        "provenance": code_provenance(Path(__file__)),
    }
    write_json(output_dir / "baseline_report.json", report)
    return report


def evaluate_llm_predictions(
    processed_dir: Path,
    predictions_jsonl: Path,
    output_dir: Path,
    *,
    split: str = "test",
) -> dict[str, Any]:
    """Score saved LLM completions ({'id', 'completion'}) on dev or test with per-unit breakdown."""
    windows = load_processed_windows(processed_dir, split)
    by_id = {row["id"]: row for row in windows}
    preds: dict[str, str] = {}
    for line in predictions_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        key = str(item["id"])
        if key in preds:
            raise ValueError(f"Duplicate prediction for {key}")
        preds[key] = str(item["completion"])

    if set(preds) != set(by_id):
        missing = sorted(set(by_id) - set(preds))
        raise ValueError(
            f"Predictions must cover every {split} window exactly once; missing {len(missing)}"
        )

    scored_rows = []
    by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in windows:
        grade = score_engine_explanation(row, preds[row["id"]])
        entry = {"id": row["id"], "unit_key": row["unit_key"], **grade}
        scored_rows.append(entry)
        by_unit[row["unit_key"]].append(entry)

    def agg(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        return {
            "windows": n,
            "mean_reward": round(sum(x["reward"] for x in items) / n, 4),
            "format_valid_rate": round(sum(x["format_valid"] for x in items) / n, 4),
            "faithfulness_rate": round(sum(x["faithfulness_score"] == 1.0 for x in items) / n, 4),
            "component_sample_f1": round(sum(x["component_f1"] for x in items) / n, 4),
            "component_exact_match": round(sum(x["exact_component_match"] for x in items) / n, 4),
            "wear_band_accuracy": round(sum(x["wear_score"] == 1.0 for x in items) / n, 4),
        }

    report = {
        "split": split,
        "predictions_jsonl": str(predictions_jsonl),
        "pooled": agg(scored_rows),
        "t50_rule": t50_rule_metrics(windows, windows[0]["active_components"]),
        "constant_early_reward": round(sum(map(constant_early_reward, windows)) / len(windows), 4),
        "evaluation_role": "primary development diagnostic"
        if split == "dev"
        else "flight-class shift diagnostic",
        "per_unit": {unit: agg(items) for unit, items in sorted(by_unit.items())},
        "provenance": code_provenance(Path(__file__)),
    }
    write_json(output_dir / f"llm_eval_{split}.json", report)
    return report
