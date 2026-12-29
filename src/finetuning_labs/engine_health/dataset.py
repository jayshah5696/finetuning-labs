"""N-CMAPSS multi-component dataset builder with nonlinear regime residuals and zero shortcuts."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..core import code_provenance, digest, export_chat_jsonl, write_json
from .reward import ALL_COMPONENTS, FAULT_RELEVANT_SENSORS, score_engine_explanation

COMPONENTS = ALL_COMPONENTS
NCMAPSS_FLIGHT_VARS = ("alt", "Mach", "TRA", "T2")
NCMAPSS_SENSORS = (
    "T24",
    "T30",
    "T48",
    "T50",
    "P15",
    "P2",
    "P21",
    "P24",
    "Ps30",
    "P40",
    "P50",
    "Nf",
    "Nc",
    "Wf",
)
COMPONENT_THETA_MAP: dict[str, tuple[str, str]] = {
    "fan": ("fan_eff_mod", "fan_flow_mod"),
    "lpc": ("LPC_eff_mod", "LPC_flow_mod"),
    "hpc": ("HPC_eff_mod", "HPC_flow_mod"),
    "hpt": ("HPT_eff_mod", "HPT_flow_mod"),
    "lpt": ("LPT_eff_mod", "LPT_flow_mod"),
}

SOURCE_SHA256 = {
    "N-CMAPSS_DS01-005.h5": "3abdcee2a3c8136e8880e5d43ac8cdf12ab9f7f3ab37145f23b24c11335afbed",
    "N-CMAPSS_DS02-006.h5": "47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765",
    "N-CMAPSS_DS03-012.h5": "f67cc4bd0cf927f09eb8e0198bd62c777e1c6213177cfc46d81cc43bba52c333",
    "N-CMAPSS_DS08a-009.h5": "10ddf52e5441a05e3d0d8d797a34e0e5a9ac73dce8ae35d7b22d1ef224d24836",
}
DEFAULT_SOURCES = {
    name: "https://www.kaggle.com/api/v1/datasets/download/bishals098/"
    f"nasa-cmapss-2-engine-degradation/{name}?datasetVersionNumber=1"
    for name in SOURCE_SHA256
} | {
    "N-CMAPSS_DS02-006.h5": (
        "https://huggingface.co/datasets/NovaBenya/N-CMAPSS_DS02-006.h5/resolve/"
        "6bb6434f071ccc2c7006660941b59a5d699cc634/"
        "N-CMAPSS_DS02-006.h5"
    ),
}

ACTIVE_WEAR_THRESHOLD = 0.0010
EARLY_MAX = 0.0040
MODERATE_MAX = 0.0100
COMPONENT_DISCOVERY_THRESHOLD = 0.0020


def engine_health_system_prompt(active_components: Sequence[str]) -> str:
    """Build the system prompt restricted to the active fault components present in the dataset."""
    comp_list = ", ".join(active_components)
    return (
        "You are an aircraft turbofan health diagnostics assistant. "
        "Read the summarized flight conditions and standardized sensor z-scores "
        "(deviations in standard deviations from the nonlinear healthy flight-regime baseline). "
        "Reply with exactly two lines:\n"
        f"Line 1: COMPONENTS: <comma-separated subset of {comp_list}, or healthy> | "
        "WEAR: <nominal|early|moderate|severe>\n"
        "Line 2: Exactly two plain sentences naming every predicted component and citing at "
        "least two relevant sensor z-scores in the format SENSOR (z=+X.XX). "
        "Use WEAR: nominal only when COMPONENTS is healthy."
    )


def label_health_state(
    net_theta_by_name: Mapping[str, float],
    *,
    hs: float | None = None,
    active_components: Sequence[str] = ALL_COMPONENTS,
) -> dict[str, Any]:
    """Map net component degradation (relative to healthy cycle-1 scatter) and hs to exact labels."""
    comp_wear: dict[str, float] = {}
    for comp in active_components:
        eff_key, flow_key = COMPONENT_THETA_MAP[comp]
        eff_val = abs(float(net_theta_by_name.get(eff_key, 0.0)))
        flow_val = abs(float(net_theta_by_name.get(flow_key, 0.0)))
        comp_wear[comp] = max(eff_val, flow_val)

    max_wear = max(comp_wear.values(), default=0.0)
    if hs is not None and hs >= 0.99:
        return {
            "components": ["healthy"],
            "wear_band": "nominal",
            "max_wear": round(max_wear, 6),
            "ambiguous": False,
        }

    active = [comp for comp in active_components if comp_wear[comp] >= ACTIVE_WEAR_THRESHOLD]
    if hs is not None and hs <= 0.01 and not active:
        # Transition cycle where N-CMAPSS flipped hs=0 before theta separated from cycle-1 scatter.
        return {
            "components": ["healthy"],
            "wear_band": "nominal",
            "max_wear": round(max_wear, 6),
            "ambiguous": True,
        }
    if not active:
        return {
            "components": ["healthy"],
            "wear_band": "nominal",
            "max_wear": round(max_wear, 6),
            "ambiguous": False,
        }

    if max_wear < EARLY_MAX:
        band = "early"
    elif max_wear < MODERATE_MAX:
        band = "moderate"
    else:
        band = "severe"
    return {
        "components": active,
        "wear_band": band,
        "max_wear": round(max_wear, 6),
        "ambiguous": False,
    }


def _source_hash(path: Path, filename: str) -> str:
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    if filename in SOURCE_SHA256 and value != SOURCE_SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    return value


def download_ncmapss_files(
    raw_dir: Path,
    *,
    sources: Mapping[str, str] = DEFAULT_SOURCES,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Download pinned N-CMAPSS HDF5 files into an ignored local cache with SHA-256 receipts."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    receipts: list[dict[str, Any]] = []
    for filename, url in sources.items():
        target = raw_dir / filename
        if not target.exists() or force:
            tmp = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            checksum = _source_hash(tmp, filename)
            tmp.replace(target)
        else:
            checksum = _source_hash(target, filename)
        receipts.append(
            {
                "file": str(target),
                "url": url,
                "size_bytes": target.stat().st_size,
                "sha256": checksum,
            }
        )
    write_json(raw_dir / "download_receipt.json", {"files": receipts})
    return receipts


def _decode_names(raw_array: Any) -> list[str]:
    return [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in raw_array]


def _scan_units_and_active_components(
    h5_paths: Sequence[Path],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Scan unit fault signatures and discover which components actually degrade in the files."""
    import h5py
    import numpy as np

    units_info: dict[str, dict[str, Any]] = {}
    comp_max: dict[str, float] = {comp: 0.0 for comp in ALL_COMPONENTS}

    for h5_path in sorted(h5_paths):
        dataset_id = h5_path.stem
        with h5py.File(h5_path, "r") as handle:
            t_vars = _decode_names(handle["T_var"][:])
            t_index = {name: idx for idx, name in enumerate(t_vars)}
            for h5_split in ("dev", "test"):
                if f"A_{h5_split}" not in handle:
                    continue
                a_arr = handle[f"A_{h5_split}"][:]
                t_arr = handle[f"T_{h5_split}"][:]
                for unit_val in np.unique(a_arr[:, 0]):
                    unit_int = int(unit_val)
                    unit_key = f"{dataset_id}:{h5_split}:u{unit_int}"
                    u_mask = a_arr[:, 0] == unit_val
                    a_u = a_arr[u_mask]
                    t_u = t_arr[u_mask]
                    c1_mask = a_u[:, 1] == a_u[:, 1].min()
                    t_init = t_u[c1_mask].mean(axis=0)
                    net_max = np.abs(t_u - t_init).max(axis=0)
                    fault_comps = []
                    for comp, (eff_key, flow_key) in COMPONENT_THETA_MAP.items():
                        val = max(
                            float(net_max[t_index[eff_key]]) if eff_key in t_index else 0.0,
                            float(net_max[t_index[flow_key]]) if flow_key in t_index else 0.0,
                        )
                        comp_max[comp] = max(comp_max[comp], val)
                        if val >= COMPONENT_DISCOVERY_THRESHOLD:
                            fault_comps.append(comp)
                    units_info[unit_key] = {
                        "h5_split": h5_split,
                        "fault_sig": tuple(sorted(fault_comps)),
                        "flight_classes": sorted({round(float(x)) for x in np.unique(a_u[:, 2])}),
                    }

    active = [comp for comp in ALL_COMPONENTS if comp_max[comp] >= COMPONENT_DISCOVERY_THRESHOLD]
    if not active:
        active = list(ALL_COMPONENTS)
    return units_info, active


def _assign_unit_splits(
    units_info: Mapping[str, Mapping[str, Any]],
    *,
    dev_unit_fraction: float,
) -> dict[str, str]:
    """Assign whole engine units to train/dev/test, stratified by failure signature."""
    assigned: dict[str, str] = {}
    dev_groups: dict[tuple[str, ...], list[str]] = {}
    for unit_key in sorted(units_info):
        info = units_info[unit_key]
        if info["h5_split"] == "test":
            assigned[unit_key] = "test"
        else:
            # Keep earlier unit assignments stable when another fleet is added.
            group = (unit_key.split(":", 1)[0], *info["fault_sig"])
            dev_groups.setdefault(group, []).append(unit_key)

    for _, unit_list in sorted(dev_groups.items()):
        unit_list.sort()
        if len(unit_list) == 1:
            assigned[unit_list[0]] = "train"
            continue
        dev_count = max(1, round(len(unit_list) * dev_unit_fraction))
        dev_count = min(dev_count, len(unit_list) - 1)
        for unit_key in unit_list[:-dev_count]:
            assigned[unit_key] = "train"
        for unit_key in unit_list[-dev_count:]:
            assigned[unit_key] = "dev"
    return assigned


def _fit_nonlinear_healthy_models(
    h5_paths: Sequence[Path],
    unit_splits: Mapping[str, str],
    *,
    max_train_samples: int = 40000,
    seed: int = 42,
) -> tuple[dict[str, Any], int]:
    """Fit per-sensor nonlinear W -> X_s regressors on 1Hz train-healthy samples only."""
    import h5py
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor

    w_chunks, x_chunks = [], []
    for h5_path in sorted(h5_paths):
        dataset_id = h5_path.stem
        with h5py.File(h5_path, "r") as handle:
            w_vars = _decode_names(handle["W_var"][:])
            x_vars = _decode_names(handle["X_s_var"][:])
            w_idx = [w_vars.index(name) for name in NCMAPSS_FLIGHT_VARS]
            x_idx = [x_vars.index(name) for name in NCMAPSS_SENSORS]
            for h5_split in ("dev", "test"):
                if f"A_{h5_split}" not in handle:
                    continue
                a_arr = handle[f"A_{h5_split}"][:]
                train_unit_vals = [
                    float(u)
                    for u in np.unique(a_arr[:, 0])
                    if unit_splits.get(f"{dataset_id}:{h5_split}:u{int(u)}") == "train"
                ]
                if not train_unit_vals:
                    continue
                mask = np.isin(a_arr[:, 0], train_unit_vals) & (a_arr[:, 3] >= 0.99)
                if not mask.any():
                    continue
                w_chunks.append(handle[f"W_{h5_split}"][mask][:, w_idx])
                x_chunks.append(handle[f"X_s_{h5_split}"][mask][:, x_idx])

    w_all = np.vstack(w_chunks)
    x_all = np.vstack(x_chunks)
    if len(w_all) > max_train_samples:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(w_all), size=max_train_samples, replace=False)
        w_all = w_all[pick]
        x_all = x_all[pick]

    models: dict[str, Any] = {}
    for s_idx, sensor in enumerate(NCMAPSS_SENSORS):
        reg = HistGradientBoostingRegressor(max_iter=80, max_depth=5, random_state=seed)
        reg.fit(w_all, x_all[:, s_idx])
        models[sensor] = reg
    return models, len(w_all)


def _extract_windows_with_residuals(
    h5_paths: Sequence[Path],
    unit_splits: Mapping[str, str],
    healthy_models: Mapping[str, Any],
    active_components: Sequence[str],
    *,
    windows_per_cycle: int = 3,
    min_window_rows: int = 20,
) -> tuple[list[dict[str, Any]], int]:
    """Compute per-sample nonlinear residuals first, then summarize clean flight windows."""
    import h5py
    import numpy as np

    windows: list[dict[str, Any]] = []
    dropped_ambiguous = 0

    for h5_path in sorted(h5_paths):
        dataset_id = h5_path.stem
        with h5py.File(h5_path, "r") as handle:
            w_vars = _decode_names(handle["W_var"][:])
            x_vars = _decode_names(handle["X_s_var"][:])
            t_vars = _decode_names(handle["T_var"][:])
            w_idx = [w_vars.index(name) for name in NCMAPSS_FLIGHT_VARS]
            x_idx = [x_vars.index(name) for name in NCMAPSS_SENSORS]

            for h5_split in ("dev", "test"):
                if f"A_{h5_split}" not in handle:
                    continue
                a_arr = handle[f"A_{h5_split}"][:]
                w_arr = handle[f"W_{h5_split}"][:, w_idx]
                x_arr = handle[f"X_s_{h5_split}"][:, x_idx]
                t_arr = handle[f"T_{h5_split}"][:]
                y_arr = handle[f"Y_{h5_split}"][:].reshape(-1)

                # Compute per-sample healthy residuals across all rows at once (fast vectorized).
                residuals = np.empty_like(x_arr, dtype=np.float64)
                for s_idx, sensor in enumerate(NCMAPSS_SENSORS):
                    residuals[:, s_idx] = x_arr[:, s_idx] - healthy_models[sensor].predict(w_arr)

                for unit_val in np.unique(a_arr[:, 0]):
                    unit_int = int(unit_val)
                    unit_key = f"{dataset_id}:{h5_split}:u{unit_int}"
                    split = unit_splits[unit_key]
                    u_mask = a_arr[:, 0] == unit_val
                    a_u = a_arr[u_mask]
                    w_u = w_arr[u_mask]
                    x_u = x_arr[u_mask]
                    r_u = residuals[u_mask]
                    t_u = t_arr[u_mask]
                    y_u = y_arr[u_mask]

                    # Cycle-1 healthy baseline theta per unit to remove manufacturing scatter.
                    c1_mask = a_u[:, 1] == a_u[:, 1].min()
                    t_init = t_u[c1_mask].mean(axis=0)

                    for cycle_val in np.unique(a_u[:, 1]):
                        cycle_int = int(cycle_val)
                        idx = np.flatnonzero(a_u[:, 1] == cycle_val)
                        if len(idx) < min_window_rows:
                            continue
                        segments = np.array_split(idx, max(1, windows_per_cycle))
                        for seg_id, seg_idx in enumerate(segments):
                            if len(seg_idx) < min_window_rows:
                                continue
                            hs_mean = float(a_u[seg_idx, 3].mean())
                            if 0.01 < hs_mean < 0.99:
                                dropped_ambiguous += 1
                                continue

                            t_seg_mean = t_u[seg_idx].mean(axis=0)
                            net_theta = {
                                t_vars[j]: round(
                                    float(max(0.0, abs(t_seg_mean[j]) - abs(t_init[j]))), 6
                                )
                                for j in range(len(t_vars))
                            }
                            label = label_health_state(
                                net_theta, hs=hs_mean, active_components=active_components
                            )
                            if label["ambiguous"]:
                                dropped_ambiguous += 1
                                continue

                            w_seg = w_u[seg_idx]
                            x_seg = x_u[seg_idx]
                            r_seg = r_u[seg_idx]
                            windows.append(
                                {
                                    "id": f"{unit_key}:c{cycle_int:03d}:w{seg_id}",
                                    "split": split,
                                    "dataset": dataset_id,
                                    "unit_key": unit_key,
                                    "unit": unit_int,
                                    "cycle": cycle_int,
                                    "flight_class": round(float(a_u[seg_idx, 2].mean())),
                                    "hs": round(hs_mean, 3),
                                    "rul": round(float(y_u[seg_idx].mean())),
                                    "active_components": list(active_components),
                                    "flight_means": {
                                        name: round(float(w_seg[:, i].mean()), 4)
                                        for i, name in enumerate(NCMAPSS_FLIGHT_VARS)
                                    },
                                    "flight_stds": {
                                        name: round(float(w_seg[:, i].std()), 4)
                                        for i, name in enumerate(NCMAPSS_FLIGHT_VARS)
                                    },
                                    "sensor_means": {
                                        name: round(float(x_seg[:, i].mean()), 4)
                                        for i, name in enumerate(NCMAPSS_SENSORS)
                                    },
                                    "sensor_deltas": {
                                        name: round(float(r_seg[:, i].mean()), 4)
                                        for i, name in enumerate(NCMAPSS_SENSORS)
                                    },
                                    "sensor_residual_stds": {
                                        name: round(float(r_seg[:, i].std()), 4)
                                        for i, name in enumerate(NCMAPSS_SENSORS)
                                    },
                                    "net_theta": net_theta,
                                    "components": label["components"],
                                    "wear_band": label["wear_band"],
                                    "max_wear": label["max_wear"],
                                }
                            )
    return windows, dropped_ambiguous


def _standardize_zscores(windows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-sensor z-scores normalized by train-healthy window residual std."""
    import numpy as np

    train_healthy = [
        row for row in windows if row["split"] == "train" and row["components"] == ["healthy"]
    ]
    if len(train_healthy) < 4:
        train_healthy = [row for row in windows if row["split"] == "train"]

    scales: dict[str, float] = {}
    for sensor in NCMAPSS_SENSORS:
        vals = np.array([row["sensor_deltas"][sensor] for row in train_healthy], dtype=np.float64)
        std = float(vals.std())
        scales[sensor] = round(max(std, 1e-3), 6)

    for row in windows:
        row["sensor_zscores"] = {
            sensor: round(float(row["sensor_deltas"][sensor]) / scales[sensor], 2)
            for sensor in NCMAPSS_SENSORS
        }

    # Measure healthy residual generalization across splits (verifies no regime blowup on test).
    healthy_check: dict[str, dict[str, float]] = {}
    for split in ("train", "dev", "test"):
        h_rows = [
            row for row in windows if row["split"] == split and row["components"] == ["healthy"]
        ]
        if not h_rows:
            continue
        healthy_check[split] = {
            sensor: round(
                float(np.median([abs(row["sensor_zscores"][sensor]) for row in h_rows])), 2
            )
            for sensor in ("T48", "T50", "Nc", "Nf", "Wf", "P50")
        }
    return {"train_healthy_residual_stds": scales, "median_abs_z_on_healthy_windows": healthy_check}


def format_window_prompt(window: Mapping[str, Any]) -> str:
    """Format flight conditions and standardized sensor z-scores with zero cycle/ID shortcuts."""
    fm = window["flight_means"]
    zscores = window["sensor_zscores"]
    deltas = window["sensor_deltas"]
    means = window["sensor_means"]
    ranked = sorted(zscores.items(), key=lambda item: abs(item[1]), reverse=True)
    sensor_lines = [
        f"  {name}: z={zscores[name]:+.2f} sigma, delta={deltas[name]:+.3f}, mean={means[name]:.2f}"
        for name, _ in ranked
    ]
    return "\n".join(
        [
            (
                f"CONDITIONS: alt={fm['alt']:.1f} ft, Mach={fm['Mach']:.3f}, "
                f"TRA={fm['TRA']:.2f}, T2={fm['T2']:.2f} R"
            ),
            "SENSORS (sorted by |z| vs healthy flight-regime baseline):",
            *sensor_lines,
        ]
    )


def format_reference_explanation(window: Mapping[str, Any]) -> str:
    """Report observed residuals separately from the simulated wear classification."""
    components = list(window["components"])
    wear = window["wear_band"]
    header = f"COMPONENTS: {', '.join(components)} | WEAR: {wear}"
    zscores = window["sensor_zscores"]
    healthy = components == ["healthy"]
    pool = (
        set(zscores) if healthy else set().union(*(FAULT_RELEVANT_SENSORS[c] for c in components))
    )
    ranked = sorted((s for s in zscores if s in pool), key=lambda s: -abs(zscores[s]))
    first, second = ranked[:2]
    readings = f"{first} (z={zscores[first]:+.2f}) and {second} (z={zscores[second]:+.2f})"
    if healthy:
        location = "outside" if abs(zscores[first]) >= 3 else "within"
        body = (
            f"The largest absolute residual is {location} three standard deviations of the baseline. "
            f"The two largest residuals are {readings}, with wear classified as nominal."
        )
    else:
        names = " and ".join(c.upper() for c in components)
        body = (
            f"The estimated wear level for {names} is {wear}. "
            f"The largest absolute residuals among the relevant sensors are {readings}."
        )
    return f"{header}\n{body}"


def build_ncmapss_windows(
    h5_paths: Sequence[Path],
    output_dir: Path,
    *,
    windows_per_cycle: int = 3,
    dev_unit_fraction: float = 0.34,
) -> dict[str, list[dict[str, Any]]]:
    """Build unit-safe N-CMAPSS windows with nonlinear healthy residuals and reconciled labels."""
    if not h5_paths:
        raise ValueError("Provide at least one N-CMAPSS .h5 file")

    source_hashes = {str(path): _source_hash(path, path.name) for path in sorted(h5_paths)}
    if len(set(source_hashes.values())) != len(h5_paths) or len({p.stem for p in h5_paths}) != len(
        h5_paths
    ):
        raise ValueError("Duplicate N-CMAPSS source content or dataset ID")
    units_info, active_components = _scan_units_and_active_components(h5_paths)
    unit_splits = _assign_unit_splits(units_info, dev_unit_fraction=dev_unit_fraction)
    healthy_models, healthy_sample_count = _fit_nonlinear_healthy_models(h5_paths, unit_splits)
    all_windows, dropped_ambiguous = _extract_windows_with_residuals(
        h5_paths,
        unit_splits,
        healthy_models,
        active_components,
        windows_per_cycle=windows_per_cycle,
    )
    if not all_windows:
        raise ValueError("No valid flight windows extracted from the supplied HDF5 files")

    zscore_meta = _standardize_zscores(all_windows)
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for row in all_windows:
        by_split[row["split"]].append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in by_split.items():
        path = output_dir / f"{split}_windows.jsonl"
        payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in rows) + "\n"
        path.write_text(payload, encoding="utf-8")

    flight_classes = {
        split: sorted({row["flight_class"] for row in rows}) for split, rows in by_split.items()
    }
    unit_counts = {
        split: len({row["unit_key"] for row in rows}) for split, rows in by_split.items()
    }
    limitations = [
        "Windows from the same simulated engine are correlated. Report per-unit metrics."
    ]
    for split in ("dev", "test"):
        unseen = sorted(set(flight_classes[split]) - set(flight_classes["train"]))
        if unseen:
            limitations.append(f"{split} includes flight classes absent from training: {unseen}.")
        for comp in active_components:
            if not any(row["components"] == [comp] for row in by_split[split]):
                limitations.append(f"{split} has no {comp}-only windows.")
    summary = {
        "unit_counts": unit_counts,
        "flight_classes": flight_classes,
        "files": [str(path) for path in sorted(h5_paths)],
        "source_sha256": source_hashes,
        "active_components": active_components,
        "windows_per_cycle": windows_per_cycle,
        "dropped_ambiguous_transition_windows": dropped_ambiguous,
        "unit_splits": unit_splits,
        "units_info": {
            key: {"fault_sig": list(val["fault_sig"]), "flight_classes": val["flight_classes"]}
            for key, val in sorted(units_info.items())
        },
        "counts": {split: len(rows) for split, rows in by_split.items()},
        "component_combos": {
            split: dict(Counter(",".join(row["components"]) for row in rows))
            for split, rows in by_split.items()
        },
        "wear_bands": {
            split: dict(Counter(row["wear_band"] for row in rows))
            for split, rows in by_split.items()
        },
        "healthy_baseline": {
            "model": "HistGradientBoostingRegressor(per-sensor, 1Hz train-healthy only)",
            "healthy_1hz_train_samples": healthy_sample_count,
            **zscore_meta,
        },
        "dataset_limitations": limitations,
        "provenance": code_provenance(Path(__file__)),
    }
    write_json(output_dir / "dataset_summary.json", summary)
    return by_split


def load_processed_windows(processed_dir: Path, split: str) -> list[dict[str, Any]]:
    """Load processed flight-window records for train, dev, or test."""
    path = processed_dir / f"{split}_windows.jsonl"
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def partition_grpo(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reserve one cycle per diagnosis for profiles with contrasting diagnoses."""
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Expected only train windows")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate training window")
    cycles = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        cycles[(row["unit_key"], row["cycle"])].append(row)

    profiles = defaultdict(dict)
    for key in sorted(cycles, key=digest):
        windows = cycles[key]
        labels = {(tuple(w["components"]), w["wear_band"]) for w in windows}
        if len(labels) != 1:
            raise ValueError(f"Inconsistent labels within cycle {key}")
        profile = digest([(w["flight_means"], w["flight_stds"]) for w in windows])
        profiles[profile].setdefault(tuple(windows[0]["components"]), key)

    # Leave a warm-start example when every cycle of a repeated diagnosis was selected.
    counts = Counter(tuple(ws[0]["components"]) for ws in cycles.values())
    singletons = {label for label, count in counts.items() if count == 1}
    selected = set()
    for group in profiles.values():
        if len(group) < 2:
            continue
        keep = {
            label: key for label, key in group.items() if counts[label] > 1 or label in singletons
        }
        if len(keep) >= 2:
            selected.update(keep.values())
            counts.subtract(keep.keys())
    warm = [row for row in rows if (row["unit_key"], row["cycle"]) not in selected]
    policy = [row for key in sorted(selected) for row in cycles[key]]
    return warm, policy


def export_engine_health_sft(
    processed_dir: Path,
    output_dir: Path,
    *,
    max_train_rows: int | None = None,
) -> dict[str, Any]:
    """Export SFT warm-start chat JSONL and GRPO prompt JSONL with no shortcut fields."""
    summary = json.loads((processed_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    active_components = summary["active_components"]
    system_prompt = engine_health_system_prompt(active_components)

    all_train = load_processed_windows(processed_dir, "train")
    train_windows, grpo_windows = partition_grpo(all_train)
    dev_windows = load_processed_windows(processed_dir, "dev")
    for row in all_train:
        if summary["unit_splits"].get(row["unit_key"]) != "train":
            raise ValueError(f"Non-training unit in train split: {row['id']}")
        if score_engine_explanation(row, format_reference_explanation(row))["reward"] != 1:
            raise ValueError(f"Invalid reference for {row['id']}")
    if max_train_rows is not None and len(train_windows) > max_train_rows:
        step = len(train_windows) / max_train_rows
        train_windows = [train_windows[int(i * step)] for i in range(max_train_rows)]

    def to_sft(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": format_window_prompt(row)},
                    {"role": "assistant", "content": format_reference_explanation(row)},
                ]
            }
            for row in rows
        ]

    train_receipt = export_chat_jsonl(
        to_sft(train_windows),
        output_dir / "train.jsonl",
        metadata={
            "task": "engine_health_sft",
            "split": "train",
            "active_components": active_components,
        },
    )
    dev_receipt = export_chat_jsonl(
        to_sft(dev_windows),
        output_dir / "dev.jsonl",
        metadata={
            "task": "engine_health_sft",
            "split": "dev",
            "active_components": active_components,
        },
    )

    grpo_prompts = [
        {
            "id": row["id"],
            "active_components": active_components,
            "components": row["components"],
            "wear_band": row["wear_band"],
            "sensor_zscores": row["sensor_zscores"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": format_window_prompt(row)},
            ],
        }
        for row in grpo_windows
    ]
    grpo_path = output_dir / "grpo_prompts.jsonl"
    grpo_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in grpo_prompts) + "\n",
        encoding="utf-8",
    )

    receipt = {
        "active_components": active_components,
        "train": train_receipt,
        "dev": dev_receipt,
        "grpo_prompts": {
            "path": str(grpo_path),
            "count": len(grpo_prompts),
            "sha256": digest(grpo_prompts),
            "cycles": len({(r["unit_key"], r["cycle"]) for r in grpo_windows}),
            "units": len({r["unit_key"] for r in grpo_windows}),
            "diagnoses": dict(Counter(",".join(r["components"]) for r in grpo_windows)),
            "wear": dict(Counter(r["wear_band"] for r in grpo_windows)),
        },
    }
    write_json(output_dir / "export_receipt.json", receipt)
    return receipt
