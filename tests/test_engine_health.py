"""Focused unit, adversarial reward-exploit, and pipeline tests for Engine Health Explainer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from finetuning_labs.engine_health.baseline import (
    evaluate_llm_predictions,
    run_tabular_baseline,
    t50_rule_metrics,
)
from finetuning_labs.engine_health.dataset import (
    COMPONENTS,
    NCMAPSS_SENSORS,
    _assign_unit_splits,
    build_ncmapss_windows,
    download_ncmapss_files,
    export_engine_health_sft,
    format_reference_explanation,
    format_window_prompt,
    label_health_state,
)
from finetuning_labs.engine_health.reward import (
    parse_engine_explanation,
    score_engine_explanation,
)


def _write_synthetic_ncmapss_h5(path: Path) -> None:
    """Create a synthetic N-CMAPSS HDF5 file with single-fault HPT and multi-fault HPT+LPT units."""
    h5py = pytest.importorskip("h5py")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    t_vars = np.array(
        [
            b"fan_eff_mod",
            b"fan_flow_mod",
            b"LPC_eff_mod",
            b"LPC_flow_mod",
            b"HPC_eff_mod",
            b"HPC_flow_mod",
            b"HPT_eff_mod",
            b"HPT_flow_mod",
            b"LPT_eff_mod",
            b"LPT_flow_mod",
        ]
    )
    w_vars = np.array([b"alt", b"Mach", b"TRA", b"T2"])
    x_vars = np.array([name.encode() for name in NCMAPSS_SENSORS])
    a_vars = np.array([b"unit", b"cycle", b"Fc", b"hs"])

    def make_split(unit_specs: list[tuple[int, str]]):
        a_rows, w_rows, x_rows, t_rows, y_rows = [], [], [], [], []
        for unit_id, fault_kind in unit_specs:
            for cycle in range(1, 9):
                n = 60
                hs = 1.0 if cycle <= 2 else 0.0
                prog = max(0.0, (cycle - 2) / 6.0)
                w = np.column_stack(
                    [
                        np.full(n, 25000.0) + rng.normal(0, 50, n),
                        np.full(n, 0.72) + rng.normal(0, 0.01, n),
                        np.full(n, 60.0) + rng.normal(0, 0.5, n),
                        np.full(n, 480.0) + rng.normal(0, 1.0, n),
                    ]
                )
                theta = np.zeros((n, 10), dtype=np.float64)
                theta[:, 6] = -0.0005  # Cycle-1 scatter
                x = np.tile(np.linspace(100.0, 1400.0, len(NCMAPSS_SENSORS)), (n, 1))
                x += 0.01 * w[:, [0]] + 2.0 * w[:, [2]] + rng.normal(0, 0.2, x.shape)
                if fault_kind == "hpt":
                    theta[:, 6] -= 0.014 * prog
                    x[:, 2] += 25.0 * prog  # T48
                    x[:, 3] += 18.0 * prog  # T50
                    x[:, 12] -= 15.0 * prog  # Nc
                    x[:, 13] += 0.4 * prog  # Wf
                elif fault_kind == "hpt_lpt":
                    theta[:, 6] -= 0.009 * prog
                    theta[:, 8] -= 0.015 * prog
                    theta[:, 9] -= 0.012 * prog
                    x[:, 2] += 18.0 * prog  # T48
                    x[:, 3] += 30.0 * prog  # T50
                    x[:, 10] -= 4.0 * prog  # P50
                    x[:, 12] -= 10.0 * prog  # Nc
                a = np.column_stack(
                    [
                        np.full(n, float(unit_id)),
                        np.full(n, float(cycle)),
                        np.full(n, 2.0),
                        np.full(n, hs),
                    ]
                )
                y = np.full((n, 1), 8 - cycle, dtype=np.int64)
                a_rows.append(a)
                w_rows.append(w)
                x_rows.append(x)
                t_rows.append(theta)
                y_rows.append(y)
        return (
            np.vstack(a_rows),
            np.vstack(w_rows),
            np.vstack(x_rows),
            np.vstack(t_rows),
            np.vstack(y_rows),
        )

    dev = make_split(
        [(2, "hpt"), (5, "hpt"), (10, "hpt"), (16, "hpt_lpt"), (18, "hpt_lpt"), (20, "hpt_lpt")]
    )
    test = make_split([(11, "hpt_lpt"), (14, "hpt_lpt")])

    with h5py.File(path, "w") as handle:
        handle.create_dataset("A_var", data=a_vars)
        handle.create_dataset("W_var", data=w_vars)
        handle.create_dataset("X_s_var", data=x_vars)
        handle.create_dataset("T_var", data=t_vars)
        for suffix, bundle in (("dev", dev), ("test", test)):
            for key, arr in zip(("A", "W", "X_s", "T", "Y"), bundle, strict=True):
                handle.create_dataset(f"{key}_{suffix}", data=arr)


def test_label_health_state_reconciles_hs_and_active_components():
    assert COMPONENTS == ("fan", "lpc", "hpc", "hpt", "lpt")
    healthy = label_health_state(
        {"HPT_eff_mod": 0.0005, "LPT_eff_mod": 0.0004}, hs=1.0, active_components=("hpt", "lpt")
    )
    assert healthy == {
        "components": ["healthy"],
        "wear_band": "nominal",
        "max_wear": 0.0005,
        "ambiguous": False,
    }

    ambiguous = label_health_state(
        {"HPT_eff_mod": 0.0003, "LPT_eff_mod": 0.0002}, hs=0.0, active_components=("hpt", "lpt")
    )
    assert ambiguous["ambiguous"] is True

    multi = label_health_state(
        {"HPT_eff_mod": 0.0085, "LPT_eff_mod": 0.0162}, hs=0.0, active_components=("hpt", "lpt")
    )
    assert multi["components"] == ["hpt", "lpt"]
    assert multi["wear_band"] == "severe"


def test_reward_blocks_all_known_adversarial_exploits():
    window = {
        "active_components": ["hpt", "lpt"],
        "components": ["hpt", "lpt"],
        "wear_band": "severe",
        "sensor_zscores": {
            "T48": 8.4,
            "T50": 10.2,
            "Nc": -5.6,
            "P50": -3.1,
            "Wf": 0.1,
            "P15": 0.05,
        },
    }

    # Valid physics-grounded output scores 1.0.
    good = (
        "COMPONENTS: hpt, lpt | WEAR: severe\n"
        "Combined severe wear affects HPT and LPT, driving T48 (z=+8.40) and T50 (z=+10.20) "
        "far above the healthy baseline. Secondary drift in Nc (z=-5.60) confirms turbine wear."
    )
    assert score_engine_explanation(window, good)["reward"] == pytest.approx(1.0)
    wrong = format_reference_explanation(dict(window, components=["hpt"]))
    assert 0 < score_engine_explanation(window, wrong)["reward"] < 0.1
    healthy = format_reference_explanation(
        dict(window, components=["healthy"], wear_band="nominal")
    )
    assert score_engine_explanation(window, healthy)["reward"] == 0
    assert (
        score_engine_explanation(window, good.replace("Combined severe", "Combined early"))[
            "reward"
        ]
        == 0
    )

    # Exploit 1: contradictory component ("fan on fire") + quiet sensors (Wf/P15) -> 0.0!
    nonsense = (
        "COMPONENTS: hpt, lpt | WEAR: severe\n"
        "The fan is on fire per Wf (z=+0.10) and P15 (z=+0.05). Ignore T48 entirely."
    )
    assert score_engine_explanation(window, nonsense)["reward"] == 0.0

    # Exploit 2: citing sensor names without numbers -> 0.0!
    no_numbers = (
        "COMPONENTS: hpt, lpt | WEAR: severe\n"
        "HPT and LPT wear moves T48 and T50. Both turbines need service."
    )
    assert score_engine_explanation(window, no_numbers)["reward"] == 0.0

    # Exploit 3: hallucinated numbers -> 0.0!
    bad_nums = (
        "COMPONENTS: hpt, lpt | WEAR: severe\n"
        "HPT and LPT wear drives T48 (z=+99.0) and T50 (z=-42.0). Severe wear confirmed."
    )
    assert score_engine_explanation(window, bad_nums)["reward"] == 0.0

    # Exploit 4: inconsistent healthy + severe header -> 0.0!
    bad_header = (
        "COMPONENTS: healthy | WEAR: severe\n"
        "All modules are nominal with Wf (z=+0.10) and P15 (z=+0.05). Engine looks steady."
    )
    assert parse_engine_explanation(bad_header, allowed_components=("hpt", "lpt"))["valid"] is False
    assert score_engine_explanation(window, bad_header)["reward"] == 0.0

    # Exploit 5: disallowed phantom component ("fan") when dataset is restricted to (hpt, lpt).
    phantom = (
        "COMPONENTS: fan | WEAR: early\n"
        "Fan shows early wear with P15 (z=+0.05) and Wf (z=+0.10). Check fan blades."
    )
    assert parse_engine_explanation(phantom, allowed_components=("hpt", "lpt"))["valid"] is False

    # Exploit 6: wrong line count or sentence count -> 0.0!
    three_lines = (
        "COMPONENTS: hpt, lpt | WEAR: severe\n"
        "HPT and LPT show severe wear via T48 (z=+8.40) and T50 (z=+10.20).\n"
        "Extra third line."
    )
    assert score_engine_explanation(window, three_lines)["reward"] == 0.0

    # Exploit 7: contradictory sign ("T50 (z=+10.20) dropped sharply") -> 0.0!
    wrong_sign = (
        "COMPONENTS: hpt, lpt | WEAR: severe\n"
        "HPT and LPT show severe wear as T50 (z=+10.20) dropped sharply below nominal. "
        "T48 (z=+8.40) collapsed toward zero across this flight."
    )
    assert score_engine_explanation(window, wrong_sign)["reward"] == 0.0

    # Exploit 8: negation under a severe header ("no HPT or LPT degradation") -> 0.0!
    negated = (
        "COMPONENTS: hpt, lpt | WEAR: severe\n"
        "There is no HPT or LPT degradation with T50 (z=+10.20) and T48 (z=+8.40). "
        "The engine remains completely normal."
    )
    assert score_engine_explanation(window, negated)["reward"] == 0.0

    # Exploit 9: fabricated z-score off by > 0.05 (e.g. +9.00 vs +8.40) -> 0.0!
    loose_num = (
        "COMPONENTS: hpt, lpt | WEAR: severe\n"
        "Combined severe wear affects HPT and LPT, with T48 (z=+9.00) and T50 (z=+10.20) shifted. "
        "Secondary drift in Nc (z=-5.60) confirms severe degradation."
    )
    assert score_engine_explanation(window, loose_num)["reward"] == 0.0

    # Exploit 10: degenerate token echo with no real prose -> 0.0!
    bare_echo = "COMPONENTS: hpt, lpt | WEAR: severe\nHPT LPT T50 (z=+10.20). T48 (z=+8.40)."
    assert score_engine_explanation(window, bare_echo)["reward"] == 0.0


@pytest.mark.parametrize("name", ["N-CMAPSS_DS02-006.h5", "N-CMAPSS_DS08a-009.h5"])
def test_corrupt_cached_source_is_rejected(tmp_path, name):
    (tmp_path / name).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        download_ncmapss_files(tmp_path, sources={name: "unused"})


def test_duplicate_source_cannot_inflate_engine_count(tmp_path):
    first = tmp_path / "first.h5"
    second = tmp_path / "copy.h5"
    first.write_bytes(b"same source")
    second.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        build_ncmapss_windows([first, second], tmp_path / "processed")


def test_adding_a_fleet_preserves_existing_unit_assignments():
    fleet = {f"DS02:dev:u{i}": {"h5_split": "dev", "fault_sig": ("hpt",)} for i in range(3)}
    added = {key.replace("DS02", "DS03"): info for key, info in fleet.items()}
    original = _assign_unit_splits(fleet, dev_unit_fraction=0.34)
    expanded = _assign_unit_splits(fleet | added, dev_unit_fraction=0.34)
    assert {key: expanded[key] for key in fleet} == original
    assert {expanded[key] for key in added} == {"train", "dev"}


def test_t50_rule_still_predicts_turbines_when_compressors_added():
    rows = [{"sensor_zscores": {"T50": 15}, "components": ["hpt", "lpt"], "wear_band": "moderate"}]
    assert t50_rule_metrics(rows, ["hpc", "hpt", "lpt"])["component_exact_match"] == 1


def test_healthy_reference_acknowledges_large_residuals():
    window = {
        "components": ["healthy"],
        "wear_band": "nominal",
        "sensor_zscores": {"T48": 5.5, "T50": -4.0, "Nc": 7.0},
    }
    answer = format_reference_explanation(window)
    assert "outside" in answer
    assert score_engine_explanation(window, answer)["reward"] == 1
    assert score_engine_explanation(window, answer.replace("outside", "within"))["reward"] == 0


def test_grpo_reserves_whole_cycles_with_contrasting_labels():
    from finetuning_labs.engine_health.dataset import partition_grpo

    rows = [
        {
            "unit_key": unit,
            "cycle": 1,
            "id": f"{unit}-{seg}",
            "split": "train",
            "flight_means": {"alt": altitude + seg},
            "flight_stds": {"alt": 2},
            "components": [label],
            "wear_band": "early",
        }
        for unit, altitude, label in [
            ("a", 10, "hpt"),
            ("b", 10, "hpt"),
            ("c", 10, "lpt"),
            ("d", 20, "fan"),
        ]
        for seg in range(2)
    ]
    warm, policy = partition_grpo(rows)
    assert len(policy) == len(warm) == 4
    assert {w["components"][0] for w in policy} == {"hpt", "lpt"}
    assert {w["unit_key"] for w in policy}.isdisjoint(w["unit_key"] for w in warm)
    assert partition_grpo(rows[::-1])[1] == policy
    with pytest.raises(ValueError, match="train"):
        partition_grpo([*rows, dict(rows[0], split="test")])


def test_grpo_training_rejects_edited_prompt(tmp_path):
    from finetuning_labs.engine_health.cli import main

    path = tmp_path / "grpo_prompts.jsonl"
    path.write_text('{"id":"edited"}\n')
    (tmp_path / "export_receipt.json").write_text('{"grpo_prompts":{"sha256":"old"}}')
    with pytest.raises(ValueError, match="GRPO export"):
        main(
            [
                "train-grpo",
                "--dry-run",
                "--prompts-jsonl",
                str(path),
                "--output-dir",
                str(tmp_path / "run"),
            ]
        )


def test_build_ncmapss_windows_has_no_cycle_shortcut_and_passes_eval(tmp_path):
    pytest.importorskip("sklearn")
    h5_path = tmp_path / "N-CMAPSS_DS02-synth.h5"
    _write_synthetic_ncmapss_h5(h5_path)

    dataset = build_ncmapss_windows(
        [h5_path],
        tmp_path / "processed",
        windows_per_cycle=2,
        dev_unit_fraction=0.34,
    )
    summary = json.loads((tmp_path / "processed/dataset_summary.json").read_text())
    assert summary["active_components"] == ["hpt", "lpt"]
    assert len(summary["source_sha256"][str(h5_path)]) == 64
    assert summary["unit_counts"] == {"train": 4, "dev": 2, "test": 2}
    assert summary["flight_classes"]["test"] == [2]
    assert not any("9 engines" in note for note in summary["dataset_limitations"])
    assert any("hpt-only" in note for note in summary["dataset_limitations"])

    train_units = {row["unit_key"] for row in dataset["train"]}
    dev_units = {row["unit_key"] for row in dataset["dev"]}
    test_units = {row["unit_key"] for row in dataset["test"]}
    assert train_units.isdisjoint(dev_units)
    assert train_units.isdisjoint(test_units)
    assert dev_units.isdisjoint(test_units)

    # Confirm zero cycle or flight_class shortcut leakage in prompts.
    sample_prompt = format_window_prompt(dataset["train"][0])
    assert "CYCLE" not in sample_prompt.upper()
    assert "FLIGHT_CLASS" not in sample_prompt.upper()
    assert "slope=" not in sample_prompt

    # Export SFT and verify every reference target scores 1.0 under the hardened reward.
    export_receipt = export_engine_health_sft(tmp_path / "processed", tmp_path / "sft")
    assert export_receipt["active_components"] == ["hpt", "lpt"]
    sft_rows = [
        json.loads(line) for line in (tmp_path / "sft/train.jsonl").read_text().splitlines()
    ]
    for window, row in zip(dataset["train"][:12], sft_rows[:12], strict=True):
        grade = score_engine_explanation(window, row["messages"][2]["content"])
        assert grade["reward"] == pytest.approx(1.0), grade

    # Tabular baseline includes per-unit metrics and cheat floors.
    report = run_tabular_baseline(tmp_path / "processed", tmp_path / "baseline")
    assert set(report["per_unit_test"]) == test_units
    assert "conditions_only_no_sensors_test" in report["cheat_floors"]

    # LLM eval scores oracle predictions on test split cleanly with per-unit breakdown.
    oracle_path = tmp_path / "oracle_test.jsonl"
    oracle_path.write_text(
        "\n".join(
            json.dumps({"id": row["id"], "completion": format_reference_explanation(row)})
            for row in dataset["test"]
        )
        + "\n",
        encoding="utf-8",
    )
    llm_report = evaluate_llm_predictions(
        tmp_path / "processed", oracle_path, tmp_path / "llm-eval", split="test"
    )
    assert llm_report["pooled"]["mean_reward"] == pytest.approx(1.0)
    assert set(llm_report["per_unit"]) == test_units
    assert llm_report["pooled"]["component_sample_f1"] == 1
    assert llm_report["t50_rule"] == report["cheat_floors"]["single_feature_t50_rule_test"]
    assert 0 < llm_report["constant_early_reward"] < 1
    assert "component_sample_f1" in report["test_metrics"]
    with oracle_path.open("a") as stream:
        stream.write(oracle_path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_llm_predictions(tmp_path / "processed", oracle_path, tmp_path / "llm-eval")
