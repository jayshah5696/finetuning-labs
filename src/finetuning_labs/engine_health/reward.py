"""Hardened parser and fail-closed GRPO reward for multi-component engine diagnostics."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

ALL_COMPONENTS = ("fan", "lpc", "hpc", "hpt", "lpt")
WEAR_BANDS = ("nominal", "early", "moderate", "severe")
WEAR_INDEX = {band: idx for idx, band in enumerate(WEAR_BANDS)}

COMPONENT_ALIASES: dict[str, tuple[str, ...]] = {
    "fan": ("fan",),
    "lpc": ("lpc", "low-pressure compressor", "low pressure compressor"),
    "hpc": ("hpc", "high-pressure compressor", "high pressure compressor"),
    "hpt": ("hpt", "high-pressure turbine", "high pressure turbine"),
    "lpt": ("lpt", "low-pressure turbine", "low pressure turbine"),
}

FAULT_RELEVANT_SENSORS: dict[str, frozenset[str]] = {
    "fan": frozenset({"Nf", "P15", "P21", "T24", "P2"}),
    "lpc": frozenset({"T24", "P24", "P21", "Nf", "T30"}),
    "hpc": frozenset({"T30", "Ps30", "P40", "Nc", "Wf", "T48"}),
    "hpt": frozenset({"T48", "T50", "Nc", "Wf", "Ps30", "P40", "T30"}),
    "lpt": frozenset({"T50", "T48", "P50", "Nf", "Wf", "P24", "Nc"}),
}

_HEADER_RE = re.compile(
    r"^\s*COMPONENTS\s*:\s*([a-zA-Z,\s]+?)\s*\|\s*WEAR\s*:\s*([a-zA-Z]+)\s*$",
    re.IGNORECASE,
)
_NUMERIC_SENSOR_RE = re.compile(
    r"\b(T24|T30|T48|T50|P15|P2|P21|P24|Ps30|P40|P50|Nf|Nc|Wf)\b"
    r"\s*(?:\(\s*(?:z\s*=\s*)?([+-]?\d+(?:\.\d+)?)\s*(?:sigma|σ)?\s*\)"
    r"|[:=]\s*(?:z\s*=\s*)?([+-]?\d+(?:\.\d+)?)\s*(?:sigma|σ)?)",
    re.IGNORECASE,
)
_NEGATED_FAULT_RE = re.compile(
    r"\b(?:no|without|absence\s+of)\s+(?:[a-z-]+\s+){0,3}"
    r"(?:degradation|wear|fault|hpt|lpt|fan|lpc|hpc)\b"
    r"|\b(?:operates?\s+normally|remains?\s+healthy|all\s+modules?\s+(?:stay|remain)\s+nominal)\b",
    re.IGNORECASE,
)
_UP_DIRECTION_RE = re.compile(
    r"\b(?:rose|rises|rising|elevated|increased|increases|increasing|spiked|higher|above)\b",
    re.IGNORECASE,
)
_DOWN_DIRECTION_RE = re.compile(
    r"\b(?:dropped|drops|dropping|fell|falls|falling|decreased|decreases|collapsed|lower|below)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "it",
        "this",
        "that",
        "as",
        "z",
        "sigma",
    }
)


def _split_sentences(body: str) -> list[str]:
    cleaned = " ".join(body.strip().split())
    if not cleaned:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]


def _body_mentions_component(body_lower: str, component: str) -> bool:
    return any(
        re.search(rf"\b{re.escape(alias)}\b", body_lower) for alias in COMPONENT_ALIASES[component]
    )


def parse_engine_explanation(
    text: str,
    *,
    allowed_components: Sequence[str] = ALL_COMPONENTS,
) -> dict[str, Any]:
    """Strictly parse two lines: 'COMPONENTS: ... | WEAR: ...' and a two-sentence body."""
    if not isinstance(text, str) or not text.strip():
        return {"valid": False, "error": "empty_output"}
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) != 2:
        return {"valid": False, "error": f"expected_two_lines_got_{len(lines)}"}
    match = _HEADER_RE.match(lines[0])
    if not match:
        return {"valid": False, "error": "invalid_header"}

    allowed_set = frozenset(allowed_components)
    valid_labels = allowed_set | {"healthy"}
    raw_components = [item.strip().lower() for item in match.group(1).split(",") if item.strip()]
    if not raw_components or len(raw_components) != len(set(raw_components)):
        return {"valid": False, "error": "invalid_or_duplicate_component_label"}
    if any(item not in valid_labels for item in raw_components):
        return {"valid": False, "error": "disallowed_component_label"}
    if "healthy" in raw_components and len(raw_components) > 1:
        return {"valid": False, "error": "healthy_combined_with_fault"}

    wear_band = match.group(2).strip().lower()
    if wear_band not in WEAR_INDEX:
        return {"valid": False, "error": "invalid_wear_band"}
    if raw_components == ["healthy"] and wear_band != "nominal":
        return {"valid": False, "error": "healthy_requires_nominal_wear"}
    if raw_components != ["healthy"] and wear_band == "nominal":
        return {"valid": False, "error": "fault_forbids_nominal_wear"}

    components = (
        ["healthy"]
        if raw_components == ["healthy"]
        else [name for name in ALL_COMPONENTS if name in raw_components]
    )
    body = lines[1]
    sentences = _split_sentences(body)
    if len(sentences) != 2:
        return {"valid": False, "error": f"expected_two_sentences_got_{len(sentences)}"}

    return {
        "valid": True,
        "components": components,
        "wear_band": wear_band,
        "body": body,
        "sentence_count": len(sentences),
    }


def component_set_f1(predicted: Sequence[str], truth: Sequence[str]) -> float:
    """Compute exact multi-component F1 where 'healthy' represents the empty fault set."""
    pred_set = set() if list(predicted) == ["healthy"] else set(predicted)
    true_set = set() if list(truth) == ["healthy"] else set(truth)
    if not pred_set and not true_set:
        return 1.0
    if not pred_set or not true_set:
        return 0.0
    overlap = len(pred_set & true_set)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_set)
    recall = overlap / len(true_set)
    return 2.0 * precision * recall / (precision + recall)


def wear_band_score(predicted: str, truth: str) -> float:
    """Score exact wear band as 1.0, adjacent band as 0.5, and 2+ bands off as 0.0."""
    distance = abs(WEAR_INDEX[predicted] - WEAR_INDEX[truth])
    if distance == 0:
        return 1.0
    if distance == 1:
        return 0.5
    return 0.0


def verify_explanation_faithfulness(
    body: str,
    predicted_components: Sequence[str],
    sensor_zscores: Mapping[str, float],
    *,
    min_fault_z: float = 1.5,
    z_tolerance: float = 0.05,
) -> tuple[float, list[str]]:
    """Fail-closed check of component consistency, tight z-score accuracy, sign, and real prose."""
    issues: list[str] = []
    body_lower = body.lower()

    # 1. Require real prose beyond bare sensor/component tokens.
    stripped_prose = _NUMERIC_SENSOR_RE.sub(" ", body_lower)
    prose_tokens = [
        tok
        for tok in re.findall(r"[a-z]{2,}", stripped_prose)
        if tok not in _STOPWORDS and tok not in ALL_COMPONENTS
    ]
    if len(prose_tokens) < 8:
        issues.append(f"insufficient_prose:{len(prose_tokens)}<8")

    # 2. Check component consistency and block negated fault statements under fault headers.
    predicted_set = (
        set() if list(predicted_components) == ["healthy"] else set(predicted_components)
    )
    if predicted_set and _NEGATED_FAULT_RE.search(body):
        issues.append("negated_fault_under_fault_header")

    for comp in ALL_COMPONENTS:
        mentioned = _body_mentions_component(body_lower, comp)
        if comp in predicted_set and not mentioned:
            issues.append(f"missing_component_in_body:{comp}")
        elif comp not in predicted_set and mentioned:
            issues.append(f"contradictory_component_in_body:{comp}")

    # 3. Require at least 2 distinct sensors WITH tight numeric z-score citations.
    canonical_map = {name.lower(): name for name in sensor_zscores}
    matches = list(_NUMERIC_SENSOR_RE.finditer(body))
    if not matches:
        issues.append("no_numeric_sensor_citations")
        return 0.0, issues

    cited_valid_sensors: set[str] = set()
    relevant_shifted_sensors: set[str] = set()
    relevant_pool = (
        set().union(*(FAULT_RELEVANT_SENSORS[c] for c in predicted_set)) if predicted_set else set()
    )

    for m in matches:
        raw_name = m.group(1)
        sensor = canonical_map.get(raw_name.lower())
        if sensor is None:
            issues.append(f"unknown_sensor:{raw_name}")
            continue
        got = float(m.group(2) or m.group(3))
        expected = float(sensor_zscores[sensor])
        if abs(got - expected) > z_tolerance:
            issues.append(f"zscore_mismatch:{sensor}:{got:+.2f}!={expected:+.2f}")
            continue

        # Check local phrase sign consistency (within 40 chars after the sensor citation).
        local_window = body[m.end() : m.end() + 45]
        if expected >= min_fault_z and _DOWN_DIRECTION_RE.search(local_window):
            issues.append(f"direction_sign_contradiction:{sensor}:positive_called_down")
        elif expected <= -min_fault_z and _UP_DIRECTION_RE.search(local_window):
            issues.append(f"direction_sign_contradiction:{sensor}:negative_called_up")

        cited_valid_sensors.add(sensor)
        if predicted_set:
            if sensor in relevant_pool and abs(expected) >= min_fault_z:
                relevant_shifted_sensors.add(sensor)
        else:
            if abs(expected) >= 3.0 and not re.search(
                r"\b(?:outside|exceeds?|beyond|large deviation|outlier)\b", body_lower
            ):
                issues.append(f"healthy_cites_shifted_sensor:{sensor}:{expected:+.2f}")

    if len(cited_valid_sensors) < 2:
        issues.append("fewer_than_two_verified_numeric_sensors")

    if predicted_set:
        available_shifted = [
            name
            for name in relevant_pool
            if name in sensor_zscores and abs(sensor_zscores[name]) >= min_fault_z
        ]
        required_shifted = min(2, len(available_shifted))
        if len(relevant_shifted_sensors) < required_shifted:
            issues.append(
                f"insufficient_fault_relevant_shifted_sensors:"
                f"{len(relevant_shifted_sensors)}<{required_shifted}"
            )

    if issues:
        return 0.0, issues
    return 1.0, []


def score_engine_explanation(window: Mapping[str, Any], completion_text: str) -> dict[str, Any]:
    """Compute fail-closed programmatic GRPO reward for a predicted engine health explanation."""
    allowed = tuple(window.get("active_components") or ALL_COMPONENTS)
    parsed = parse_engine_explanation(completion_text, allowed_components=allowed)
    if not parsed["valid"]:
        return {
            "reward": 0.0,
            "format_valid": False,
            "error": parsed["error"],
            "component_f1": 0.0,
            "exact_component_match": False,
            "wear_score": 0.0,
            "faithfulness_score": 0.0,
            "issues": [parsed["error"]],
        }

    true_components = list(window["components"])
    true_wear = str(window["wear_band"])
    comp_f1 = component_set_f1(parsed["components"], true_components)
    wear = wear_band_score(parsed["wear_band"], true_wear)

    zscores = window.get("sensor_zscores")
    if zscores is None:
        zscores = window.get("sensor_deltas", {})
    faith, issues = verify_explanation_faithfulness(
        parsed["body"],
        parsed["components"],
        zscores,
    )
    if any(
        re.search(rf"\b{band}\b", parsed["body"], re.IGNORECASE)
        for band in WEAR_BANDS[1:]
        if band != parsed["wear_band"]
    ):
        issues.append("contradictory_wear_band")
        faith = 0.0
    # Copying sensor readings earns nothing. Only the correct fault set unlocks wear credit.
    reward = 0.2 * comp_f1**2
    if parsed["components"] == true_components:
        reward += 0.4 + 0.4 * wear
    reward = round(faith * reward, 6)
    return {
        "reward": reward,
        "format_valid": True,
        "predicted_components": parsed["components"],
        "predicted_wear_band": parsed["wear_band"],
        "component_f1": round(comp_f1, 6),
        "exact_component_match": parsed["components"] == true_components,
        "wear_score": round(wear, 6),
        "faithfulness_score": round(faith, 6),
        "issues": issues,
    }
