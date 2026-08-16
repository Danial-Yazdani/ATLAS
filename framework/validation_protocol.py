# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""Pure helpers for ATLAS post-search validation selection.

The search code keeps training fitness on :class:`CandidateAlgorithm`.  This
module deliberately operates on plain dictionaries so validation and test
records remain separate, immutable artifacts that can be replayed without
mutating the search archive.
"""

from __future__ import annotations

import hashlib
import math
from statistics import median
from typing import Any, Dict, Iterable, List, Sequence


class ValidationProtocolError(ValueError):
    """Raised when a frozen validation artifact is malformed."""


def to_strict_json_value(value):
    """Recursively convert internal results to standards-compliant JSON data.

    Evaluation failures use infinities internally. JSON does not define
    ``Infinity`` or ``NaN``, so persistent artifacts encode unavailable
    numeric fields as ``null`` while retaining their explicit status/error.
    """

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {
            str(key): to_strict_json_value(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [to_strict_json_value(item) for item in value]
    # NumPy scalar types expose item() without making NumPy a dependency here.
    item_method = getattr(value, 'item', None)
    if callable(item_method):
        try:
            scalar = item_method()
        except (TypeError, ValueError):
            scalar = value
        if scalar is not value:
            return to_strict_json_value(scalar)
    return value


def code_sha256(code: str) -> str:
    """Return SHA-256 of the candidate's exact UTF-8 source bytes."""

    if not isinstance(code, str):
        raise ValidationProtocolError("candidate code must be a string")
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def derive_execution_seed(
    base_seed: int,
    split: str,
    instance_index: int,
    repeat: int = 0,
) -> int:
    """Derive a stable 32-bit common-random-number seed.

    Candidate identity is intentionally excluded: every candidate evaluated on
    the same split/instance/repeat receives the same framework RNG state.
    """

    payload = f"{int(base_seed)}|{split}|{int(instance_index)}|{int(repeat)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big", signed=False)


def mean_relative_deviation_pct(
    objectives: Sequence[float],
    reference_objectives: Sequence[float],
    epsilon: float = 1e-12,
) -> float:
    """Mean per-instance percentage deviation from a fixed reference vector."""

    values = relative_deviations_pct(
        objectives,
        reference_objectives,
        epsilon=epsilon,
    )
    return float(sum(values) / len(values))


def relative_deviations_pct(
    objectives: Sequence[float],
    reference_objectives: Sequence[float],
    epsilon: float = 1e-12,
) -> List[float]:
    """Return aligned per-instance percentage deviations.

    ATLAS's supported minimization benchmarks have strictly positive objective
    values.  Rejecting a zero or negative reference makes the implemented
    normalization identical to the protocol stated in the paper and prevents
    a silent change of denominator.
    """

    if len(objectives) != len(reference_objectives) or not objectives:
        raise ValidationProtocolError(
            "objective and reference vectors must have the same positive length"
        )
    values: List[float] = []
    for index, (objective, reference) in enumerate(
        zip(objectives, reference_objectives)
    ):
        try:
            objective = float(objective)
            reference = float(reference)
        except (TypeError, ValueError) as exc:
            raise ValidationProtocolError(
                f"non-numeric value at instance {index}"
            ) from exc
        if not math.isfinite(objective) or not math.isfinite(reference):
            raise ValidationProtocolError(
                f"non-finite value at instance {index}"
            )
        if reference <= float(epsilon):
            raise ValidationProtocolError(
                f"reference objective at instance {index} must be positive"
            )
        denominator = reference
        values.append(100.0 * (objective - reference) / denominator)
    return values


def select_validation_winner(
    records: Iterable[Dict[str, Any]],
    reference_objectives: Sequence[float],
    tie_tolerance_pp: float,
) -> Dict[str, Any]:
    """Score the frozen pool and deterministically select one eligible solver.

    A candidate is eligible only when its evaluator record declares success and
    supplies one finite objective for every validation instance.  Candidates
    within ``tie_tolerance_pp`` percentage points of the best score are tied;
    training rank, code hash, then persisted algorithm ID resolve the tie.
    """

    try:
        tolerance = float(tie_tolerance_pp)
    except (TypeError, ValueError) as exc:
        raise ValidationProtocolError("tie tolerance must be numeric") from exc
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValidationProtocolError("tie tolerance must be finite and non-negative")

    reference_values = [float(value) for value in reference_objectives]
    if not reference_values or any(not math.isfinite(v) for v in reference_values):
        raise ValidationProtocolError(
            "reference objectives must be a non-empty finite vector"
        )

    scored: List[Dict[str, Any]] = []
    for raw_record in records:
        record = dict(raw_record)
        algorithm_id = str(record.get("algorithm_id") or "")
        result = record.get("validation_result") or {}
        objectives = list(result.get("per_instance") or [])
        eligible = bool(result.get("success"))
        ineligibility_reason = None
        score = None

        if not algorithm_id:
            eligible = False
            ineligibility_reason = "missing algorithm_id"
        elif not eligible:
            ineligibility_reason = result.get("error") or "validation failure"
        elif len(objectives) != len(reference_values):
            eligible = False
            ineligibility_reason = (
                "incomplete validation vector: "
                f"expected {len(reference_values)}, got {len(objectives)}"
            )
        else:
            try:
                deviations = relative_deviations_pct(objectives, reference_values)
                score = float(sum(deviations) / len(deviations))
            except ValidationProtocolError as exc:
                eligible = False
                ineligibility_reason = str(exc)
                deviations = None
        if not eligible:
            deviations = None

        runtimes = [
            float(value)
            for value in (result.get("per_instance_runtime_s") or [])
            if value is not None
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        ]
        scored.append(
            {
                **record,
                "eligible": eligible,
                "validation_score_pct": score if eligible else None,
                "per_instance_deviation_pct": deviations if eligible else None,
                "median_validation_runtime_s": (
                    float(median(runtimes)) if runtimes else None
                ),
                "ineligibility_reason": (
                    None if eligible else ineligibility_reason
                ),
            }
        )

    eligible_records = [record for record in scored if record["eligible"]]
    if not eligible_records:
        return {
            "success": False,
            "selected_algorithm_id": None,
            "selected_score_pct": None,
            "tie_tolerance_pp": tolerance,
            "tied_algorithm_ids": [],
            "records": scored,
            "error": "No frozen pool member succeeded on every validation instance",
        }

    best_score = min(record["validation_score_pct"] for record in eligible_records)
    tied = [
        record
        for record in eligible_records
        if record["validation_score_pct"] <= best_score + tolerance
    ]

    def tie_key(record: Dict[str, Any]):
        training_rank = record.get("training_rank")
        try:
            training_rank = int(training_rank)
        except (TypeError, ValueError):
            training_rank = 2**31 - 1
        return (
            training_rank,
            str(record.get("code_sha256") or ""),
            str(record.get("algorithm_id") or ""),
        )

    selected = min(tied, key=tie_key)
    return {
        "success": True,
        "selected_algorithm_id": selected["algorithm_id"],
        "selected_score_pct": selected["validation_score_pct"],
        "tie_tolerance_pp": tolerance,
        "tied_algorithm_ids": [
            record["algorithm_id"] for record in sorted(tied, key=tie_key)
        ],
        "records": scored,
        "error": None,
    }
