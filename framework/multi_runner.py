# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Multi-run orchestration, checkpoint management, aggregation, and plotting.

This module contains the infrastructure that drives a complete ATLAS
experiment (one or more independent runs) and produces the multi-run
artifacts (multirun_results.json, repair_statistics.json,
multirun_summary.txt, convergence CSVs and PDFs).

Public entry point:
    run_multiple_runs(config, n_runs, base_seed, output_dir) -> dict

Kept separate from ``run_ATLAS.py`` so the user-facing entry point stays
minimal — only the ``ATLAS_config`` block and ``__main__`` driver.
"""

import os
import gc
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from typing import List, Dict, Any, Optional
from datetime import datetime as _dt
from dataclasses import asdict

from .atlas_config import ATLAS_config
from .atlas_search import ATLASSearch
from .validation_protocol import to_strict_json_value


_CHECKPOINT_VERSION = 6


# ============================================================================
# REPAIR STATISTICS HELPERS
# ============================================================================

_REPAIR_ERROR_CLASSES = (
    "memory_limit",
    "timeout",
    "partial_failure",
    "constraint_violation",
    "runtime_error",
    "unknown",
)


def _validation_ineligibility_group(record: Dict[str, Any]) -> str:
    """Return one stable, candidate-level group for a validation failure.

    Structured per-instance failure types take precedence because evaluator
    prose can contain candidate-specific tracebacks.  If no structured type is
    available, retain the first line of the selector's explicit reason.
    """

    result = record.get("validation_result") or {}
    failure_types = set()
    for item in result.get("per_instance_records") or []:
        if not isinstance(item, dict) or item.get("success"):
            continue
        failure_type = item.get("failure_type")
        if failure_type:
            failure_types.add(str(failure_type).strip().lower())
    for item in (result.get("instance_errors") or {}).values():
        if not isinstance(item, dict):
            continue
        failure_type = item.get("failure_type")
        if failure_type:
            failure_types.add(str(failure_type).strip().lower())
    if failure_types:
        return "instance_failure:" + "+".join(sorted(failure_types))

    reason = record.get("ineligibility_reason") or result.get("error")
    if reason:
        first_line = str(reason).strip().splitlines()[0]
        normalized = " ".join(first_line.split())
        if normalized:
            return normalized
    return "unspecified_validation_failure"


def _extract_validation_pool_audit(
    selection: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize the frozen validation pool without inferring missing records."""

    if (
        not isinstance(selection, dict)
        or ('records' not in selection and 'pool' not in selection)
    ):
        return {
            "available": False,
            "pool_size": None,
            "evaluated_count": None,
            "eligible_count": None,
            "ineligible_count": None,
            "unclassified_count": None,
            "ineligibility_reason_counts": {},
        }

    records = [
        record for record in (selection.get("records") or [])
        if isinstance(record, dict)
    ]
    persisted_pool = [
        item for item in (selection.get("pool") or [])
        if isinstance(item, dict)
    ]
    pool_size = max(len(records), len(persisted_pool))
    eligible_count = sum(record.get("eligible") is True for record in records)
    ineligible_records = [
        record for record in records if record.get("eligible") is False
    ]
    ineligible_count = len(ineligible_records)
    reason_counts = Counter(
        _validation_ineligibility_group(record) for record in ineligible_records
    )
    return {
        "available": True,
        "pool_size": pool_size,
        "evaluated_count": len(records),
        "eligible_count": eligible_count,
        "ineligible_count": ineligible_count,
        "unclassified_count": max(
            0, pool_size - eligible_count - ineligible_count
        ),
        "ineligibility_reason_counts": dict(sorted(reason_counts.items())),
    }


def _count_distribution(values: List[int]) -> Dict[str, int]:
    """Return a deterministic JSON-friendly histogram for integer counts."""

    counts = Counter(int(value) for value in values)
    return {str(value): counts[value] for value in sorted(counts)}


def _format_count_distribution(distribution: Dict[str, int]) -> str:
    """Render ``count -> number of runs`` compactly for text reports."""

    if not distribution:
        return "N/A"
    return ", ".join(
        f"{value} ({n_runs} run{'s' if n_runs != 1 else ''})"
        for value, n_runs in distribution.items()
    )


def _wilson_95_interval(successes: int, total: int) -> Optional[Dict[str, float]]:
    """Return the two-sided Wilson 95% interval for a binomial proportion."""

    n = int(total)
    k = int(successes)
    if n <= 0 or k < 0 or k > n:
        return None
    z = 1.9599639845
    z_squared = z * z
    proportion = k / n
    denominator = 1.0 + z_squared / n
    center = (proportion + z_squared / (2.0 * n)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / n
            + z_squared / (4.0 * n * n)
        )
        / denominator
    )
    return {
        "lower": max(0.0, center - half_width),
        "upper": min(1.0, center + half_width),
        "confidence_level": 0.95,
        "method": "Wilson score",
        "z": z,
    }


def _locked_test_status(outcome: Dict[str, Any]) -> str:
    """Classify a locked-test record without conflating missing and failed."""

    success = (
        outcome.get("success")
        if "success" in outcome else outcome.get("test_success")
    )
    if success:
        return "SUCCESS"
    attempted = (
        outcome.get("evaluation_attempted")
        if "evaluation_attempted" in outcome
        else outcome.get("test_evaluation_attempted")
    )
    state = str(
        outcome.get("evaluation_state")
        or outcome.get("test_evaluation_state")
        or ""
    ).lower()
    if attempted is False or state == "not_attempted":
        return "NOT ATTEMPTED"
    if attempted is True:
        return "FAILED"
    return "INTERRUPTED/UNKNOWN"


def _aggregate_validation_pool_audits(
    run_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-run validation-pool sizes, eligibility, and reasons."""

    available = [
        result for result in run_results
        if result.get("validation_pool_audit_available")
    ]
    pool_sizes = [
        int(result["validation_pool_size"]) for result in available
        if result.get("validation_pool_size") is not None
    ]
    eligible_counts = [
        int(result["validation_eligible_count"]) for result in available
        if result.get("validation_eligible_count") is not None
    ]
    ineligible_counts = [
        int(result["validation_ineligible_count"]) for result in available
        if result.get("validation_ineligible_count") is not None
    ]
    reason_totals = Counter()
    for result in available:
        for reason, count in (
            result.get("validation_ineligibility_reason_counts") or {}
        ).items():
            reason_totals[str(reason)] += int(count or 0)

    return {
        "runs_with_audit": len(available),
        "runs_without_audit": len(run_results) - len(available),
        "pool_size_values": pool_sizes,
        "eligible_count_values": eligible_counts,
        "ineligible_count_values": ineligible_counts,
        "pool_size_distribution": _count_distribution(pool_sizes),
        "eligible_count_distribution": _count_distribution(eligible_counts),
        "ineligible_count_distribution": _count_distribution(ineligible_counts),
        "total_pool_members": sum(pool_sizes),
        "total_eligible_candidates": sum(eligible_counts),
        "total_ineligible_candidates": sum(ineligible_counts),
        "ineligibility_reason_totals": dict(sorted(reason_totals.items())),
    }


def _aggregate_repair_stats(per_run_stats: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Sum per-class repair counters across runs.

    Each element of ``per_run_stats`` is the payload written by
    ``ATLASSearch._save_repair_statistics`` (optionally augmented with
    run-identification keys). Returns a dict with the same shape as the
    per-run payload, plus a ``n_runs`` count.
    """
    total_attempts = 0
    total_successes = 0
    by_class: Dict[str, Dict[str, int]] = {
        cls: {"attempts": 0, "successes": 0} for cls in _REPAIR_ERROR_CLASSES
    }
    for entry in per_run_stats or []:
        if not isinstance(entry, dict):
            continue
        total = entry.get("total") or {}
        total_attempts += int(total.get("attempts", 0) or 0)
        total_successes += int(total.get("successes", 0) or 0)
        for cls, bucket in (entry.get("by_class") or {}).items():
            if not isinstance(bucket, dict):
                continue
            target = by_class.setdefault(cls, {"attempts": 0, "successes": 0})
            target["attempts"] += int(bucket.get("attempts", 0) or 0)
            target["successes"] += int(bucket.get("successes", 0) or 0)

    by_class_out: Dict[str, Dict[str, Any]] = {}
    for cls, b in by_class.items():
        a = int(b.get("attempts", 0))
        s = int(b.get("successes", 0))
        by_class_out[cls] = {
            "attempts": a,
            "successes": s,
            "failures": max(0, a - s),
            "success_rate": (s / a) if a > 0 else None,
        }

    return {
        "n_runs": len(per_run_stats or []),
        "total": {
            "attempts": total_attempts,
            "successes": total_successes,
            "failures": max(0, total_attempts - total_successes),
            "success_rate": (
                (total_successes / total_attempts) if total_attempts > 0 else None
            ),
        },
        "by_class": by_class_out,
    }


# ============================================================================
# CHECKPOINT / RESUME HELPERS
# ============================================================================

def _save_experiment_checkpoint(
    config: ATLAS_config,
    n_runs: int,
    base_seed: int,
    current_run_index: int,
    completed_runs: List[Dict[str, Any]],
    run_dirs: List[str],
    all_training_fitness: List[float],
    all_test_fitness: List[float],
    all_test_outcomes: List[Dict[str, Any]],
    all_repair_stats: List[Dict[str, Any]],
    all_convergence: List,
    all_convergence_by_evaluated_alg: List,
    all_representatives: List,
    all_token_usage: List,
    total_repair_attempts: int,
    total_repair_successes: int,
    total_llm_calls: int,
    total_input_tokens: int,
    total_output_tokens: int,
    run_level_data: Optional[dict] = None,
):
    """Save a complete experiment checkpoint to a single atomic file.

    Everything (experiment state, config snapshot, run-level data with
    embedded archive) is written to ``checkpoint.json`` inside
    ``config.checkpoint_dir``.

    Using a single file guarantees full consistency — no multi-file sync
    issues.  Atomic write: tmp file → ``os.replace()`` to final path.
    """
    ckpt_dir = config.checkpoint_dir
    os.makedirs(ckpt_dir, exist_ok=True)

    # Config snapshot for validation on reload (best-effort)
    config_snapshot = None
    try:
        config_snapshot = asdict(config)
        if not getattr(config, 'validation_selection_enabled', True):
            config_snapshot['validation_set_seed'] = None
    except Exception:
        pass

    checkpoint = {
        '_checkpoint_version': _CHECKPOINT_VERSION,
        # Experiment parameters
        'n_runs': n_runs,
        'base_seed': base_seed,
        'training_seed': config.training_seed,
        'validation_seed': (
            getattr(config, 'validation_set_seed', 2025)
            if getattr(config, 'validation_selection_enabled', True) else None
        ),
        'test_seed': getattr(config, 'test_set_seed', 42),
        # Multi-run progress
        'current_run_index': current_run_index,
        'completed_runs': completed_runs,
        'run_dirs': run_dirs,
        # Aggregated statistics
        'all_training_fitness': all_training_fitness,
        'all_test_fitness': all_test_fitness,
        'all_test_outcomes': all_test_outcomes,
        'all_repair_stats': all_repair_stats,
        'all_convergence': all_convergence,
        'all_convergence_by_evaluated_alg': all_convergence_by_evaluated_alg,
        'all_representatives': all_representatives,
        'all_token_usage': all_token_usage,
        'total_repair_attempts': total_repair_attempts,
        'total_repair_successes': total_repair_successes,
        'total_llm_calls': total_llm_calls,
        'total_input_tokens': total_input_tokens,
        'total_output_tokens': total_output_tokens,
        # Run-level state with embedded archive (None between runs)
        'run_level_data': run_level_data,
        # Config snapshot
        'config_snapshot': config_snapshot,
    }

    # Single atomic write: tmp → os.replace()
    ckpt_path = os.path.join(ckpt_dir, 'checkpoint.json')
    tmp_path = ckpt_path + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(
            to_strict_json_value(checkpoint),
            f,
            indent=2,
            default=str,
            allow_nan=False,
        )
    os.replace(tmp_path, ckpt_path)


def _load_experiment_checkpoint(
    config: ATLAS_config,
    n_runs: int,
    base_seed: int,
) -> Optional[Dict[str, Any]]:
    """Load experiment checkpoint from the single ``checkpoint.json`` file.

    Accepts only the current schema and validates the complete experiment
    identity. Incompatible checkpoints are ignored rather than being silently
    mixed with the locked training-only selection protocol.

    Returns:
        Checkpoint dict if valid, None otherwise.
    """
    ckpt_dir = config.checkpoint_dir
    ckpt_path = os.path.join(ckpt_dir, 'checkpoint.json')

    if not os.path.exists(ckpt_path):
        # Clean up stale tmp file if the main checkpoint file is missing
        tmp_path = ckpt_path + '.tmp'
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return None

    try:
        with open(ckpt_path, 'r', encoding='utf-8') as f:
            state = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        print(f"[CHECKPOINT] Warning: could not read checkpoint: {e}")
        return None

    if not isinstance(state, dict):
        print(
            "[CHECKPOINT] Warning: checkpoint root must be a JSON object; "
            f"got {type(state).__name__}. Ignoring it."
        )
        return None

    def _reject(reasons: List[str]) -> None:
        print("[CHECKPOINT] WARNING: incompatible checkpoint ignored:")
        for reason in reasons:
            print(f"  - {reason}")
        print("[CHECKPOINT] A fresh experiment will start and replace it on save.")

    checkpoint_version = state.get('_checkpoint_version')
    if checkpoint_version != _CHECKPOINT_VERSION:
        _reject([
            "checkpoint schema "
            f"{checkpoint_version!r} is not release schema {_CHECKPOINT_VERSION}; "
            "older schemas may contain the retired test-aware selection protocol"
        ])
        return None

    mismatches = []
    identity_fields = {
        'n_runs': n_runs,
        'base_seed': base_seed,
        'training_seed': config.training_seed,
        'validation_seed': (
            getattr(config, 'validation_set_seed', 2025)
            if getattr(config, 'validation_selection_enabled', True) else None
        ),
        'test_seed': getattr(config, 'test_set_seed', 42),
    }
    for key, current_value in identity_fields.items():
        if state.get(key) != current_value:
            mismatches.append(
                f"{key}: saved={state.get(key)!r} vs current={current_value!r}"
            )

    config_snapshot = state.get('config_snapshot')
    if not isinstance(config_snapshot, dict):
        mismatches.append("complete config_snapshot is missing")
    else:
        try:
            current_snapshot = json.loads(json.dumps(asdict(config), default=str))
            if not getattr(config, 'validation_selection_enabled', True):
                current_snapshot['validation_set_seed'] = None
        except Exception as exc:
            current_snapshot = None
            mismatches.append(f"current config could not be serialized: {exc}")
        if current_snapshot is not None:
            # The per-run search seed changes as runs advance, and this flag
            # only controls whether loading is attempted. Neither belongs to
            # the immutable experiment identity.
            ignored_config_keys = {'seed', 'resume_from_checkpoint'}
            saved_keys = set(config_snapshot) - ignored_config_keys
            current_keys = set(current_snapshot) - ignored_config_keys
            if saved_keys != current_keys:
                missing = sorted(current_keys - saved_keys)
                extra = sorted(saved_keys - current_keys)
                if missing:
                    mismatches.append(f"config snapshot missing keys: {missing}")
                if extra:
                    mismatches.append(f"config snapshot has unexpected keys: {extra}")
            for key in sorted(saved_keys & current_keys):
                if key in ignored_config_keys:
                    continue
                if config_snapshot.get(key) != current_snapshot.get(key):
                    mismatches.append(
                        f"config.{key}: saved={config_snapshot.get(key)!r} "
                        f"vs current={current_snapshot.get(key)!r}"
                    )

    completed_runs = state.get('completed_runs')
    run_dirs = state.get('run_dirs')
    test_outcomes = state.get('all_test_outcomes')
    current_run_index = state.get('current_run_index')
    if not isinstance(completed_runs, list):
        mismatches.append("completed_runs is not a list")
        completed_runs = []
    if not isinstance(run_dirs, list):
        mismatches.append("run_dirs is not a list")
        run_dirs = []
    if not isinstance(test_outcomes, list):
        mismatches.append("all_test_outcomes is not a list")
        test_outcomes = []
    valid_current_index = not (
        isinstance(current_run_index, bool)
        or not isinstance(current_run_index, int)
        or not 0 <= current_run_index <= n_runs
    )
    if not valid_current_index:
        mismatches.append(f"invalid current_run_index={current_run_index!r}")
    elif len(completed_runs) != current_run_index:
        mismatches.append(
            "completed_runs length does not match current_run_index: "
            f"{len(completed_runs)} vs {current_run_index}"
        )
    if len(run_dirs) != len(completed_runs):
        mismatches.append(
            f"run_dirs length {len(run_dirs)} does not match completed runs "
            f"{len(completed_runs)}"
        )
    if len(test_outcomes) != len(completed_runs):
        mismatches.append(
            f"test outcome length {len(test_outcomes)} does not match completed "
            f"runs {len(completed_runs)}"
        )
    training_fitness = state.get('all_training_fitness')
    successful_test_fitness = state.get('all_test_fitness')
    if not isinstance(training_fitness, list):
        mismatches.append("all_training_fitness is not a list")
        training_fitness = []
    elif len(training_fitness) != len(completed_runs):
        mismatches.append(
            f"training fitness length {len(training_fitness)} does not match "
            f"completed runs {len(completed_runs)}"
        )
    if not isinstance(successful_test_fitness, list):
        mismatches.append("all_test_fitness is not a list")
        successful_test_fitness = []
    for field_name in (
        'all_repair_stats',
        'all_convergence',
        'all_convergence_by_evaluated_alg',
        'all_representatives',
        'all_token_usage',
    ):
        if not isinstance(state.get(field_name), list):
            mismatches.append(f"{field_name} is not a list")
    aggregate_element_types = {
        'all_repair_stats': dict,
        'all_convergence': list,
        'all_convergence_by_evaluated_alg': list,
        'all_representatives': dict,
        'all_token_usage': dict,
    }
    for field_name, expected_type in aggregate_element_types.items():
        values = state.get(field_name)
        if isinstance(values, list) and any(
            not isinstance(item, expected_type) for item in values
        ):
            mismatches.append(
                f"{field_name} contains a non-{expected_type.__name__} element"
            )
    for field_name in (
        'total_repair_attempts',
        'total_repair_successes',
        'total_llm_calls',
        'total_input_tokens',
        'total_output_tokens',
    ):
        value = state.get(field_name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            mismatches.append(f"{field_name} must be a non-negative integer")
    for index, result in enumerate(completed_runs):
        if not isinstance(result, dict):
            mismatches.append(f"completed run {index + 1} is not an object")
            continue
        expected_selection_set = (
            'validation'
            if getattr(config, 'validation_selection_enabled', True)
            else 'training'
        )
        if result.get('selection_set') != expected_selection_set:
            mismatches.append(
                f"completed run {index + 1} selection_set="
                f"{result.get('selection_set')!r}, expected {expected_selection_set!r}"
            )
        if result.get('test_used_for_selection') is not False:
            mismatches.append(
                        f"completed run {index + 1} lacks the locked no-test-selection protocol"
            )
        for counter_name in (
            'repair_attempts', 'repair_successes', 'total_llm_calls'
        ):
            counter = result.get(counter_name, 0)
            if (
                isinstance(counter, bool)
                or not isinstance(counter, int)
                or counter < 0
            ):
                mismatches.append(
                    f"completed run {index + 1} {counter_name} must be a "
                    "non-negative integer"
                )
        expected_run_number = index + 1
        expected_seed = base_seed + index
        if result.get('run_idx') != index:
            mismatches.append(
                f"completed run {expected_run_number} has run_idx={result.get('run_idx')!r}"
            )
        if result.get('run_number') != expected_run_number:
            mismatches.append(
                f"completed run ordering mismatch at position {expected_run_number}"
            )
        if result.get('atlas_seed') != expected_seed:
            mismatches.append(
                f"completed run {expected_run_number} has atlas_seed="
                f"{result.get('atlas_seed')!r}, expected {expected_seed}"
            )
        if index < len(run_dirs) and result.get('run_dir') != run_dirs[index]:
            mismatches.append(
                f"completed run {expected_run_number} run_dir is misaligned"
            )
        if index < len(test_outcomes):
            outcome = test_outcomes[index]
            if not isinstance(outcome, dict):
                mismatches.append(
                    f"test outcome {expected_run_number} is not an object"
                )
            else:
                if outcome.get('run_number') != expected_run_number:
                    mismatches.append(
                        f"test outcome {expected_run_number} run_number is misaligned"
                    )
                if outcome.get('atlas_seed') != expected_seed:
                    mismatches.append(
                        f"test outcome {expected_run_number} seed is misaligned"
                    )
                if outcome.get('algorithm_id') != result.get('best_algorithm_id'):
                    mismatches.append(
                        f"test outcome {expected_run_number} algorithm is misaligned"
                    )

    successful_outcomes = sum(
        1 for outcome in test_outcomes
        if isinstance(outcome, dict) and outcome.get('success')
    )
    if len(successful_test_fitness) != successful_outcomes:
        mismatches.append(
            f"successful test fitness length {len(successful_test_fitness)} does "
            f"not match successful outcomes {successful_outcomes}"
        )
    expected_training_fitness = [
        result.get('best_training_fitness')
        for result in completed_runs
        if isinstance(result, dict)
    ]
    if training_fitness != expected_training_fitness:
        mismatches.append(
            "all_training_fitness does not match the completed run records"
        )
    expected_test_fitness = [
        outcome.get('test_fitness')
        for outcome in test_outcomes
        if isinstance(outcome, dict) and outcome.get('success')
    ]
    if successful_test_fitness != expected_test_fitness:
        mismatches.append(
            "all_test_fitness does not match the successful test outcomes"
        )

    def _safe_completed_counter_sum(field_name: str) -> int:
        values = [
            result.get(field_name, 0)
            for result in completed_runs if isinstance(result, dict)
        ]
        return sum(
            value for value in values
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        )

    expected_counter_totals = {
        'total_repair_attempts': _safe_completed_counter_sum('repair_attempts'),
        'total_repair_successes': _safe_completed_counter_sum('repair_successes'),
        'total_llm_calls': _safe_completed_counter_sum('total_llm_calls'),
    }
    token_usage = state.get('all_token_usage')
    if isinstance(token_usage, list):
        for index, item in enumerate(token_usage):
            if not isinstance(item, dict):
                continue
            for counter_name in ('input_tokens', 'output_tokens', 'total_tokens'):
                counter = item.get(counter_name, 0)
                if (
                    isinstance(counter, bool)
                    or not isinstance(counter, int)
                    or counter < 0
                ):
                    mismatches.append(
                        f"all_token_usage[{index}].{counter_name} must be a "
                        "non-negative integer"
                    )
        expected_counter_totals['total_input_tokens'] = sum(
            item.get('input_tokens', 0)
            for item in token_usage
            if isinstance(item, dict)
            and isinstance(item.get('input_tokens', 0), int)
            and not isinstance(item.get('input_tokens', 0), bool)
            and item.get('input_tokens', 0) >= 0
        )
        expected_counter_totals['total_output_tokens'] = sum(
            item.get('output_tokens', 0)
            for item in token_usage
            if isinstance(item, dict)
            and isinstance(item.get('output_tokens', 0), int)
            and not isinstance(item.get('output_tokens', 0), bool)
            and item.get('output_tokens', 0) >= 0
        )
    for field_name, expected_value in expected_counter_totals.items():
        if state.get(field_name) != expected_value:
            mismatches.append(
                f"{field_name}={state.get(field_name)!r} does not match "
                f"completed data ({expected_value})"
            )

    run_level_data = state.get('run_level_data')
    if run_level_data is not None:
        if not isinstance(run_level_data, dict):
            mismatches.append("run_level_data is not an object")
        elif run_level_data.get('_run_checkpoint_version') != 4:
            mismatches.append("run-level checkpoint schema is not version 4")
        elif (
            valid_current_index
            and run_level_data.get('run_number') != current_run_index + 1
        ):
            mismatches.append(
                "in-progress run_number does not match current_run_index"
            )
        if isinstance(run_level_data, dict):
            for counter_name in (
                'iteration',
                'algorithm_generation_counter',
                'evaluated_alg_count',
                'llm_call_count',
            ):
                counter = run_level_data.get(counter_name)
                if (
                    isinstance(counter, bool)
                    or not isinstance(counter, int)
                    or counter < 0
                ):
                    mismatches.append(
                        f"run_level_data.{counter_name} must be a non-negative integer"
                    )
            if not isinstance(run_level_data.get('run_dir'), str) or not run_level_data.get('run_dir'):
                mismatches.append("run_level_data.run_dir must be a non-empty string")
            archive_data = run_level_data.get('archive_data')
            if not isinstance(archive_data, list) or not archive_data:
                mismatches.append("run_level_data.archive_data must be a non-empty list")
            elif any(not isinstance(item, dict) for item in archive_data):
                mismatches.append("run_level_data.archive_data contains a non-object")
            else:
                candidate_keys = {
                    'algorithm_name', 'description', 'python_code', 'iteration'
                }
                if any(not candidate_keys.issubset(item) for item in archive_data):
                    mismatches.append(
                        "run_level_data.archive_data contains an incomplete candidate"
                    )
            best_per_iteration = run_level_data.get('best_per_iteration_data')
            if not isinstance(best_per_iteration, list):
                mismatches.append("run_level_data.best_per_iteration_data is not a list")
            elif any(
                item is not None and (
                    not isinstance(item, dict)
                    or not {
                        'algorithm_name', 'description', 'python_code', 'iteration'
                    }.issubset(item)
                )
                for item in best_per_iteration
            ):
                mismatches.append(
                    "run_level_data.best_per_iteration_data contains an invalid candidate"
                )
            if not isinstance(run_level_data.get('token_tracker'), dict):
                mismatches.append("run_level_data.token_tracker is not an object")
            py_state = run_level_data.get('py_random_state')
            if not isinstance(py_state, (list, tuple)) or len(py_state) != 3:
                mismatches.append("run_level_data.py_random_state is malformed")
            np_state = run_level_data.get('np_random_state')
            if not isinstance(np_state, dict) or not {
                'kind', 'keys', 'pos', 'has_gauss', 'cached_gauss'
            }.issubset(np_state):
                mismatches.append("run_level_data.np_random_state is malformed")
        if current_run_index == n_runs:
            mismatches.append("run_level_data exists after all runs are complete")

    if mismatches:
        _reject(mismatches)
        return None

    print(f"\n{'='*80}")
    print(f"[CHECKPOINT] Found experiment checkpoint!")
    print(f"  Completed runs: {len(state.get('completed_runs', []))}/{state.get('n_runs', '?')}")
    has_run_data = state.get('run_level_data') is not None
    if has_run_data:
        rd = state['run_level_data']
        print(f"  In-progress run: iteration {rd.get('iteration', '?')}, Evaluated Algorithms {rd.get('evaluated_alg_count', '?')}")
    else:
        print(f"  No in-progress run (crashed between runs)")
    print(f"{'='*80}\n")

    return state


def _delete_experiment_checkpoint(config: ATLAS_config):
    """Delete only ATLAS checkpoint files, then remove the directory if empty."""
    ckpt_dir = config.checkpoint_dir
    removed_any = False
    for filename in ('checkpoint.json', 'checkpoint.json.tmp'):
        path = os.path.join(ckpt_dir, filename)
        if not os.path.isfile(path):
            continue
        try:
            os.remove(path)
            removed_any = True
        except Exception as e:
            print(f"[CHECKPOINT] Warning: could not delete {path}: {e}")
    try:
        # os.rmdir is intentionally non-recursive and succeeds only when the
        # configured directory contains no user or unrelated files.
        if os.path.isdir(ckpt_dir):
            os.rmdir(ckpt_dir)
    except OSError:
        pass
    if removed_any:
        print(
            "[CHECKPOINT] ATLAS checkpoint files deleted "
            f"(experiment completed successfully): {ckpt_dir}"
        )


def _load_representative_algorithms(csv_path: str) -> List[Dict[str, Any]]:
    """
    Load representative algorithms from a CSV file.
    
    Args:
        csv_path: Path to the representative_algorithms.csv file
        
    Returns:
        List of dictionaries, each representing an algorithm with fields:
        - rank: int
        - role: str (BEST or CLUSTER_BEST)
        - cluster: int or str ("-" for BEST)
        - algorithm_name: str
        - algorithm_id: str
        - problem_type: str
        - train_fitness: float or None
        - test_fitness: float or None
        - test_success: bool
    """
    representatives = []
    with open(csv_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rep = {
                'rank': int(row['Rank']),
                'role': row['Role'],
                'cluster': int(row['Cluster']) if row['Cluster'] not in ['-', 'N/A', ''] else None,
                'algorithm_name': row['Algorithm_Name'],
                'algorithm_id': row['Algorithm_ID'],
                'problem_type': row['Problem_Type'],
                'train_fitness': float(row['Train_Avg_Fitness']) if row['Train_Avg_Fitness'] not in ['N/A', ''] else None,
                'test_fitness': float(row['Test_Avg_Fitness']) if row['Test_Avg_Fitness'] not in ['N/A', ''] else None,
                'test_success': row['Test_Success'].lower() == 'yes',
            }
            representatives.append(rep)
    return representatives


def run_multiple_runs(
    config: ATLAS_config,
    n_runs: int = 3,
    base_seed: int = 42,
    output_dir: str = "./LOG"
) -> Dict[str, Any]:
    """
    Run the search multiple times and aggregate results.
    
    Args:
        config: Base configuration (seed will be modified per run)
        n_runs: Number of independent runs
        base_seed: Starting seed (each run uses base_seed + run_index)
        output_dir: Directory to save aggregated results
    
    Returns:
        Dictionary with aggregated statistics and per-run results
    
    Note:
        - training_seed remains CONSTANT across runs (same problem instances)
        - seed (search seed) changes per run: base_seed, base_seed+1, ...
        - validation_set_seed and test_set_seed remain CONSTANT across runs

    Each run freezes a training-derived repertoire, selects one validation-valid
    algorithm without test access, and evaluates that solver once on the locked
    primary test. Test outcomes never alter its identity or trigger fallback.
    """
    all_results = []
    # MAIN: validation-selected frozen algorithm evaluated once on locked test.
    # Fitness contains successful test values only for numeric aggregation;
    # all_test_outcomes is aligned one-to-one with runs and retains failures.
    all_test_fitness = []
    all_test_outcomes = []
    all_training_fitness = []
    all_convergence = []  # Per-iteration
    all_convergence_by_evaluated_alg = []  # Primary convergence tracked by evaluated algorithms
    all_representatives = []  # Store representative algorithms from each run
    run_dirs = []
    
    # Track statistics (summed across all runs)
    total_repair_attempts = 0
    total_repair_successes = 0
    # Per-class repair counters aggregated across all runs (built from each
    # run's repair_statistics.json so the granular breakdown survives crashes
    # and resumes via the multi-run checkpoint).
    all_repair_stats: List[Dict[str, Any]] = []
    total_llm_calls = 0
    
    # Token usage tracking (for OpenAI and Azure)
    all_token_usage = []  # List of {input_tokens, output_tokens, total_tokens} per run
    total_input_tokens = 0
    total_output_tokens = 0
    
    # ========== CHECKPOINT RESUME CHECK ==========
    _start_run_idx = 0
    _resume_run_data = None  # Will hold run-level checkpoint data if mid-run resume

    if getattr(config, 'enable_checkpointing', True):
        # If resume is disabled, delete any stale checkpoint and start fresh
        if not getattr(config, 'resume_from_checkpoint', True):
            _delete_experiment_checkpoint(config)
            print("[CHECKPOINT] resume_from_checkpoint=False — starting fresh")
            ckpt = None
        else:
            ckpt = _load_experiment_checkpoint(config, n_runs, base_seed)
        if ckpt is not None:
            # Restore experiment-level state
            _start_run_idx = ckpt.get('current_run_index', 0)
            all_results = ckpt.get('completed_runs', [])
            run_dirs = ckpt.get('run_dirs', [])
            all_training_fitness = ckpt.get('all_training_fitness', [])
            all_test_fitness = ckpt.get('all_test_fitness', [])
            all_test_outcomes = ckpt.get('all_test_outcomes', [])
            all_convergence = ckpt.get('all_convergence', [])
            all_convergence_by_evaluated_alg = ckpt.get('all_convergence_by_evaluated_alg', [])
            all_representatives = ckpt.get('all_representatives', [])
            all_token_usage = ckpt.get('all_token_usage', [])
            total_repair_attempts = ckpt.get('total_repair_attempts', 0)
            total_repair_successes = ckpt.get('total_repair_successes', 0)
            all_repair_stats = ckpt.get('all_repair_stats', []) or []
            total_llm_calls = ckpt.get('total_llm_calls', 0)
            total_input_tokens = ckpt.get('total_input_tokens', 0)
            total_output_tokens = ckpt.get('total_output_tokens', 0)
            _resume_run_data = ckpt.get('run_level_data')  # None if crashed between runs

            print(f"[CHECKPOINT] Restored experiment state: "
                  f"{len(all_results)} completed runs, resuming from run index {_start_run_idx}")

    print(f"\n{'='*80}")
    print(f"MULTI-RUN EXPERIMENT: {n_runs} runs")
    print(f"  Base seed: {base_seed}")
    print(f"  Training seed: {config.training_seed} (constant across runs)")
    print(
        f"  Validation seed: {getattr(config, 'validation_set_seed', 2025)} "
        "(constant across runs)"
    )
    print(
        f"  Test seed: {getattr(config, 'test_set_seed', 42)} "
        "(constant across runs)"
    )
    if _start_run_idx > 0 or _resume_run_data is not None:
        print(f"  ** RESUMING from run index {_start_run_idx} (checkpoint detected) **")
    print(f"{'='*80}")
    
    for run_idx in range(n_runs):
        # Skip already-completed runs
        if run_idx < _start_run_idx:
            continue

        run_seed = base_seed + run_idx
        run_number = run_idx + 1  # 1-indexed run number
        print(f"\n{'='*80}")
        print(f"RUN {run_number}/{n_runs} (atlas_seed={run_seed})")
        print(f"{'='*80}\n")
        
        # Update seed for this run (search randomness only)
        config.seed = run_seed
        
        # Determine if this run should be resumed mid-iteration
        _this_run_resume_data = None
        if _resume_run_data is not None and run_idx == _start_run_idx:
            _this_run_resume_data = _resume_run_data
            _resume_run_data = None  # Consume it so subsequent runs start fresh

        # Run search (creates fresh state each time, pass run_number for tracking)
        atlas = ATLASSearch(config, run_number=run_number, total_runs=n_runs)

        # Build checkpoint callback (called after each iteration inside run())
        def _make_checkpoint_callback(_run_idx, _n_runs, _base_seed):
            """Create a closure that captures current experiment state."""
            def _callback(evo_instance):
                run_data = evo_instance._get_run_checkpoint_data()
                _save_experiment_checkpoint(
                    config=config,
                    n_runs=_n_runs,
                    base_seed=_base_seed,
                    current_run_index=_run_idx,
                    completed_runs=all_results,
                    run_dirs=run_dirs,
                    all_training_fitness=all_training_fitness,
                    all_test_fitness=all_test_fitness,
                    all_test_outcomes=all_test_outcomes,
                    all_repair_stats=all_repair_stats,
                    all_convergence=all_convergence,
                    all_convergence_by_evaluated_alg=all_convergence_by_evaluated_alg,
                    all_representatives=all_representatives,
                    all_token_usage=all_token_usage,
                    total_repair_attempts=total_repair_attempts,
                    total_repair_successes=total_repair_successes,
                    total_llm_calls=total_llm_calls,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    run_level_data=run_data,
                )
            return _callback

        ckpt_callback = None
        if getattr(config, 'enable_checkpointing', True):
            ckpt_callback = _make_checkpoint_callback(run_idx, n_runs, base_seed)

        best = atlas.run(
            resume_data=_this_run_resume_data,
            checkpoint_callback=ckpt_callback,
        )  # cleanup() is called internally at the end of run()

        # ===== Load the canonical validation-selected algorithm =====
        # Test success or objective value never changes this frozen identity.
        best_found_path = os.path.join(atlas.run_dir, 'best_found_algorithm.json')
        bf_data = None
        if os.path.exists(best_found_path):
            try:
                with open(best_found_path, 'r', encoding='utf-8') as f:
                    bf_data = json.load(f)
            except Exception as _e:
                print(f"[Warning] Could not read best_found_algorithm.json: {_e}")

        def _avg(payload, set_name):
            try:
                v = payload[set_name]['avg_cost']
                return float(v) if v is not None else None
            except Exception:
                return None

        def _test_outcome(payload):
            test = (payload or {}).get('test', {}) or {}
            avg = test.get('avg_cost')
            success_value = test.get('success')
            try:
                avg_value = float(avg) if avg is not None else None
                if avg_value is not None and not np.isfinite(avg_value):
                    avg_value = None
            except (TypeError, ValueError):
                avg_value = None
            # Backward compatibility for old result files that had no explicit
            # success flag: a finite stored test average implied success.
            declared_success = (
                avg_value is not None if success_value is None else bool(success_value)
            )
            success = declared_success and avg_value is not None
            error = test.get('error')
            if declared_success and not success:
                error = (
                    "Malformed successful test outcome: a finite test average "
                    "was not available"
                )
            evaluation_state = test.get('evaluation_state', 'completed')
            evaluation_attempted = test.get('evaluation_attempted')
            if evaluation_attempted not in (True, False, None):
                evaluation_attempted = None
            if 'evaluation_attempted' not in test:
                evaluation_attempted = (
                    None if evaluation_state == 'interrupted' else True
                )
            if evaluation_attempted is None:
                attempted_count = None
                submitted_count = None
                observed_count = None
            else:
                attempted_count = int(
                    test.get(
                        'n_instances_attempted',
                        test.get('n_instances', 0),
                    ) or 0
                )
                submitted_count = int(
                    test.get('n_instances_submitted', attempted_count) or 0
                )
                observed_count = int(
                    test.get('n_instances_observed', attempted_count) or 0
                )
            try:
                mean_deviation = (
                    float(test['mean_deviation_pct'])
                    if success and test.get('mean_deviation_pct') is not None
                    else None
                )
                if mean_deviation is not None and not np.isfinite(mean_deviation):
                    mean_deviation = None
            except (TypeError, ValueError):
                mean_deviation = None
            return {
                'success': success,
                'test_fitness': avg_value if success else None,
                'mean_deviation_pct': mean_deviation,
                'error': None if success else (error or 'Unknown test evaluation failure'),
                'evaluation_state': evaluation_state,
                'evaluation_attempted': evaluation_attempted,
                'n_instances_succeeded': int(test.get('n_instances', 0) or 0),
                'n_instances_attempted': attempted_count,
                'n_instances_submitted': submitted_count,
                'n_instances_observed': observed_count,
                'per_instance': list(test.get('per_instance') or []),
                'per_instance_runtime_s': list(
                    test.get('per_instance_runtime_s') or []
                ),
                'per_instance_deviation_pct': list(
                    test.get('per_instance_deviation_pct') or []
                ),
                'instance_errors': dict(test.get('instance_errors') or {}),
            }

        canonical = atlas.final_run_outcome
        if isinstance(canonical, dict):
            selection_success = bool(canonical.get('selection_success'))
            tb_name = canonical.get('selected_algorithm_name')
            tb_id = canonical.get('selected_algorithm_id')
            tb_code_sha256 = canonical.get('selected_code_sha256')
            tb_train_fit = canonical.get('selected_training_fitness')
            validation_score = canonical.get('selected_validation_score_pct')
            selection_set = canonical.get('selection_set') or (
                'validation'
                if getattr(config, 'validation_selection_enabled', True)
                else 'training'
            )
            test_outcome = _test_outcome({'test': canonical.get('test') or {}})
        elif bf_data is not None and bf_data.get('schema_version') == 4:
            selected_payload = bf_data.get('selected_algorithm') or {}
            selection_success = bool(
                bf_data.get('selection_success') and selected_payload
            )
            tb_name = selected_payload.get('algorithm_name') if selection_success else None
            tb_id = selected_payload.get('algorithm_id') if selection_success else None
            tb_code_sha256 = (
                selected_payload.get('code_sha256') if selection_success else None
            )
            tb_train_fit = _avg(selected_payload, 'training') if selection_success else None
            validation_score = (
                (selected_payload.get('validation') or {}).get('score_pct')
                if selection_success else None
            )
            selection_set = (
                (selected_payload.get('selection') or {}).get('selected_on')
                or (
                    'validation'
                    if getattr(config, 'validation_selection_enabled', True)
                    else 'training'
                )
            )
            test_outcome = _test_outcome({'test': bf_data.get('test') or {}})
        elif bf_data is not None:
            # Legacy release artifact: preserve readability without labelling it
            # as a result from the new validation protocol.
            mb = bf_data.get('best_on_training_set', {}) or {}
            selection_success = bool(mb)
            tb_name = mb.get(
                'algorithm_name', getattr(best, 'algorithm_name', None)
            )
            tb_id = mb.get(
                'algorithm_id', best.get_id() if best is not None else None
            )
            tb_code_sha256 = mb.get('code_sha256')
            tb_train_fit = _avg(mb, 'training')
            validation_score = None
            selection_set = 'training'
            test_outcome = _test_outcome(mb)
        else:
            selection_success = False
            tb_name = None
            tb_id = None
            tb_code_sha256 = None
            tb_train_fit = None
            validation_score = None
            selection_set = (
                'validation'
                if getattr(config, 'validation_selection_enabled', True)
                else 'training'
            )
            test_outcome = {
                'success': False,
                'test_fitness': None,
                'mean_deviation_pct': None,
                'error': 'best_found_algorithm.json was not available',
                'evaluation_state': 'missing',
                'evaluation_attempted': None,
                'n_instances_succeeded': 0,
                'n_instances_attempted': None,
                'n_instances_submitted': None,
                'n_instances_observed': None,
                'per_instance': [],
                'per_instance_runtime_s': [],
                'per_instance_deviation_pct': [],
                'instance_errors': {},
            }

        validation_enabled = getattr(
            config, 'validation_selection_enabled', True
        )

        # Preserve validation-pool eligibility as a first-class run outcome.
        # The live search state is authoritative; the canonical run artifact is
        # the recovery source for completed or reloaded runs.
        validation_selection_payload = getattr(
            atlas, '_validation_selection', None
        )
        validation_pool_audit_source = 'atlas._validation_selection'
        if not isinstance(validation_selection_payload, dict):
            validation_selection_payload = (
                (bf_data or {}).get('validation_selection')
                if isinstance(bf_data, dict) else None
            )
            validation_pool_audit_source = 'best_found_algorithm.json'
        validation_pool_audit = _extract_validation_pool_audit(
            validation_selection_payload if validation_enabled else None
        )
        if not validation_pool_audit['available']:
            validation_pool_audit_source = None

        # Collect results BEFORE deleting atlas object.
        run_result = {
            'run_idx': run_idx,
            'run_number': run_number,
            'atlas_seed': run_seed,
            'run_dir': atlas.run_dir,
            # MAIN identity is frozen by the configured selection stage before
            # primary test access.
            'selection_success': selection_success,
            'best_algorithm_name': tb_name,
            'best_algorithm_id': tb_id,
            'best_code_sha256': tb_code_sha256,
            'best_training_fitness': tb_train_fit,
            'best_validation_score_pct': validation_score,
            'selection_set': selection_set,
            'test_used_for_selection': False,
            'validation_pool_audit_available': validation_pool_audit['available'],
            'validation_pool_audit_source': validation_pool_audit_source,
            'validation_pool_size': validation_pool_audit['pool_size'],
            'validation_candidates_evaluated': validation_pool_audit[
                'evaluated_count'
            ],
            'validation_eligible_count': validation_pool_audit['eligible_count'],
            'validation_ineligible_count': validation_pool_audit[
                'ineligible_count'
            ],
            'validation_unclassified_count': validation_pool_audit[
                'unclassified_count'
            ],
            'validation_ineligibility_reason_counts': validation_pool_audit[
                'ineligibility_reason_counts'
            ],
            'validation_selection_error': (
                validation_selection_payload.get('error')
                if isinstance(validation_selection_payload, dict) else None
            ),
            'test_success': test_outcome['success'],
            'test_fitness': test_outcome['test_fitness'],
            'test_mean_deviation_pct': test_outcome['mean_deviation_pct'],
            'test_error': test_outcome['error'],
            'test_evaluation_state': test_outcome['evaluation_state'],
            'test_evaluation_attempted': test_outcome['evaluation_attempted'],
            'test_instances_succeeded': test_outcome['n_instances_succeeded'],
            'test_instances_attempted': test_outcome['n_instances_attempted'],
            'test_instances_submitted': test_outcome['n_instances_submitted'],
            'test_instances_observed': test_outcome['n_instances_observed'],
            'test_per_instance': test_outcome['per_instance'],
            'test_per_instance_runtime_s': test_outcome['per_instance_runtime_s'],
            'test_per_instance_deviation_pct': test_outcome[
                'per_instance_deviation_pct'
            ],
            'test_instance_errors': test_outcome['instance_errors'],
            # Repair statistics for this run
            'repair_attempts': atlas.repair_attempts,
            'repair_successes': atlas.repair_successes,
            # Operator count for this run
            'total_llm_calls': atlas.llm_call_count,
        }
        run_dirs.append(atlas.run_dir)

        # Track statistics (summed across runs)
        total_repair_attempts += atlas.repair_attempts
        total_repair_successes += atlas.repair_successes
        total_llm_calls += atlas.llm_call_count

        # Load per-run repair statistics (granular by error class)
        repair_stats_path = os.path.join(atlas.run_dir, 'repair_statistics.json')
        if os.path.exists(repair_stats_path):
            try:
                with open(repair_stats_path, 'r', encoding='utf-8') as f:
                    rs_payload = json.load(f)
                run_result['repair_statistics'] = rs_payload
                all_repair_stats.append({
                    'run_number': run_number,
                    'atlas_seed': run_seed,
                    'run_dir': atlas.run_dir,
                    **rs_payload,
                })
            except Exception as _e:
                print(f"[Warning] Could not read repair_statistics.json: {_e}")

        # ----- MAIN aggregates: validation-selected algorithm -----
        # Keep one aligned training-fitness entry per run; failed validation
        # selections contribute None rather than being silently omitted.
        all_training_fitness.append(tb_train_fit)
        if test_outcome['success'] and test_outcome['test_fitness'] is not None:
            all_test_fitness.append(test_outcome['test_fitness'])
        all_test_outcomes.append({
            'run_number': run_number,
            'atlas_seed': run_seed,
            'algorithm_id': tb_id,
            'algorithm_name': tb_name,
            **test_outcome,
        })
        
        # Collect token usage from dedicated token_usage.json
        token_usage_path = os.path.join(atlas.run_dir, 'token_usage.json')
        if os.path.exists(token_usage_path):
            with open(token_usage_path, 'r') as f:
                token_usage = json.load(f)
            if token_usage and token_usage.get('total_tokens', 0) > 0:
                run_result['token_usage'] = token_usage
                all_token_usage.append(token_usage)
                total_input_tokens += token_usage.get('input_tokens', 0)
                total_output_tokens += token_usage.get('output_tokens', 0)
        
        # Load convergence data
        convergence_path = os.path.join(atlas.run_dir, 'convergence_data.json')
        if os.path.exists(convergence_path):
            with open(convergence_path, 'r') as f:
                conv_data = json.load(f)
                # Per-iteration convergence
                run_result['convergence'] = conv_data.get('best_obj_val_history', [])
                all_convergence.append(run_result['convergence'])
                # Primary convergence tracked by evaluated algorithms
                run_result['convergence_by_evaluated_alg'] = conv_data.get('convergence_history', [])
                run_result['total_evaluated_alg'] = conv_data.get('metadata', {}).get('total_evaluated_alg', 0)
                # Collect for multi-run aggregation
                if run_result['convergence_by_evaluated_alg']:
                    all_convergence_by_evaluated_alg.append(run_result['convergence_by_evaluated_alg'])

        # NOTE: per-run representative_algorithms.csv was retired. The same
        # information is preserved in Final_archive_representatives/<problem>/<run_id>/.
        # Multi-run aggregation no longer ships representative_algorithms_all_runs.json.
        
        all_results.append(run_result)

        # ----- Per-run summary: identity is frozen before primary test -----
        print(
            f"\n[Run {run_idx + 1}] === MAIN "
            f"(selected on {selection_set}; locked test) ==="
        )
        print(f"[Run {run_idx + 1}]   Selection success: {selection_success}")
        print(
            f"[Run {run_idx + 1}]   Algorithm:        "
            f"{tb_name if selection_success and tb_name else 'NOT SELECTED'}"
        )
        if not selection_success:
            print(
                f"[Run {run_idx + 1}]   Selection failure: "
                f"{run_result['validation_selection_error'] or 'No eligible validation candidate'}"
            )
        if run_result['validation_pool_audit_available']:
            print(
                f"[Run {run_idx + 1}]   Validation pool:  "
                f"{run_result['validation_pool_size']} candidates; "
                f"{run_result['validation_eligible_count']} eligible; "
                f"{run_result['validation_ineligible_count']} ineligible"
            )
            for reason, count in (
                run_result['validation_ineligibility_reason_counts'].items()
            ):
                print(
                    f"[Run {run_idx + 1}]     Ineligible [{reason}]: {count}"
                )
        if tb_train_fit is not None:
            print(f"[Run {run_idx + 1}]   Training Objective Value: {tb_train_fit:.4f}")
        if validation_score is not None:
            print(
                f"[Run {run_idx + 1}]   Validation relative deviation: "
                f"{validation_score:.4f}%"
            )
        if run_result['test_success']:
            if run_result.get('test_mean_deviation_pct') is not None:
                print(
                    f"[Run {run_idx + 1}]   Test relative deviation: "
                    f"{run_result['test_mean_deviation_pct']:.4f}%"
                )
            print(f"[Run {run_idx + 1}]   Test Objective Value:     {run_result['test_fitness']:.4f}")
        else:
            print(
                f"[Run {run_idx + 1}]   Test evaluation: "
                f"{_locked_test_status(test_outcome)}"
            )
            print(f"[Run {run_idx + 1}]   Outcome detail: {run_result['test_error']}")
            for instance_idx, info in sorted(
                run_result['test_instance_errors'].items(), key=lambda item: str(item[0])
            ):
                if not isinstance(info, dict):
                    info = {'error': str(info)}
                print(
                    f"[Run {run_idx + 1}]     Test instance {instance_idx}: "
                    f"{info.get('error', 'Unknown error')}"
                )
        
        # Save checkpoint between runs (run completed, no run-level data)
        if getattr(config, 'enable_checkpointing', True):
            try:
                _save_experiment_checkpoint(
                    config=config,
                    n_runs=n_runs,
                    base_seed=base_seed,
                    current_run_index=run_idx + 1,  # Next run to execute
                    completed_runs=all_results,
                    run_dirs=run_dirs,
                    all_training_fitness=all_training_fitness,
                    all_test_fitness=all_test_fitness,
                    all_test_outcomes=all_test_outcomes,
                    all_repair_stats=all_repair_stats,
                    all_convergence=all_convergence,
                    all_convergence_by_evaluated_alg=all_convergence_by_evaluated_alg,
                    all_representatives=all_representatives,
                    all_token_usage=all_token_usage,
                    total_repair_attempts=total_repair_attempts,
                    total_repair_successes=total_repair_successes,
                    total_llm_calls=total_llm_calls,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    run_level_data=None,  # Between runs — no active run
                )
                print(f"[CHECKPOINT] Saved between-run checkpoint (completed run {run_idx + 1}/{n_runs})")
            except Exception as _ckpt_err:
                print(f"[CHECKPOINT] Warning: between-run checkpoint save failed: {_ckpt_err}")

        # Explicit cleanup to ensure complete isolation between runs
        del atlas
        del best
        gc.collect()
    
    # Compute aggregate statistics
    print(f"\n{'='*80}")
    print(f"MULTI-RUN SUMMARY ({n_runs} runs)")
    print(f"{'='*80}")
    
    test_success_count = sum(1 for outcome in all_test_outcomes if outcome.get('success'))
    test_failure_count = len(all_test_outcomes) - test_success_count
    test_attempt_failure_count = sum(
        1 for outcome in all_test_outcomes
        if outcome.get('evaluation_attempted') is True
        and not outcome.get('success')
    )
    test_not_attempted_count = sum(
        1 for outcome in all_test_outcomes
        if outcome.get('evaluation_attempted') is False
    )
    test_attempt_count = sum(
        1 for outcome in all_test_outcomes
        if outcome.get('evaluation_attempted') is True
    )
    test_unknown_attempt_count = sum(
        1 for outcome in all_test_outcomes
        if outcome.get('evaluation_attempted') is None
    )
    test_interrupted_count = sum(
        1 for outcome in all_test_outcomes
        if outcome.get('evaluation_state') == 'interrupted'
    )
    aligned_test_values = [
        outcome.get('test_fitness') if outcome.get('success') else None
        for outcome in all_test_outcomes
    ]
    aligned_test_deviations = [
        outcome.get('mean_deviation_pct') if outcome.get('success') else None
        for outcome in all_test_outcomes
    ]
    aligned_validation_scores = [
        result.get('best_validation_score_pct')
        if result.get('selection_success') else None
        for result in all_results
    ]
    selection_success_count = sum(
        1 for result in all_results if result.get('selection_success')
    )
    validation_pool_summary = _aggregate_validation_pool_audits(all_results)

    stats = {
        'n_runs': n_runs,
        'base_seed': base_seed,
        'training_seed': config.training_seed,
        'validation_seed': (
            getattr(config, 'validation_set_seed', 2025)
            if getattr(config, 'validation_selection_enabled', True) else None
        ),
        'test_seed': getattr(config, 'test_set_seed', 42),
        'atlas_seeds': [base_seed + i for i in range(n_runs)],
        'selection_summary': {
            'successful_runs': selection_success_count,
            'failed_runs': len(all_results) - selection_success_count,
            'success_rate': (
                selection_success_count / len(all_results) if all_results else None
            ),
            'success_rate_wilson_95': _wilson_95_interval(
                selection_success_count, len(all_results)
            ),
        },
        'validation_pool_summary': validation_pool_summary,
        # Training fitness of the validation-selected identity, aligned by run.
        'best_training_obj_values': all_training_fitness,
        'best_validation_score_pct_values': aligned_validation_scores,
        # Aligned with run order; failed evaluations are explicit None values.
        'best_test_obj_values': aligned_test_values,
        'best_test_obj_values_successful_only': all_test_fitness,
        'test_mean_deviation_pct_values': aligned_test_deviations,
        'test_outcomes': all_test_outcomes,
        'test_evaluation_summary': {
            'outcome_runs': len(all_test_outcomes),
            'attempted_runs': test_attempt_count,
            'unknown_attempt_runs': test_unknown_attempt_count,
            'interrupted_runs': test_interrupted_count,
            'successful_runs': test_success_count,
            'attempted_failed_runs': test_attempt_failure_count,
            'not_attempted_runs': test_not_attempted_count,
            # This first estimand includes selection failures, test setup
            # failures, and interrupted/unknown outcomes. It is deployable-run
            # yield, not conditional algorithm validity on an attempted test.
            'end_to_end_deployable_runs': test_success_count,
            'end_to_end_non_deployable_or_unknown_runs': (
                len(all_results) - test_success_count
            ),
            'end_to_end_denominator_runs': len(all_results),
            'end_to_end_denominator': 'all completed synthesis runs',
            'end_to_end_deployable_yield': (
                test_success_count / len(all_results)
                if all_results else None
            ),
            'end_to_end_deployable_yield_wilson_95': _wilson_95_interval(
                test_success_count, len(all_results)
            ),
            # Conditional locked-test validity excludes runs with no known
            # attempted test outcome; those counts remain explicit above.
            'conditional_known_outcome_runs': test_attempt_count,
            'conditional_valid_runs': test_success_count,
            'conditional_invalid_runs': test_attempt_failure_count,
            'conditional_validity_rate': (
                test_success_count / test_attempt_count
                if test_attempt_count else None
            ),
            'conditional_validity_wilson_95': _wilson_95_interval(
                test_success_count, test_attempt_count
            ),
        },
        # Repair statistics (summed across all runs)
        'total_repair_attempts': total_repair_attempts,
        'total_repair_successes': total_repair_successes,
        'total_repair_failures': total_repair_attempts - total_repair_successes,
        'repair_statistics_aggregate': _aggregate_repair_stats(all_repair_stats),
        'repair_statistics_per_run': all_repair_stats,
        # Operator call statistics (summed across all runs)
        'total_llm_calls': total_llm_calls,
        # Token usage statistics (OpenAI and Azure)
        'token_usage': {
            'per_run': all_token_usage,
            'total_input_tokens': total_input_tokens,
            'total_output_tokens': total_output_tokens,
            'total_tokens': total_input_tokens + total_output_tokens,
            'avg_input_tokens': total_input_tokens / len(all_token_usage) if all_token_usage else 0,
            'avg_output_tokens': total_output_tokens / len(all_token_usage) if all_token_usage else 0,
            'avg_total_tokens': (total_input_tokens + total_output_tokens) / len(all_token_usage) if all_token_usage else 0,
        } if all_token_usage else None,
    }

    # Training-objective statistics for validation-selected runs only.
    finite_training_fitness = [
        float(value) for value in all_training_fitness
        if value is not None and np.isfinite(float(value))
    ]
    if finite_training_fitness:
        stats['best_training_obj_val_mean'] = float(np.mean(finite_training_fitness))
        stats['best_training_obj_val_std'] = float(np.std(finite_training_fitness))
        stats['best_training_obj_val_se'] = (
            float(np.std(finite_training_fitness, ddof=1) / np.sqrt(len(finite_training_fitness)))
            if len(finite_training_fitness) > 1 else None
        )
        stats['best_training_obj_val_min'] = float(np.min(finite_training_fitness))
        stats['best_training_obj_val_max'] = float(np.max(finite_training_fitness))
    else:
        stats['best_training_obj_val_mean'] = None
        stats['best_training_obj_val_std'] = None
        stats['best_training_obj_val_se'] = None
        stats['best_training_obj_val_min'] = None
        stats['best_training_obj_val_max'] = None

    # Numeric test statistics are explicitly success-conditioned. Failure
    # counts and reasons remain in test_evaluation_summary/test_outcomes.
    if all_test_fitness:
        stats['best_test_obj_val_mean'] = float(np.mean(all_test_fitness))
        stats['best_test_obj_val_std'] = float(np.std(all_test_fitness))
        stats['best_test_obj_val_se'] = (
            float(np.std(all_test_fitness, ddof=1) / np.sqrt(len(all_test_fitness)))
            if len(all_test_fitness) > 1 else None
        )
        stats['best_test_obj_val_min'] = float(np.min(all_test_fitness))
        stats['best_test_obj_val_max'] = float(np.max(all_test_fitness))
    else:
        stats['best_test_obj_val_mean'] = None
        stats['best_test_obj_val_std'] = None
        stats['best_test_obj_val_se'] = None
        stats['best_test_obj_val_min'] = None
        stats['best_test_obj_val_max'] = None

    finite_validation_scores = [
        float(value) for value in aligned_validation_scores
        if value is not None and np.isfinite(float(value))
    ]
    finite_test_deviations = [
        float(value) for value in aligned_test_deviations
        if value is not None and np.isfinite(float(value))
    ]
    stats['validation_score_pct_mean'] = (
        float(np.mean(finite_validation_scores))
        if finite_validation_scores else None
    )
    stats['validation_score_pct_std'] = (
        float(np.std(finite_validation_scores))
        if finite_validation_scores else None
    )
    stats['validation_score_pct_se'] = (
        float(np.std(finite_validation_scores, ddof=1) / np.sqrt(len(finite_validation_scores)))
        if len(finite_validation_scores) > 1 else None
    )
    stats['test_mean_deviation_pct_mean'] = (
        float(np.mean(finite_test_deviations))
        if finite_test_deviations else None
    )
    stats['test_mean_deviation_pct_std'] = (
        float(np.std(finite_test_deviations))
        if finite_test_deviations else None
    )
    stats['test_mean_deviation_pct_se'] = (
        float(np.std(finite_test_deviations, ddof=1) / np.sqrt(len(finite_test_deviations)))
        if len(finite_test_deviations) > 1 else None
    )

    # ----- Optional secondary cross-run deployment artifact -----
    # Independent synthesis runs remain the repeated-generation units. If a user
    # needs one deployable solver after all runs, apply the same prespecified
    # validation tolerance without consulting any test outcome.
    validation_eligible_runs = [
        r for r in all_results
        if r.get('selection_success')
        and r.get('best_validation_score_pct') is not None
    ]
    best_overall_run = None
    cross_run_tied = []
    if validation_eligible_runs:
        cross_run_min = min(
            float(run['best_validation_score_pct'])
            for run in validation_eligible_runs
        )
        cross_run_tolerance = float(
            getattr(config, 'validation_tie_tolerance_pp', 0.0)
        )
        cross_run_tied = [
            run for run in validation_eligible_runs
            if float(run['best_validation_score_pct'])
            <= cross_run_min + cross_run_tolerance
        ]
        best_overall_run = min(
            cross_run_tied,
            key=lambda run: (
                float(run.get('best_training_fitness', float('inf'))),
                run.get('best_code_sha256') or '',
                int(run.get('run_number', 0)),
            ),
        )

    # Store the explicitly secondary deployment choice in stats. This is not
    # an additional statistical replicate and no test result enters selection.
    if best_overall_run is not None:
        stats['secondary_cross_run_deployment_choice'] = {
            'algorithm_name': best_overall_run['best_algorithm_name'],
            'algorithm_id': best_overall_run.get('best_algorithm_id'),
            'test_success': best_overall_run.get('test_success', False),
            'test_fitness': best_overall_run.get('test_fitness'),
            'test_mean_deviation_pct': best_overall_run.get(
                'test_mean_deviation_pct'
            ),
            'test_error': best_overall_run.get('test_error'),
            'training_fitness': best_overall_run['best_training_fitness'],
            'validation_score_pct': best_overall_run['best_validation_score_pct'],
            'run_number': best_overall_run['run_number'],
            'run_dir': best_overall_run['run_dir'],
            'selection_criterion': (
                'secondary cross-run deployment choice: validation scores within '
                f"{getattr(config, 'validation_tie_tolerance_pp', 0.0):g} pp "
                'of the cross-run minimum are tied; resolve by training objective, '
                'exact-source SHA-256, then run number'
            ),
            'tied_run_numbers': [run['run_number'] for run in cross_run_tied],
            'primary_statistical_role': False,
            'test_used_for_selection': False,
        }
    else:
        stats['secondary_cross_run_deployment_choice'] = None

    # ===== Console summary =====
    selection_source = (
        'VALIDATION'
        if getattr(config, 'validation_selection_enabled', True)
        else 'TRAINING'
    )
    print(
        f"\n=== {selection_source}-SELECTED ALGORITHMS "
        "(one locked primary test per run) ==="
    )
    print(
        f"\nTraining objective of selected algorithms "
        f"({len(finite_training_fitness)}/{len(all_results)} successful selections):"
    )
    print(f"  Mean: {stats['best_training_obj_val_mean']:.4f}" if stats['best_training_obj_val_mean'] is not None else "  Mean: N/A")
    print(f"  Std:  {stats['best_training_obj_val_std']:.4f}" if stats['best_training_obj_val_std'] is not None else "  Std: N/A")
    print(f"  Min:  {stats['best_training_obj_val_min']:.4f}" if stats['best_training_obj_val_min'] is not None else "  Min: N/A")
    print(f"  Max:  {stats['best_training_obj_val_max']:.4f}" if stats['best_training_obj_val_max'] is not None else "  Max: N/A")
    selection_wilson = stats['selection_summary'].get('success_rate_wilson_95')
    if selection_wilson:
        print(
            "  Selection validity (Wilson 95% CI): "
            f"{selection_success_count}/{len(all_results)}; "
            f"[{100.0 * selection_wilson['lower']:.1f}%, "
            f"{100.0 * selection_wilson['upper']:.1f}%]"
        )

    if getattr(config, 'validation_selection_enabled', True):
        print(
            "\nValidation-pool eligibility audit: "
            f"{validation_pool_summary['runs_with_audit']}/{len(all_results)} "
            "runs reported"
        )
        print(
            "  Pool-size distribution:       "
            + _format_count_distribution(
                validation_pool_summary['pool_size_distribution']
            )
        )
        print(
            "  Eligible-count distribution:  "
            + _format_count_distribution(
                validation_pool_summary['eligible_count_distribution']
            )
        )
        print(
            "  Ineligible-count distribution: "
            + _format_count_distribution(
                validation_pool_summary['ineligible_count_distribution']
            )
        )
        print(
            "  Totals: "
            f"pool={validation_pool_summary['total_pool_members']}, "
            f"eligible={validation_pool_summary['total_eligible_candidates']}, "
            f"ineligible={validation_pool_summary['total_ineligible_candidates']}"
        )
        if validation_pool_summary['ineligibility_reason_totals']:
            print("  Grouped ineligibility reasons:")
            for reason, count in (
                validation_pool_summary['ineligibility_reason_totals'].items()
            ):
                print(f"    {reason}: {count}")

    print(
        f"\nRun-level locked-test outcomes: "
        f"{test_success_count}/{len(all_results)} synthesis runs test-valid; "
        f"{test_attempt_failure_count} attempted-and-failed; "
        f"{test_not_attempted_count} not attempted; "
        f"{test_unknown_attempt_count} interrupted/unknown-attempt"
    )
    end_to_end_wilson = stats['test_evaluation_summary'].get(
        'end_to_end_deployable_yield_wilson_95'
    )
    if end_to_end_wilson:
        print(
            "  End-to-end deployable-run yield (Wilson 95% CI over all "
            "synthesis runs): "
            f"[{100.0 * end_to_end_wilson['lower']:.1f}%, "
            f"{100.0 * end_to_end_wilson['upper']:.1f}%]"
        )
    conditional_test_wilson = stats['test_evaluation_summary'].get(
        'conditional_validity_wilson_95'
    )
    if conditional_test_wilson:
        print(
            "  Conditional locked-test validity among known attempted "
            f"outcomes: {test_success_count}/{test_attempt_count}; Wilson "
            "95% CI "
            f"[{100.0 * conditional_test_wilson['lower']:.1f}%, "
            f"{100.0 * conditional_test_wilson['upper']:.1f}%]"
        )

    if finite_test_deviations:
        print(
            "\nNormalized Test Deviation "
            f"({len(finite_test_deviations)}/{len(all_test_outcomes)} runs):"
        )
        print(f"  Mean: {stats['test_mean_deviation_pct_mean']:.4f}%")
        print(f"  Std:  {stats['test_mean_deviation_pct_std']:.4f}%")
        if stats['test_mean_deviation_pct_se'] is not None:
            print(f"  SE:   {stats['test_mean_deviation_pct_se']:.4f}%")

    if all_test_fitness:
        print(
            f"\nTest Objective Value (successful runs only; "
            f"{len(all_test_fitness)}/{len(all_test_outcomes)} runs):"
        )
        print(f"  Mean: {stats['best_test_obj_val_mean']:.4f}")
        print(f"  Std:  {stats['best_test_obj_val_std']:.4f}")
        print(f"  Min:  {stats['best_test_obj_val_min']:.4f}")
        print(f"  Max:  {stats['best_test_obj_val_max']:.4f}")
    else:
        print(f"\nTest Objective Value: N/A (no successful locked test evaluations)")

    if test_failure_count:
        print("\nNon-valid locked-test outcomes (retained; no replacement algorithm):")
        for outcome in all_test_outcomes:
            if outcome.get('success'):
                continue
            run_number = outcome.get('run_number', '?')
            print(
                f"  Run {run_number} / "
                f"{outcome.get('algorithm_name') or 'NOT SELECTED'} "
                f"[{_locked_test_status(outcome)}]: "
                f"{outcome.get('error') or 'Unknown test evaluation failure'}"
            )
            for instance_idx, info in sorted(
                (outcome.get('instance_errors') or {}).items(),
                key=lambda item: str(item[0]),
            ):
                if not isinstance(info, dict):
                    info = {'error': str(info)}
                print(
                    f"    Test instance {instance_idx}: "
                    f"{info.get('error', 'Unknown error')}"
                )

    # Print the separately labelled cross-run deployment artifact.
    if best_overall_run is not None:
        print("\nSecondary Cross-Run Deployment Choice [test-blind]:")
        print(f"  Algorithm:        {best_overall_run['best_algorithm_name']}")
        print(
            f"  Validation Score: {best_overall_run['best_validation_score_pct']:.4f}%"
        )
        print(f"  Training Objective Value: {best_overall_run['best_training_fitness']:.4f}")
        if best_overall_run.get('test_success'):
            if best_overall_run.get('test_mean_deviation_pct') is not None:
                print(
                    f"  Test Deviation:    "
                    f"{best_overall_run['test_mean_deviation_pct']:.4f}%"
                )
            print(f"  Test Objective Value:     {best_overall_run['test_fitness']:.4f}")
        else:
            print(
                "  Test evaluation: "
                f"{_locked_test_status(best_overall_run)}"
            )
            print(
                f"  Failure summary: "
                f"{best_overall_run.get('test_error') or 'Unknown test evaluation failure'}"
            )
        print(f"  From Run:         {best_overall_run['run_number']}")
        print(f"  Run Dir:          {best_overall_run['run_dir']}")
    
    # Repair statistics (summed across all runs)
    print(f"\nRepair Statistics (total across {n_runs} runs):")
    print(f"  Total Repair Attempts: {total_repair_attempts}")
    print(f"  Total Repair Successes: {total_repair_successes}")
    print(f"  Total Repair Failures: {total_repair_attempts - total_repair_successes}")
    if total_repair_attempts > 0:
        repair_rate = (total_repair_successes / total_repair_attempts) * 100
        print(f"  Overall Repair Success Rate: {repair_rate:.1f}%")
    _agg_repair = stats.get('repair_statistics_aggregate') or {}
    _by_class = (_agg_repair.get('by_class') or {}) if isinstance(_agg_repair, dict) else {}
    if _by_class:
        print(f"  By error class:")
        for cls in (
            'memory_limit', 'timeout', 'partial_failure',
            'constraint_violation', 'runtime_error', 'unknown'
        ):
            b = _by_class.get(cls)
            if not b or b.get('attempts', 0) == 0:
                continue
            sr = b.get('success_rate')
            sr_str = f" ({sr * 100:.1f}%)" if isinstance(sr, (int, float)) else ""
            print(
                f"    {cls:<22} attempts={b.get('attempts', 0)} "
                f"successes={b.get('successes', 0)} "
                f"failures={b.get('failures', 0)}{sr_str}"
            )
    
    # Token usage statistics (OpenAI and Azure)
    if all_token_usage:
        total_tokens = total_input_tokens + total_output_tokens
        avg_input = total_input_tokens / len(all_token_usage)
        avg_output = total_output_tokens / len(all_token_usage)
        avg_total = total_tokens / len(all_token_usage)
        
        print(f"\n{'='*60}")
        print(f"TOKEN USAGE SUMMARY (OpenAI/Azure) - {len(all_token_usage)} runs")
        print(f"{'='*60}")
        print(f"  Per-run token usage:")
        for i, usage in enumerate(all_token_usage, 1):
            print(f"    Run {i}: {usage.get('input_tokens', 0):,} in / {usage.get('output_tokens', 0):,} out / {usage.get('total_tokens', 0):,} total")
        print(f"  {'-'*56}")
        print(f"  Total:   {total_input_tokens:,} in / {total_output_tokens:,} out / {total_tokens:,} total")
        print(f"  Average: {avg_input:,.0f} in / {avg_output:,.0f} out / {avg_total:,.0f} total")
        print(f"{'='*60}")
    
    # Create aggregated output directory
    timestamp = _dt.now().strftime('%Y%m%d_%H%M%S')
    # Build aggregate folder name with optional user tag
    if config.run_tag:
        agg_dir = os.path.join(output_dir, f"multirun_{config.problem_type}_{config.run_tag}_{n_runs}runs_{timestamp}")
    else:
        agg_dir = os.path.join(output_dir, f"multirun_{config.problem_type}_{n_runs}runs_{timestamp}")
    os.makedirs(agg_dir, exist_ok=True)
    
    # Save aggregated results with the complete effective configuration.
    try:
        effective_config = asdict(config)
    except Exception:
        effective_config = {'problem_type': config.problem_type}
    # ``config.seed`` is mutated per run; record the reproducible starting seed
    # rather than whichever run happened to execute last.
    effective_config['seed'] = base_seed

    agg_results = {
        'schema_version': 2,
        'selection_protocol': {
            'selected_on': 'validation',
            'test_used_for_selection': False,
            'locked_test_evaluation_policy': 'at_most_once',
        },
        'statistics': stats,
        'per_run_results': all_results,
        'run_directories': run_dirs,
        'config_snapshot': effective_config,
    }

    agg_results_path = os.path.join(agg_dir, 'multirun_results.json')
    agg_results_tmp = agg_results_path + '.tmp'
    with open(agg_results_tmp, 'w', encoding='utf-8') as f:
        json.dump(
            to_strict_json_value(agg_results), f, indent=2,
            default=str, allow_nan=False,
        )
    os.replace(agg_results_tmp, agg_results_path)

    # Save aggregated repair statistics (granular by error class) as a
    # standalone JSON next to multirun_results.json for easy downstream parsing.
    repair_payload = _aggregate_repair_stats(all_repair_stats)
    repair_payload['n_runs'] = n_runs
    repair_payload['per_run'] = all_repair_stats
    repair_path = os.path.join(agg_dir, 'repair_statistics.json')
    repair_tmp = repair_path + '.tmp'
    with open(repair_tmp, 'w', encoding='utf-8') as f:
        json.dump(
            to_strict_json_value(repair_payload), f, indent=2,
            default=str, allow_nan=False,
        )
    os.replace(repair_tmp, repair_path)
    
    # Save summary text file (human-readable)
    summary_path = os.path.join(agg_dir, 'multirun_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"{'='*80}\n")
        f.write(f"MULTI-RUN EXPERIMENT SUMMARY\n")
        f.write(f"{'='*80}\n\n")
        f.write(f"Date: {_dt.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Problem Type: {config.problem_type}\n")
        f.write(f"Model: {config.model}\n")
        f.write(f"API Provider: {config.api_provider}\n")
        f.write(f"Number of Runs: {n_runs}\n")
        f.write(f"Max Evaluated Algorithms per Run: {config.max_evaluated_alg}\n\n")

        f.write(
            f"=== {selection_source}-SELECTED ALGORITHMS "
            "(one locked test evaluation per run) ===\n\n"
        )
        f.write(
            "Training objective of selected algorithms "
            f"({len(finite_training_fitness)}/{len(all_results)} successful selections):\n"
        )
        f.write(f"  Mean: {stats['best_training_obj_val_mean']:.4f}\n" if stats['best_training_obj_val_mean'] is not None else "  Mean: N/A\n")
        f.write(f"  Std:  {stats['best_training_obj_val_std']:.4f}\n" if stats['best_training_obj_val_std'] is not None else "  Std: N/A\n")
        f.write(f"  Min:  {stats['best_training_obj_val_min']:.4f}\n" if stats['best_training_obj_val_min'] is not None else "  Min: N/A\n")
        f.write(f"  Max:  {stats['best_training_obj_val_max']:.4f}\n" if stats['best_training_obj_val_max'] is not None else "  Max: N/A\n")
        if selection_wilson:
            f.write(
                "  Selection validity (Wilson 95% CI): "
                f"{selection_success_count}/{len(all_results)}; "
                f"[{100.0 * selection_wilson['lower']:.1f}%, "
                f"{100.0 * selection_wilson['upper']:.1f}%]\n"
            )

        if getattr(config, 'validation_selection_enabled', True):
            f.write(
                "\nValidation-pool eligibility audit: "
                f"{validation_pool_summary['runs_with_audit']}/"
                f"{len(all_results)} runs reported\n"
            )
            f.write(
                "  Pool-size distribution:       "
                + _format_count_distribution(
                    validation_pool_summary['pool_size_distribution']
                )
                + "\n"
            )
            f.write(
                "  Eligible-count distribution:  "
                + _format_count_distribution(
                    validation_pool_summary['eligible_count_distribution']
                )
                + "\n"
            )
            f.write(
                "  Ineligible-count distribution: "
                + _format_count_distribution(
                    validation_pool_summary['ineligible_count_distribution']
                )
                + "\n"
            )
            f.write(
                "  Totals: "
                f"pool={validation_pool_summary['total_pool_members']}, "
                f"eligible={validation_pool_summary['total_eligible_candidates']}, "
                f"ineligible={validation_pool_summary['total_ineligible_candidates']}\n"
            )
            if validation_pool_summary['ineligibility_reason_totals']:
                f.write("  Grouped ineligibility reasons:\n")
                for reason, count in (
                    validation_pool_summary['ineligibility_reason_totals'].items()
                ):
                    f.write(f"    {reason}: {count}\n")

        f.write(
            f"\nRun-level locked-test outcomes: "
            f"{test_success_count}/{len(all_results)} synthesis runs test-valid; "
            f"{test_attempt_failure_count} attempted-and-failed; "
            f"{test_not_attempted_count} not attempted; "
            f"{test_unknown_attempt_count} interrupted/unknown-attempt\n"
        )
        if end_to_end_wilson:
            f.write(
                "  End-to-end deployable-run yield (Wilson 95% CI over all "
                "synthesis runs): "
                f"[{100.0 * end_to_end_wilson['lower']:.1f}%, "
                f"{100.0 * end_to_end_wilson['upper']:.1f}%]\n"
            )
        if conditional_test_wilson:
            f.write(
                "  Conditional locked-test validity among known attempted "
                f"outcomes: {test_success_count}/{test_attempt_count}; Wilson "
                "95% CI "
                f"[{100.0 * conditional_test_wilson['lower']:.1f}%, "
                f"{100.0 * conditional_test_wilson['upper']:.1f}%]\n"
            )

        if finite_test_deviations:
            f.write(
                "\nNormalized Test Deviation "
                f"({len(finite_test_deviations)}/{len(all_test_outcomes)} runs):\n"
            )
            f.write(
                f"  Mean: {stats['test_mean_deviation_pct_mean']:.4f}%\n"
            )
            f.write(
                f"  Std:  {stats['test_mean_deviation_pct_std']:.4f}%\n"
            )
            if stats['test_mean_deviation_pct_se'] is not None:
                f.write(
                    f"  SE:   {stats['test_mean_deviation_pct_se']:.4f}%\n"
                )

        if all_test_fitness:
            f.write(
                f"\nTest Objective Value (successful runs only; "
                f"{len(all_test_fitness)}/{len(all_test_outcomes)} runs):\n"
            )
            f.write(f"  Mean: {stats['best_test_obj_val_mean']:.4f}\n")
            f.write(f"  Std:  {stats['best_test_obj_val_std']:.4f}\n")
            f.write(f"  Min:  {stats['best_test_obj_val_min']:.4f}\n")
            f.write(f"  Max:  {stats['best_test_obj_val_max']:.4f}\n")
        else:
            f.write("\nTest Objective Value: N/A "
                    "(no successful locked test evaluations)\n")

        if test_failure_count:
            f.write("\nNon-valid locked-test outcomes "
                    "(retained; no replacement algorithm):\n")
            for outcome in all_test_outcomes:
                if outcome.get('success'):
                    continue
                f.write(
                    f"  Run {outcome.get('run_number', '?')} / "
                    f"{outcome.get('algorithm_name') or 'NOT SELECTED'} "
                    f"[{_locked_test_status(outcome)}]: "
                    f"{outcome.get('error') or 'Unknown test evaluation failure'}\n"
                )
                for instance_idx, info in sorted(
                    (outcome.get('instance_errors') or {}).items(),
                    key=lambda item: str(item[0]),
                ):
                    if not isinstance(info, dict):
                        info = {'error': str(info)}
                    f.write(
                        f"    Test instance {instance_idx}: "
                        f"{info.get('error', 'Unknown error')}\n"
                    )

        if best_overall_run is not None:
            f.write("\nSecondary Cross-Run Deployment Choice "
                    "[test-blind; not a primary replicate]:\n")
            f.write(f"  Algorithm:        {best_overall_run['best_algorithm_name']}\n")
            f.write(
                f"  Validation Score: "
                f"{best_overall_run['best_validation_score_pct']:.4f}%\n"
            )
            f.write(
                f"  Training Objective Value: "
                f"{best_overall_run['best_training_fitness']:.4f}\n"
            )
            if best_overall_run.get('test_success'):
                if best_overall_run.get('test_mean_deviation_pct') is not None:
                    f.write(
                        f"  Test Deviation:    "
                        f"{best_overall_run['test_mean_deviation_pct']:.4f}%\n"
                    )
                f.write(
                    f"  Test Objective Value:     "
                    f"{best_overall_run['test_fitness']:.4f}\n"
                )
            else:
                f.write(
                    "  Test evaluation: "
                    f"{_locked_test_status(best_overall_run)}\n"
                )
                f.write(
                    f"  Failure summary: "
                    f"{best_overall_run.get('test_error') or 'Unknown test evaluation failure'}\n"
                )
            f.write(f"  From Run:         {best_overall_run['run_number']}\n")

        f.write(f"\nRepair Statistics (total across {n_runs} runs):\n")
        f.write(f"  Attempts: {total_repair_attempts}\n")
        f.write(f"  Successes: {total_repair_successes}\n")
        if total_repair_attempts > 0:
            repair_rate = (total_repair_successes / total_repair_attempts) * 100
            f.write(f"  Success Rate: {repair_rate:.1f}%\n")
        _by_class = ((stats.get('repair_statistics_aggregate') or {}).get('by_class') or {})
        if _by_class:
            f.write(f"  By error class:\n")
            for cls in (
                'memory_limit', 'timeout', 'partial_failure',
                'constraint_violation', 'runtime_error', 'unknown'
            ):
                b = _by_class.get(cls)
                if not b or b.get('attempts', 0) == 0:
                    continue
                sr = b.get('success_rate')
                sr_str = f" ({sr * 100:.1f}%)" if isinstance(sr, (int, float)) else ""
                f.write(
                    f"    {cls:<22} attempts={b.get('attempts', 0)} "
                    f"successes={b.get('successes', 0)} "
                    f"failures={b.get('failures', 0)}{sr_str}\n"
                )
        
        # Token usage section
        if all_token_usage:
            total_tokens = total_input_tokens + total_output_tokens
            avg_input = total_input_tokens / len(all_token_usage)
            avg_output = total_output_tokens / len(all_token_usage)
            avg_total = total_tokens / len(all_token_usage)
            
            f.write(f"\n{'='*60}\n")
            f.write(f"TOKEN USAGE (OpenAI/Azure)\n")
            f.write(f"{'='*60}\n")
            f.write(f"\nPer-run breakdown:\n")
            for i, usage in enumerate(all_token_usage, 1):
                f.write(f"  Run {i}: {usage.get('input_tokens', 0):,} in / {usage.get('output_tokens', 0):,} out / {usage.get('total_tokens', 0):,} total\n")
            f.write(f"\nTotal across all runs:\n")
            f.write(f"  Input Tokens:  {total_input_tokens:>12,}\n")
            f.write(f"  Output Tokens: {total_output_tokens:>12,}\n")
            f.write(f"  Total Tokens:  {total_tokens:>12,}\n")
            f.write(f"\nAverage per run:\n")
            f.write(f"  Input Tokens:  {avg_input:>12,.0f}\n")
            f.write(f"  Output Tokens: {avg_output:>12,.0f}\n")
            f.write(f"  Total Tokens:  {avg_total:>12,.0f}\n")
            f.write(f"{'='*60}\n")
    
    print(f"Summary saved to: {summary_path}")

    # NOTE: representative_algorithms_all_runs.json was retired — the same
    # data is preserved per-run in Final_archive_representatives/<problem>/<run_id>/.

    # Generate evaluated-algorithm convergence plot and CSV (primary output)
    if all_convergence_by_evaluated_alg:
        _plot_convergence_by_evaluated_alg(all_convergence_by_evaluated_alg, agg_dir, config.problem_type, config.max_evaluated_alg)
        _save_convergence_by_evaluated_alg_csv(all_convergence_by_evaluated_alg, agg_dir, config.max_evaluated_alg)

    # Per-iteration convergence
    if all_convergence:
        _plot_averaged_convergence(all_convergence, agg_dir, config.problem_type)
        _save_convergence_csv(all_convergence, agg_dir, n_runs)

    # Only delete the recovery point after every aggregate artifact and plot
    # has completed. If finalization raises, the experiment remains resumable.
    if getattr(config, 'enable_checkpointing', True):
        _delete_experiment_checkpoint(config)
    
    print(f"\nAggregated results saved to: {agg_dir}")
    print(f"{'='*80}\n")
    
    return agg_results


def _save_convergence_csv(
    all_convergence: List[List[float]],
    output_dir: str,
    n_runs: int
):
    """
    Save convergence data to CSV for custom plotting.
    
    Columns: Iteration, Run1, Run2, ..., RunN, Mean, Std
    
    Args:
        all_convergence: List of convergence curves (one per run)
        output_dir: Directory to save the CSV
        n_runs: Number of runs
    """
    import csv
    
    # Pad convergence curves to same length
    max_len = max(len(c) for c in all_convergence)
    padded = []
    for conv in all_convergence:
        # Replace None and inf with the last valid value
        cleaned = []
        last_valid = None
        for v in conv:
            if v is not None and v != float('inf'):
                last_valid = v
            cleaned.append(last_valid)
        
        # Pad with last value if shorter
        if len(cleaned) < max_len:
            cleaned.extend([cleaned[-1] if cleaned else None] * (max_len - len(cleaned)))
        padded.append(cleaned)
    
    # Convert to numpy for mean/std calculation
    data = np.array([[v if v is not None else np.nan for v in run] for run in padded])
    mean_curve = np.nanmean(data, axis=0)
    std_curve = np.nanstd(data, axis=0)
    
    # Write CSV
    csv_path = os.path.join(output_dir, 'convergence_by_iteration_data.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header row
        header = ['Iteration'] + [f'Run{i+1}' for i in range(len(padded))] + ['Mean', 'Std']
        writer.writerow(header)
        
        # Data rows
        for gen in range(max_len):
            row = [gen]
            for run_data in padded:
                val = run_data[gen]
                row.append(f'{val:.6f}' if val is not None else '')
            row.append(f'{mean_curve[gen]:.6f}' if not np.isnan(mean_curve[gen]) else '')
            row.append(f'{std_curve[gen]:.6f}' if not np.isnan(std_curve[gen]) else '')
            writer.writerow(row)
    
    print(f"Convergence CSV saved to: {csv_path}")


def _save_convergence_by_evaluated_alg_csv(
    all_convergence: List[List[tuple]],
    output_dir: str,
    max_evaluated_alg: int
):
    """
    Save evaluated-algorithm-based convergence data to CSV for custom plotting.
    
    Each run has convergence_history as list of (evaluated_alg, best_obj) tuples.
    This function interpolates to create a regular grid from 1 to max_evaluated_alg.
    
    Columns: Evaluated_Algorithm, Run1, Run2, ..., RunN, Mean, Std
    
    Args:
        all_convergence: List of convergence curves (each is list of (evaluated_alg, objective_value) tuples)
        output_dir: Directory to save the CSV
        max_evaluated_alg: Maximum Evaluated Algorithms (defines x-axis range)
    """
    import csv
    
    n_runs = len(all_convergence)
    
    # Interpolate each run to a regular grid from 1 to max_evaluated_alg
    interpolated = []
    for run_data in all_convergence:
        # run_data is list of [evaluated_alg, objective_value] or (evaluated_alg, objective_value)
        if not run_data:
            interpolated.append([None] * max_evaluated_alg)
            continue
        
        # Convert to dict for easy lookup
        call_to_fitness = {}
        for item in run_data:
            call_num = item[0] if isinstance(item, (list, tuple)) else item.get('evaluated_alg', 0)
            objective_value = item[1] if isinstance(item, (list, tuple)) else item.get('best_obj', None)
            call_to_fitness[call_num] = objective_value
        
        # Interpolate: for each evaluated algorithm 1..max, find best objective_value up to that point
        run_interpolated = []
        last_valid = None
        for call in range(1, max_evaluated_alg + 1):
            if call in call_to_fitness:
                last_valid = call_to_fitness[call]
            run_interpolated.append(last_valid)
        interpolated.append(run_interpolated)
    
    # Convert to numpy for mean/std calculation
    data = np.array([[v if v is not None else np.nan for v in run] for run in interpolated])
    mean_curve = np.nanmean(data, axis=0)
    std_curve = np.nanstd(data, axis=0)
    
    # Write CSV
    csv_path = os.path.join(output_dir, 'convergence_by_evaluated_alg.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header row
        header = ['Evaluated_Algorithm'] + [f'Run{i+1}' for i in range(n_runs)] + ['Mean', 'Std']
        writer.writerow(header)
        
        # Data rows (1 to max_evaluated_alg)
        for idx, call in enumerate(range(1, max_evaluated_alg + 1)):
            row = [call]
            for run_data in interpolated:
                val = run_data[idx]
                row.append(f'{val:.6f}' if val is not None else '')
            row.append(f'{mean_curve[idx]:.6f}' if not np.isnan(mean_curve[idx]) else '')
            row.append(f'{std_curve[idx]:.6f}' if not np.isnan(std_curve[idx]) else '')
            writer.writerow(row)
    
    print(f"Evaluated-algorithm convergence CSV saved to: {csv_path}")


def _plot_convergence_by_evaluated_alg(
    all_convergence: List[List[tuple]],
    output_dir: str,
    problem_type: str,
    max_evaluated_alg: int
):
    """
    Generate evaluated-algorithm convergence plot: mean (solid) + best run
    (dashed) + ±1 std band, mirroring the iteration-based plot.

    Args:
        all_convergence: List of convergence curves (each is list of
            (evaluated_alg, objective_value) tuples) — one per run.
        output_dir: Directory to save the plot
        problem_type: Problem type for title
        max_evaluated_alg: Maximum Evaluated Algorithms (defines x-axis range)
    """
    # Interpolate each run to a regular grid from 1 to max_evaluated_alg using
    # step (last-valid) interpolation so curves are non-increasing best-so-far.
    interpolated = []
    for run_data in all_convergence:
        if not run_data:
            interpolated.append([None] * max_evaluated_alg)
            continue

        call_to_fitness = {}
        for item in run_data:
            call_num = item[0] if isinstance(item, (list, tuple)) else item.get('evaluated_alg', 0)
            objective_value = item[1] if isinstance(item, (list, tuple)) else item.get('best_obj', None)
            call_to_fitness[call_num] = objective_value

        run_interpolated = []
        last_valid = None
        for call in range(1, max_evaluated_alg + 1):
            if call in call_to_fitness:
                last_valid = call_to_fitness[call]
            run_interpolated.append(last_valid)
        interpolated.append(run_interpolated)

    # Filter out completely empty runs
    valid_runs = [r for r in interpolated if any(v is not None for v in r)]
    if not valid_runs:
        print("[Warning] No valid evaluated-algorithm convergence data to plot")
        return

    data = np.array([[v if v is not None else np.nan for v in run] for run in valid_runs])
    mean_curve = np.nanmean(data, axis=0)
    std_curve = np.nanstd(data, axis=0)

    # Identify best run by final value (lower is better)
    final_vals = data[:, -1]
    if np.all(np.isnan(final_vals)):
        best_run_idx = 0
    else:
        best_run_idx = int(np.nanargmin(final_vals))
    best_run_curve = data[best_run_idx]

    x = np.arange(1, max_evaluated_alg + 1)

    # Create plot: mean (solid) + best run (dashed) + ±1 std band
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve,
                    alpha=0.2, color='blue', label='\u00b11 Std')
    ax.plot(x, mean_curve, 'b-', linewidth=2, label='Mean across runs')
    ax.plot(x, best_run_curve, 'g--', linewidth=2,
            label=f'Best run (run {best_run_idx + 1})')

    ax.set_xlabel('Evaluated Algorithms', fontsize=12)
    ax.set_ylabel('Best Objective Value (training set)', fontsize=12)
    ax.set_title(
        f'{problem_type} - Convergence by Evaluated Algorithms '
        f'({len(valid_runs)} runs, training set)',
        fontsize=14,
    )
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plot_path = os.path.join(output_dir, 'convergence_by_evaluated_alg.pdf')
    plt.savefig(plot_path, format='pdf', bbox_inches='tight')
    plt.close(fig)

    print(f"Evaluated-algorithm convergence plot saved to: {plot_path}")


def _save_representative_algorithms_json(
    all_representatives: List[Dict[str, Any]],
    output_dir: str,
    problem_type: str
):
    """
    Save representative algorithms from all runs to a single JSON file.
    
    Each run's representatives are kept separate for later analysis.
    
    Structure:
    {
        "problem_type": "CVRP",
        "n_runs": 5,
        "total_representatives": 25,
        "runs": [
            {
                "run_number": 1,
                "atlas_seed": 42,
                "run_dir": "...",
                "representatives": [
                    {
                        "rank": 1,
                        "role": "BEST",
                        "cluster": null,
                        "algorithm_name": "...",
                        "algorithm_id": "...",
                        "problem_type": "CVRP",
                        "train_fitness": 1.234,
                        "test_fitness": 1.456,
                        "test_success": true
                    },
                    ...
                ]
            },
            ...
        ]
    }
    
    Args:
        all_representatives: List of run data, each containing run metadata and representatives
        output_dir: Directory to save the JSON file
        problem_type: Problem type for the output
    """
    # Count total representatives
    total_reps = sum(len(run['representatives']) for run in all_representatives)
    
    # Build output structure
    output = {
        'problem_type': problem_type,
        'n_runs': len(all_representatives),
        'total_representatives': total_reps,
        'runs': all_representatives
    }
    
    # Save to JSON
    json_path = os.path.join(output_dir, 'representative_algorithms_all_runs.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, default=str)
    
    print(f"Representative algorithms JSON saved to: {json_path}")
    print(f"  Total runs: {len(all_representatives)}")
    print(f"  Total representatives: {total_reps}")


def _plot_averaged_convergence(
    all_convergence: List[List[float]],
    output_dir: str,
    problem_type: str
):
    """
    Generate averaged convergence plot with confidence bands.
    
    Args:
        all_convergence: List of convergence curves (one per run)
        output_dir: Directory to save the plot
        problem_type: Problem type for title
    """
    # Pad convergence curves to same length
    max_len = max(len(c) for c in all_convergence)
    padded = []
    for conv in all_convergence:
        # Replace None and inf with the last valid value
        cleaned = []
        last_valid = None
        for v in conv:
            if v is not None and v != float('inf'):
                last_valid = v
            cleaned.append(last_valid)
        
        # Pad with last value if shorter
        if len(cleaned) < max_len:
            cleaned.extend([cleaned[-1] if cleaned else None] * (max_len - len(cleaned)))
        padded.append(cleaned)
    
    # Convert to numpy array (filter out runs with all None)
    valid_runs = [p for p in padded if any(v is not None for v in p)]
    if not valid_runs:
        print("[Warning] No valid convergence data to plot")
        return
    
    # Replace remaining None with np.nan for numpy operations
    data = np.array([[v if v is not None else np.nan for v in run] for run in valid_runs])

    iterations = np.arange(max_len)
    mean_curve = np.nanmean(data, axis=0)
    std_curve = np.nanstd(data, axis=0)

    # Identify best run by final value (lower is better)
    final_vals = data[:, -1]
    if np.all(np.isnan(final_vals)):
        best_run_idx = 0
    else:
        best_run_idx = int(np.nanargmin(final_vals))
    best_run_curve = data[best_run_idx]

    # Create plot: mean (solid) + best run (dashed) + ±1 std band
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(iterations, mean_curve - std_curve, mean_curve + std_curve,
                    alpha=0.2, color='blue', label='\u00b11 Std')
    ax.plot(iterations, mean_curve, 'b-', linewidth=2, label='Mean across runs')
    ax.plot(iterations, best_run_curve, 'g--', linewidth=2,
            label=f'Best run (run {best_run_idx + 1})')

    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Best Objective Value (training set)', fontsize=12)
    ax.set_title(f'{problem_type} - Convergence by Iteration ({len(valid_runs)} runs, training set)', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # Save plot as PDF (for LaTeX)
    plot_path = os.path.join(output_dir, 'convergence_by_iteration.pdf')
    plt.savefig(plot_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Convergence-by-iteration plot saved to: {plot_path}")
