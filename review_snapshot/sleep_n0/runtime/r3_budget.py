"""R3-only cost predicate. The R2 assessor remains unchanged and separately callable."""
from __future__ import annotations

import math

from .budget import JOB_ONLY, SLEEP

ARMS = ("Hope", "Sleep", "FakeSleep")
COUNTS = (10, 80, 150)
J2_SECONDS = 6 * 60 * 60
R3_TASK_SECONDS = 960.0
J3_SECONDS = 48 * 60 * 60
GPU_BYTES = 24_000_000_000  # Preserve the existing stricter 24e9 guard.
HOST_BYTES = 80_000_000_000
OVERHEAD = {"paired_readout"}


def _num(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("R3_UNKNOWN_NONFINITE:" + name)
    return float(value)


def _components(value, name):
    required = set(SLEEP) | set(JOB_ONLY) | {"awake"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("R3_INCOMPLETE_PROJECTION:" + name)
    return {k: _num(v, name + ":" + k) for k, v in value.items()}


def _validate_rows(rows, measurement, fixture):
    if measurement != "CUDA_SYNCHRONIZED" and not (
        fixture and measurement == "INJECTED_CPU_NOT_GPU"
    ):
        raise ValueError("R3_UNMEASURED_GPU_WORK")
    ids = set()
    totals = {arm: {"awake": 0.0, "sleep": 0.0} for arm in ARMS}
    category_sets = {arm: set() for arm in ARMS}
    charged_seconds = 0.0
    required = (
        "call_id", "arm", "category", "seconds", "samples", "tokens", "steps",
        "teacher_version", "student_version", "event", "layer", "level",
        "trainable_parameters", "slots", "source_pin", "input_pin",
    )
    for row in rows:
        if not isinstance(row, dict) or any(k not in row for k in required):
            raise ValueError("R3_MISSING_WORK_METADATA")
        arm, category = row["arm"], row["category"]
        if arm not in ARMS and not (arm is None and category in JOB_ONLY):
            raise ValueError("R3_UNKNOWN_ARM")
        if row["call_id"] in ids:
            raise ValueError("R3_DUPLICATE_WORK_CALL")
        ids.add(row["call_id"])
        if row.get("status", "COMPLETED") != "COMPLETED" or row.get("timing_error"):
            raise ValueError("R3_FAILED_OR_UNKNOWN_WORK")
        seconds = _num(row["seconds"], "seconds")
        charged_seconds += seconds
        if arm in ARMS:
            category_sets[arm].add(category)
        if category == "awake":
            totals[arm]["awake"] += seconds
        elif category in SLEEP and arm in ("Sleep", "FakeSleep"):
            totals[arm]["sleep"] += seconds
        elif category not in set(SLEEP) | set(JOB_ONLY) | {"awake"} | OVERHEAD:
            raise ValueError("R3_UNKNOWN_WORK_CATEGORY")
        for name in ("samples", "tokens", "steps", "trainable_parameters", "slots"):
            if type(row[name]) is not int or row[name] < 0:
                raise ValueError("R3_WORK_COUNT_TYPE:" + name)
    for arm in ARMS:
        if totals[arm]["awake"] <= 0:
            raise ValueError("R3_MISSING_POSITIVE_AWAKE_DENOMINATOR:" + arm)
    for arm in ("Sleep", "FakeSleep"):
        if not set(SLEEP).issubset(category_sets[arm]):
            raise ValueError("R3_MISSING_SLEEP_COMPONENT:" + arm)
    ratios = {
        arm: totals[arm]["sleep"] / totals[arm]["awake"]
        for arm in ("Sleep", "FakeSleep")
    }
    return totals, ratios, charged_seconds


def _validate_envelope(envelope, measurement):
    errors = []
    if not isinstance(envelope, dict) or envelope.get("schema") != "NLS_R3_SCORING_ENVELOPE_V1":
        return ["R3_SCORING_ENVELOPE_MISSING"]
    if envelope.get("scope") != "BOUND_TRAIN_VAL_ONLY" or envelope.get("formal_TEST_access") is not False:
        errors.append("R3_SCORING_ENVELOPE_SCOPE")
    if envelope.get("same_scorer") is not True or envelope.get("same_allocation") is not True:
        errors.append("R3_SCORING_ENVELOPE_BINDING")
    pins = (envelope.get("source_pin"), envelope.get("input_pin"),
            envelope.get("allocation_key"), envelope.get("scorer_source_sha256"))
    if (any(not isinstance(x, str) or not x for x in pins) or
            any(not isinstance(x, str) or len(x) != 64 or
                any(c not in "0123456789abcdef" for c in x)
                for x in (pins[0], pins[1], pins[3]))):
        errors.append("R3_SCORING_ENVELOPE_SOURCE_OR_ALLOCATION_PIN")
    records = envelope.get("arms")
    if not isinstance(records, dict) or set(records) != set(ARMS):
        return errors + ["R3_SCORING_ENVELOPE_ARM_COVERAGE"]
    query_counts = set()
    orders_by_count = {str(k): set() for k in COUNTS}
    work_by_count = {str(k): set() for k in COUNTS}
    for arm in ARMS:
        arm_records = records[arm]
        if not isinstance(arm_records, dict) or set(arm_records) != {str(k) for k in COUNTS}:
            errors.append("R3_SCORING_ENVELOPE_CLASS_COVERAGE:" + arm)
            continue
        for count in COUNTS:
            row = arm_records[str(count)]
            if not isinstance(row, dict):
                errors.append("R3_SCORING_ENVELOPE_ROW:" + arm)
                continue
            if row.get("candidate_count") != count or row.get("completed") is not True:
                errors.append("R3_SCORING_ENVELOPE_INCOMPLETE:" + arm + ":" + str(count))
            if row.get("measurement") != measurement:
                errors.append("R3_SCORING_ENVELOPE_MEASUREMENT:" + arm + ":" + str(count))
            if any(row.get(k) != expected for k, expected in (
                    ("source_pin", pins[0]), ("input_pin", pins[1]),
                    ("allocation_key", pins[2]), ("scorer_source_sha256", pins[3]))):
                errors.append("R3_SCORING_ENVELOPE_ROW_BINDING:" + arm + ":" + str(count))
            try:
                q = row.get("query_count")
                if type(q) is not int or q <= 0:
                    raise ValueError
                query_counts.add(q)
                _num(row.get("host_seconds"), "envelope_host_seconds")
                if measurement == "CUDA_SYNCHRONIZED":
                    _num(row.get("cuda_seconds"), "envelope_cuda_seconds")
                if type(row.get("candidate_token_work")) is not int or row["candidate_token_work"] <= 0:
                    raise ValueError
                if type(row.get("model_token_work")) is not int or row["model_token_work"] <= 0:
                    raise ValueError
                order_sha = row.get("candidate_order_sha256")
                if (not isinstance(order_sha, str) or len(order_sha) != 64 or
                        any(c not in "0123456789abcdef" for c in order_sha)):
                    raise ValueError
                orders_by_count[str(count)].add(order_sha)
                work_by_count[str(count)].add(row["candidate_token_work"])
            except (ValueError, TypeError):
                errors.append("R3_SCORING_ENVELOPE_TIMING_OR_WORK_UNKNOWN:" + arm + ":" + str(count))
    if len(query_counts) != 1:
        errors.append("R3_SCORING_ENVELOPE_QUERY_COVERAGE_MISMATCH")
    for count in COUNTS:
        if len(orders_by_count[str(count)]) != 1:
            errors.append("R3_SCORING_ENVELOPE_CANDIDATE_ORDER_MISMATCH:" + str(count))
        if len(work_by_count[str(count)]) != 1:
            errors.append("R3_SCORING_ENVELOPE_TOKEN_WORK_MISMATCH:" + str(count))
    return errors


def assess_r3(rows, elapsed_seconds, projection, envelope, resources, measurement, fixture=False):
    """Evaluate the R3 cost gates without applying the retired Sleep/Awake ratio gate.

    A CPU fixture can exercise arithmetic but can never yield actual GPU qualification.
    The one-task U is the measured allocation wall time after scoring and cleanup, so
    instrumentation overhead and the 10/80/150 envelope are already included once.
    """
    elapsed = _num(elapsed_seconds, "allocation_elapsed_seconds")
    totals, ratios, leaf_seconds = _validate_rows(rows, measurement, fixture)
    if not isinstance(projection, dict):
        raise ValueError("R3_PROJECTION_MISSING")
    remaining = _components(projection.get("remaining_J2_components"), "remainingJ2")
    j3_components = _components(projection.get("J3_components"), "J3")
    remaining_seconds = sum(remaining.values())
    projection_basis = projection.get("projection_basis")
    if not isinstance(projection_basis, dict) or not projection_basis.get("basis_sha256"):
        raise ValueError("R3_PROJECTION_BASIS_UNBOUND")

    reasons = _validate_envelope(envelope, measurement)
    if not isinstance(resources, dict):
        resources = {}
    actual_cuda_intervals = resources.get("actual_cuda_profiler_interval_union")
    if (measurement == "CUDA_SYNCHRONIZED" and
            (not isinstance(actual_cuda_intervals, dict) or
             actual_cuda_intervals.get("status") not in (
                 "MEASURED_SHARED_MONOTONIC_INTERVALS",
                 "MEASURED_SHARED_KINETO_TRACE_INTERVALS",
                 "SOURCE_PROVEN_ZERO_CUDA_ACTIVE_INTERVALS",
                 "MEASURED_SHARED_KINETO_TRACE_INTERVALS_WITH_SOURCE_PROVEN_ZERO_CALLS"))):
        reasons.append("R3_CUDA_PROFILER_INTERVAL_START_END_UNKNOWN")
    if (isinstance(actual_cuda_intervals, dict) and actual_cuda_intervals.get("status") in (
            "SOURCE_PROVEN_ZERO_CUDA_ACTIVE_INTERVALS",
            "MEASURED_SHARED_KINETO_TRACE_INTERVALS_WITH_SOURCE_PROVEN_ZERO_CALLS") and
            (not isinstance(resources.get("source_proven_zero_cuda_active_call_ids"), list) or
             not resources["source_proven_zero_cuda_active_call_ids"])):
        reasons.append("R3_SOURCE_BOUND_ZERO_INTERVAL_RECEIPT_MISSING")
    if resources.get("post_cleanup_final_sample") is not True:
        reasons.append("R3_FINAL_RESOURCE_SAMPLE_MISSING")
    if resources.get("continuous_gpu_peak_complete") is not True:
        reasons.append("R3_GPU_PEAK_SAMPLER_INCOMPLETE")
    if type(resources.get("host_memory_peak_bytes")) is not int:
        reasons.append("R3_HOST_MEMORY_PEAK_UNKNOWN")
    elif resources["host_memory_peak_bytes"] > HOST_BYTES:
        reasons.append("R3_HOST_MEMORY_LIMIT")
    if type(resources.get("gpu_memory_peak_bytes")) is not int:
        reasons.append("R3_GPU_MEMORY_PEAK_UNKNOWN")
    elif resources["gpu_memory_peak_bytes"] > GPU_BYTES:
        reasons.append("R3_GPU_MEMORY_LIMIT")
    if elapsed > J2_SECONDS:
        reasons.append("R3_J2_ALLOCATION_EXHAUSTED")
    if elapsed + remaining_seconds > J2_SECONDS:
        reasons.append("R3_PROJECTED_REMAINING_J2_EXCEEDS_ALLOCATION")
    j3_seconds = elapsed * 15 * 8 * 1.5
    if elapsed > R3_TASK_SECONDS or j3_seconds > J3_SECONDS:
        reasons.append("R3_TASK_960S_PROJECTION_LIMIT")

    result = {
        "schema": "NLS_R3_COST_GATE_V1",
        "scope": "CPU_FIXTURE_NOT_GPU" if fixture else "SAME_CHECKED_ALLOCATION",
        "measurement": measurement,
        "status": "CPU_FIXTURE_ONLY" if fixture else ("HOLD" if reasons else "ELIGIBLE_FOR_INDEPENDENT_REVIEW"),
        "totals": totals,
        "sleep_to_awake_ratios_report_only": ratios,
        "retired_ratio_gate_applied": False,
        "charged_leaf_seconds": leaf_seconds,
        "U_complete_three_arm_allocation_wall_seconds": elapsed,
        "U_includes_same_job_150_class_envelope_and_cleanup": envelope.get("same_allocation", False) if isinstance(envelope, dict) else False,
        "projected_remaining_J2_seconds": remaining_seconds,
        "projected_J2_end_seconds": elapsed + remaining_seconds,
        "projected_J3_seconds": j3_seconds,
        "j3_multiplier": 15 * 8 * 1.5,
        "resource_observations": {k: resources.get(k) for k in (
            "post_cleanup_final_sample", "continuous_gpu_peak_complete",
            "host_memory_peak_bytes", "gpu_memory_peak_bytes", "sampling_scope",
            "gpu_peak_measurement_kind", "gpu_peak_is_instantaneous_inter_sample_maximum",
            "charged_host_interval_count", "charged_host_interval_union_seconds",
            "charged_host_activity_intervals", "charged_cuda_interval_count",
            "charged_cuda_profiler_intervals",
            "actual_cuda_profiler_interval_union", "charged_cuda_interval_union_seconds_estimated")},
        "reasons": reasons,
        "actual_GPU_budget_qualified": not fixture and not reasons,
        "allow_submit": False,
        "scientific_gates": "HOLD",
    }
    if not fixture and reasons:
        result["status"] = "HOLD"
    return result
