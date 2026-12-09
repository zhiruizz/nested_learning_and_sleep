"""R3 fold witnesses: actual FP32 local/full forward and BF16 score-order drift."""
from __future__ import annotations

import copy
import math

import torch


ATOL = 2e-6
RTOL = 2e-5
RELATIVE_ES = 1e-3


def compare_fp32(before, after, scope):
    a = before.detach().to(device="cpu", dtype=torch.float32)
    b = after.detach().to(device="cpu", dtype=torch.float32)
    if a.shape != b.shape:
        raise ValueError("R3_FOLD_SHAPE_MISMATCH:" + scope)
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise ValueError("R3_FOLD_NONFINITE:" + scope)
    e = float((b - a).abs().max().item()) if a.numel() else 0.0
    s = float(a.abs().max().item()) if a.numel() else 0.0
    if s == 0.0:
        if e != 0.0:
            raise ValueError("R3_FOLD_ZERO_REFERENCE_NONZERO_ERROR:" + scope)
        relative = 0.0
    else:
        relative = e / s
    allclose = bool(torch.allclose(a, b, atol=ATOL, rtol=RTOL))
    if not allclose:
        raise ValueError("R3_FOLD_ATOL_RTOL:" + scope)
    if e > RELATIVE_ES * s:
        raise ValueError("R3_FOLD_RELATIVE_ES:" + scope)
    return {"scope": scope, "elements": a.numel(), "max_abs_error_E": e,
            "max_abs_reference_S": s, "E_over_S": relative,
            "allclose_atol_2e-6_rtol_2e-5": allclose,
            "E_le_1e-3_S": True}


def live_fold_gate(before, after):
    """Apply the frozen runtime-dtype rule without FP32 tolerance on BF16 logits.

    FP32 remains a hard elementwise gate. BF16 is checked for finite, shape- and
    dtype-bound evidence here; its frozen same-task EOS-inclusive ranking gate
    runs after the fold in score_order_stability.
    """
    if not isinstance(before, torch.Tensor) or not isinstance(after, torch.Tensor):
        raise ValueError("R3_FOLD_LIVE_TENSOR_REQUIRED")
    if before.shape != after.shape:
        raise ValueError("R3_FOLD_SHAPE_MISMATCH:live_runtime")
    if before.dtype != after.dtype:
        raise ValueError("R3_FOLD_RUNTIME_DTYPE_CHANGED")
    if not bool(torch.isfinite(before).all()) or not bool(torch.isfinite(after).all()):
        raise ValueError("R3_FOLD_NONFINITE:live_runtime")
    if before.dtype == torch.float32:
        return {"runtime_dtype": "torch.float32", "gate": "FP32_HARD_ELEMENTWISE",
                "metrics": compare_fp32(before, after, "live_runtime_fp32")}
    if before.dtype == torch.bfloat16:
        a, b = before.detach().float(), after.detach().float()
        drift = float((b - a).abs().max().item()) if a.numel() else 0.0
        return {"runtime_dtype": "torch.bfloat16", "gate": "BF16_SAME_TASK_SCORE_ORDER",
                "max_abs_logit_drift_for_report": drift,
                "elementwise_fp32_tolerance_applied": False,
                "score_order_gate": "REQUIRED_AFTER_FOLD"}
    raise ValueError("R3_FOLD_UNSUPPORTED_RUNTIME_DTYPE")


def fp32_transaction_fold_witness(backend, event_id):
    """Run one exact active transaction on isolated FP32 copies on host CPU.

    The copy starts from the real checked model and active student, preserves their
    relationship through deepcopy, converts all floating tensors to FP32, refreshes
    only the copy's static pins, and consumes the copy once. It does not mutate the
    live model or add CUDA work to the experiment.
    """
    live_model_sha = backend.state_hash(backend.model.state_dict())
    live_book = backend.tx.export()
    live_event = copy.deepcopy(backend.tx.events.get(event_id))
    tx = copy.deepcopy(backend.tx)
    if tx.active != event_id or tx.student is None:
        raise ValueError("R3_FOLD_FP32_TRANSACTION_BINDING")
    tx.model.to(device="cpu", dtype=torch.float32)
    tx.student.to(device="cpu", dtype=torch.float32)
    if len(tx.model.model.layers) != 28:
        raise ValueError("R3_FOLD_FP32_FULL_28_LAYER_MODEL_REQUIRED")
    layers_before = tx.student.model.layers
    layers_after = tx.model.model.layers
    if len(layers_before) != 28 or len(layers_after) != 28:
        raise ValueError("R3_FOLD_FP32_FULL_28_LAYER_MODEL_REQUIRED")
    fresh = {}
    for layer_index in range(28):
        mlp_before = layers_before[layer_index].mlp
        mlp_after = layers_after[layer_index].mlp
        if not (hasattr(mlp_before, "nodes") and hasattr(mlp_after, "nodes")):
            raise ValueError("R3_FOLD_FP32_NATIVE_MLP_REQUIRED")
        for level in range(4):
            before_binding = tx.static_binding(mlp_before.binding_for(level))
            after_binding = tx.static_binding(mlp_after.binding_for(level))
            if before_binding != after_binding:
                raise ValueError("R3_FOLD_FP32_STATIC_BINDING_MISMATCH")
            fresh[(layer_index, level)] = after_binding
    tx.role_bindings[event_id] = fresh

    task = backend.current_task
    if not isinstance(task, dict) or not isinstance(task.get("probe_ids"), list) or not task["probe_ids"]:
        raise ValueError("R3_FOLD_FP32_BOUND_PROBE_MISSING")
    ids = torch.tensor([task["probe_ids"]], dtype=torch.long, device="cpu")
    local_inputs = {}
    local_outputs = {}
    handles = []
    for i, layer in enumerate(layers_before):
        def capture(module, args, output, index=i):
            if not args or not isinstance(args[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                raise ValueError("R3_FOLD_FP32_LOCAL_CAPTURE_SHAPE")
            local_inputs[index] = args[0].detach().clone()
            local_outputs[index] = output.detach().clone()
        handles.append(layer.mlp.register_forward_hook(capture))
    try:
        tx.student.eval()
        tx.model.eval()
        with torch.inference_mode():
            full_before = tx.student(input_ids=ids).logits.detach().float().cpu().clone()
    finally:
        for handle in handles:
            handle.remove()
    if set(local_inputs) != set(range(28)) or set(local_outputs) != set(range(28)):
        raise ValueError("R3_FOLD_FP32_LOCAL_CAPTURE_COVERAGE")
    tx.ready(event_id)
    tx.commit_joint(event_id)
    local_metrics = []
    with torch.inference_mode():
        for i, layer in enumerate(layers_after):
            after_local = layer.mlp(local_inputs[i]).detach().float().cpu()
            local_metrics.append(compare_fp32(local_outputs[i], after_local, "layer:" + str(i)))
        full_after = tx.model(input_ids=ids).logits.detach().float().cpu().clone()
    full_metrics = compare_fp32(full_before, full_after, "full_network")
    unchanged = (backend.state_hash(backend.model.state_dict()) == live_model_sha and
                 backend.tx.export() == live_book and
                 backend.tx.events.get(event_id) == live_event)
    if not unchanged:
        raise ValueError("R3_FOLD_FP32_WITNESS_MUTATED_LIVE_STATE")
    return {
        "schema": "NLS_R3_FP32_FOLD_WITNESS_V1",
        "scope": "CPU_FIXTURE" if backend.fixture else "SAME_CHECKED_MODEL_COPIED_TO_HOST_FP32",
        "device_of_reference": "cpu",
        "source_model_runtime_dtype": str(next(backend.model.parameters()).dtype),
        "reference_dtype": "torch.float32",
        "reference_is_full_28_layer": True,
        "probe_token_count": len(task["probe_ids"]),
        "local_layer_count": len(local_metrics),
        "local_max_E": max(x["max_abs_error_E"] for x in local_metrics),
        "local_max_E_over_S": max(x["E_over_S"] for x in local_metrics),
        "local_all_28_pass": True,
        "full_network": full_metrics,
        "single_copy_event_consumption": tx.events[event_id]["consumptions"] == 1,
        "live_transaction_unchanged": unchanged,
        "production_or_science_pass": False,
        "scientific_gates": "HOLD",
    }


def score_order_stability(before_rows, after_rows):
    """Compare same-query BF16 per-class scores and enforce the drift-bound order."""
    if not isinstance(before_rows, list) or not before_rows or not isinstance(after_rows, list):
        raise ValueError("R3_FOLD_BF16_SCORE_ROWS_MISSING")
    if len(before_rows) != len(after_rows):
        raise ValueError("R3_FOLD_BF16_SCORE_ROW_COUNT")
    after_by_id = {r.get("id"): r for r in after_rows if isinstance(r, dict)}
    if len(after_by_id) != len(after_rows) or None in after_by_id:
        raise ValueError("R3_FOLD_BF16_SCORE_ROW_ID")
    max_drift = 0.0
    sum_drift = 0.0
    class_values = 0
    near_ties = 0
    robust_pairs = 0
    robust_violations = 0
    changed_pairs = 0
    winner_changes = 0
    candidate_count = None
    for old in before_rows:
        if not isinstance(old, dict) or old.get("id") not in after_by_id:
            raise ValueError("R3_FOLD_BF16_SCORE_ROW_BINDING")
        new = after_by_id[old["id"]]
        order = old.get("candidate_order")
        if not isinstance(order, list) or len(order) != len(set(order)):
            raise ValueError("R3_FOLD_BF16_CANDIDATE_ORDER")
        if order != new.get("candidate_order"):
            raise ValueError("R3_FOLD_BF16_CANDIDATE_ORDER_CHANGED")
        means0, means1 = old.get("class_scores"), new.get("class_scores")
        totals0, totals1 = old.get("class_totals"), new.get("class_totals")
        if not all(isinstance(v, list) and len(v) == len(order) for v in (means0, means1, totals0, totals1)):
            raise ValueError("R3_FOLD_BF16_SCORE_SHAPE")
        if candidate_count is None:
            candidate_count = len(order)
        elif candidate_count != len(order):
            raise ValueError("R3_FOLD_BF16_CANDIDATE_COUNT_DRIFT")
        for x in means0 + means1 + totals0 + totals1:
            if type(x) not in (int, float) or not math.isfinite(x):
                raise ValueError("R3_FOLD_BF16_SCORE_NONFINITE")
        drift = [abs(float(b) - float(a)) for a, b in zip(means0, means1)]
        max_drift = max(max_drift, max(drift, default=0.0))
        sum_drift += sum(drift)
        class_values += len(drift)
        rank0 = sorted(range(len(order)), key=lambda i: (-means0[i], -totals0[i], order[i]))
        rank1 = sorted(range(len(order)), key=lambda i: (-means1[i], -totals1[i], order[i]))
        pos1 = {index: position for position, index in enumerate(rank1)}
        pos0 = {index: position for position, index in enumerate(rank0)}
        if rank0 and rank1 and order[rank0[0]] != order[rank1[0]]:
            winner_changes += 1
        for a_pos in range(len(rank0)):
            i = rank0[a_pos]
            for j in rank0[a_pos + 1:]:
                gap = float(means0[i]) - float(means0[j])
                bound = drift[i] + drift[j]
                if abs(gap) <= bound:
                    near_ties += 1
                if gap > bound:
                    robust_pairs += 1
                    if float(means1[i]) <= float(means1[j]):
                        robust_violations += 1
                if (pos1[i] < pos1[j]) != (pos0[i] < pos0[j]):
                    changed_pairs += 1
    result = {
        "schema": "NLS_R3_BF16_FOLD_SCORE_STABILITY_V1",
        "scope": "same_bound_validation_rows_and_order",
        "rows": len(before_rows),
        "candidate_count": candidate_count,
        "class_score_values": class_values,
        "max_abs_mean_score_drift": max_drift,
        "mean_abs_mean_score_drift": sum_drift / class_values if class_values else 0.0,
        "rank_changed_pair_count": changed_pairs,
        "near_tie_pair_count": near_ties,
        "robust_pair_count": robust_pairs,
        "robust_order_violations": robust_violations,
        "winner_changed_rows": winner_changes,
        "robust_order_preserved": robust_violations == 0,
        "metric_order": "EOS-inclusive mean-logprob, total-logprob, class-id",
        "scientific_gates": "HOLD",
    }
    return result
