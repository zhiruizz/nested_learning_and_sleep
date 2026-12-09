"""Reconcile the signed EWC pair counts with top-level model pre-hooks."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re


SCHEMA = "nls.ewc-forward-accounting.v1"
PATHS = ("historical", "cuda_full", "cache_prefix", "cache_suffix")
FIELDS = ("logical_candidates", "full_forwards", "reference_input_tokens",
          "physical_prefills", "prefill_tokens", "suffix_forwards", "suffix_tokens")


class AccountingError(ValueError):
    def __init__(self, code, **evidence):
        super().__init__(code)
        self.evidence = {"code": code, **evidence}


def require(condition, **location):
    if not condition:
        raise AccountingError("EWC_FORWARD_EVIDENCE_INVALID", **location)


def compare(expected, observed, **location):
    if observed != expected:
        raise AccountingError("EWC_FORWARD_ACCOUNTING_MISMATCH", **location,
                              expected=expected, observed=observed, delta=observed - expected)


def natural(value):
    return type(value) is int and value >= 0


def check_counts(expected, reported, **location):
    require(isinstance(reported, dict) and reported.keys() == expected.keys(), **location)
    for field, value in expected.items():
        require(natural(reported[field]), measure=field, **location)
        compare(value, reported[field], measure=field, **location)


def check_calls(row, spans):
    """Each event is [input_ids width, attention_mask width], with batch size one."""
    row_id = row["id"]
    prefix = row["prefix_tokens"]
    paths = row["paths"]
    require(natural(prefix) and prefix > 0 and isinstance(paths, dict) and set(paths) == set(PATHS),
            row_id=row_id, source="hook")
    full = prefix + max(length for _, length in spans)
    full_calls = [(full, full)] * len(spans)
    expected = {"historical": full_calls, "cuda_full": full_calls, "cache_prefix": [(prefix, prefix)],
                "cache_suffix": [(length - 1, prefix + length - 1) for _, length in spans]}
    for path in PATHS:
        calls = paths[path]
        location = {"row_id": row_id, "source": "hook", "path": path}
        require(isinstance(calls, list), **location)
        compare(len(expected[path]), len(calls), measure="model_forwards", **location)
        for index, (widths, observed) in enumerate(zip(expected[path], calls, strict=True)):
            call = location | {"call_index": index}
            if path != "cache_prefix":
                call["class_id"] = spans[index][0]
            require(isinstance(observed, list) and len(observed) == 2
                    and all(natural(width) and width > 0 for width in observed), **call)
            compare(widths[0], observed[0], measure="model_input_tokens", **call)
            compare(widths[1], observed[1], measure="attention_mask_width", **call)


class ForwardAccounting:
    """One score phase. Use after binding the checkpoint, inside the existing phase meter."""

    def __init__(self, checkpoint_sha256):
        self.receipt = {"schema": SCHEMA, "checkpoint_sha256": checkpoint_sha256, "rows": []}
        self._model = self._spans = self._row = self._path = None

    @contextmanager
    def observe(self, model, candidates):
        require(self._model is None, source="hook_reentry")
        self._spans = tuple((label, len(span)) for label, span in candidates)
        require(bool(self._spans) and all(length >= 2 for _, length in self._spans), source="candidate_spans")
        handle = model.register_forward_pre_hook(self.count_forward, with_kwargs=True)
        self._model = model
        try:
            yield
        finally:
            handle.remove()
            self._model = self._spans = None

    @contextmanager
    def row(self, row_id, prefix_tokens):
        require(self._model is not None and self._row is None, source="row_scope", row_id=row_id)
        self._row = {"id": row_id, "prefix_tokens": prefix_tokens, "paths": {path: [] for path in PATHS}}
        try:
            yield
            check_calls(self._row, self._spans)
            self.receipt["rows"].append(self._row)
        except Exception as exc:
            if not isinstance(exc, AccountingError):
                exc.ewc_observed_row = self._row
            raise
        finally:
            self._row = None

    @contextmanager
    def path(self, name):
        require(self._row is not None and self._path is None and name in PATHS, source="path_scope", path=name)
        self._path = name
        try:
            yield
        finally:
            self._path = None

    def count_forward(self, model, args, kwargs):
        if model is not self._model or self._row is None or self._path is None:
            raise AccountingError("EWC_FORWARD_UNSCOPED", row_id=self._row["id"] if self._row else None)
        location = {"source": "hook", "row_id": self._row["id"], "path": self._path}
        ids, mask = kwargs.get("input_ids"), kwargs.get("attention_mask")
        shape = tuple(getattr(ids, "shape", ()))
        mask_shape = tuple(getattr(mask, "shape", ()))
        require(not args and len(shape) == len(mask_shape) == 2 and shape[0] == mask_shape[0] == 1,
                measure="input_or_mask_shape", **location)
        require(kwargs.get("use_cache") is (self._path in ("cache_prefix", "cache_suffix")),
                measure="use_cache", **location)
        self._row["paths"][self._path].append([ids.numel(), mask_shape[1]])


def reconcile(score, dev_cost, receipt):
    """Check ordered rows, signed row/stage counts and the independent phase delta."""
    checkpoint = score["checkpoint_sha256"]
    require(receipt["schema"] == SCHEMA and isinstance(checkpoint, str)
            and re.fullmatch(r"[0-9a-f]{64}", checkpoint) is not None
            and checkpoint == receipt["checkpoint_sha256"], source="checkpoint_binding")
    rows, measured = score["predictions"], receipt["rows"]
    require(isinstance(rows, list) and bool(rows) and isinstance(measured, list), source="stage_rows")
    require(natural(score["actual_dev_rows"]), source="actual_dev_rows")
    compare(len(rows), score["actual_dev_rows"], source="actual_dev_rows")
    compare(len(rows), len(measured), source="hook_rows")
    ids = [row["id"] for row in rows]
    require(all(isinstance(row_id, str) and row_id for row_id in ids) and len(set(ids)) == len(ids), source="stage_rows")
    order = rows[0]["candidate_order"]
    require(isinstance(order, list) and len(order) in range(10, 151, 10)
            and all(isinstance(label, str) and label for label in order)
            and len(set(order)) == len(order), source="stage_candidate_order")
    totals = dict.fromkeys(FIELDS, 0)
    breakdown = {path: {"model_forwards": 0, "model_input_tokens": 0} for path in PATHS}
    for signed, observed in zip(rows, measured, strict=True):
        row_id = signed["id"]
        require(signed["candidate_order"] == order and observed["id"] == row_id,
                row_id=row_id, source="row_binding")
        rankings = signed["ranking"]
        by_class = {item["class_id"]: item for item in rankings}
        require(set(by_class) == set(order) and len(rankings) == len(order), row_id=row_id, source="ranking")
        spans = []
        for label in order:
            entry = by_class[label]
            logprobs = entry["logprobs"]
            require(entry["includes_EOS"] is True and isinstance(logprobs, list) and len(logprobs) >= 2,
                    row_id=row_id, class_id=label, source="EOS_span")
            spans.append((label, len(logprobs)))
        check_calls(observed, spans)
        physical = {}
        for path, events in observed["paths"].items():
            physical[path] = len(events), sum(width for width, _ in events)
            breakdown[path]["model_forwards"] += physical[path][0]
            breakdown[path]["model_input_tokens"] += physical[path][1]
        full_forwards, reference_tokens = physical["cuda_full"]
        prefills, prefix_tokens = physical["cache_prefix"]
        suffix_forwards, suffix_tokens = physical["cache_suffix"]
        expected = {"logical_candidates": len(order), "full_forwards": full_forwards,
                    "reference_input_tokens": reference_tokens, "physical_prefills": prefills,
                    "prefill_tokens": prefix_tokens, "suffix_forwards": suffix_forwards,
                    "suffix_tokens": suffix_tokens}
        check_counts(expected, signed["query_prefill_pair"]["counts"], source="signed_row", row_id=row_id)
        for field in FIELDS:
            totals[field] += expected[field]
    check_counts(totals, score["query_prefill_counts"], source="signed_stage")
    require(natural(score["candidate_scans"]), source="candidate_scans")
    compare(totals["logical_candidates"], score["candidate_scans"], source="candidate_scans")
    physical_totals = {field: sum(path[field] for path in breakdown.values())
                       for field in ("model_forwards", "model_input_tokens")}
    check_counts(physical_totals, {field: dev_cost[field] for field in physical_totals}, source="phase_meter")
    return {"status": "PAIRED_FORWARD_ACCOUNTING_VERIFIED", "checkpoint_sha256": checkpoint,
            "rows": len(rows), "counts": totals, "physical": breakdown, "physical_totals": physical_totals}


def check_stage(evidence):
    require(evidence["schema"] == "nls.ewc-native-stage.v1", source="stage_schema")
    return reconcile(evidence["score"], evidence["cost"]["dev"], evidence["forward_accounting"])


def unique_fields(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("duplicate JSON field")
    return result


def reject_constant(value):
    raise ValueError("nonfinite JSON value: " + value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage_evidence", type=Path)
    args = parser.parse_args()
    try:
        evidence = json.loads(args.stage_evidence.read_bytes(), object_pairs_hook=unique_fields,
                              parse_constant=reject_constant)
        result = check_stage(evidence)
    except AccountingError as exc:
        print(json.dumps({"status": "HOLD", "diagnostic": exc.evidence}))
        return 2 if str(exc) == "EWC_FORWARD_EVIDENCE_INVALID" else 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        print(json.dumps({"status": "HOLD", "diagnostic": {"code": "EWC_FORWARD_EVIDENCE_INVALID",
                                                           "exception": type(exc).__name__}}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
