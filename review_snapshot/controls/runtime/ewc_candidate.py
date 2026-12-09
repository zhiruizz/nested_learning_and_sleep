"""Candidate stage runner for preregistered EWC preview and CPU replay."""

from contextlib import contextmanager, nullcontext
import fcntl
from io import BytesIO
import os
from pathlib import Path
import random
import re
import tempfile

import torch

from . import ewc_initialization as init_evidence
from .ewc_lora import (BASE_WEIGHTS_SHA256, OPTIMIZER, awake, canonical, digest,
                       estimate_fisher, init_stream, logits, owned, register_lora, tensor_bytes, tensor_digest)
from .row_math import selected_logprobs
from .scoring import SharedCandidateScorer, require_context_budget


GRID = (100, 10000, 1000000)
SEEDS = (91241, 91242, 91243)
EOS = PAD = 151643
TEMPLATE = "Classify intent.\nQuery: {}\nIntent:"
SCHEMA = "nls.c.ewc-candidate-stage.v1"


def pin(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("EWC_BAD_PIN")
    return value


def row_ids(rows):
    return [r.row_id for r in rows]


def rng_state(device):
    return {"python": random.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_device": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(device, state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_device"], device)


def pack(value):
    output = BytesIO()
    torch.save(value, output)
    return output.getvalue()


def unpack(raw):
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def base_tensors(model):
    return {n: p for n, p in model.state_dict().items() if ".lora_A." not in n and ".lora_B." not in n}


def load_parameters(params, values):
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(values[name])


def stage_tensor(tensor, shape, device, *, nonnegative=False):
    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
            or tensor.dtype != torch.float32 or tensor.shape != shape):
        raise ValueError("EWC_CHECKPOINT_TENSOR")
    staged = tensor.detach().to(device=device, copy=True)
    if not bool(torch.isfinite(staged).all()):
        raise ValueError("EWC_CHECKPOINT_TENSOR")
    if nonnegative and bool((staged < 0).any()):
        raise ValueError("EWC_CHECKPOINT_NEGATIVE_FISHER")
    return staged


def stage_tensors(params, values, device, *, nonnegative=False):
    if not isinstance(values, dict) or tuple(values) != tuple(params):
        raise ValueError("EWC_CHECKPOINT_TENSOR_KEYS")
    return {name: stage_tensor(values[name], reference.shape, device, nonnegative=nonnegative)
            for name, reference in params.items()}


def validate_rng(device, state):
    if not isinstance(state, dict) or set(state) != {"python", "torch_cpu", "torch_device"}:
        raise ValueError("EWC_CHECKPOINT_RNG")
    try:
        random.Random().setstate(state["python"])
        torch.Generator(device="cpu").set_state(state["torch_cpu"])
        if device.type == "cuda":
            torch.Generator(device=device).set_state(state["torch_device"])
        elif state["torch_device"] is not None:
            raise ValueError("unexpected device RNG")
    except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
        raise ValueError("EWC_CHECKPOINT_RNG") from exc


def publish(path, payload):
    """Link a fully written checkpoint without replacing any committed stage."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(payload)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class CandidateRun:
    adamw_observer = None
    def __init__(self, *, adapter, tokenizer, model_factory, directory, run_id, cohort, seed,
                 coefficient, base_sha256, runtime_sha256, source_pins, fixture_layout=None,
                 base_preregistration_sha256=None, initialization_addendum_sha256=None):
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("EWC_RUN_ID")
        if cohort != "preview":
            raise ValueError("EWC_FORMAL_LAMBDA_UNLOCKED")
        if type(seed) is not int or seed not in SEEDS:
            raise ValueError("EWC_PREVIEW_SEED")
        self.fixture = fixture_layout is not None
        contracts = {"base_preregistration_sha256": base_preregistration_sha256,
                     "initialization_addendum_sha256": initialization_addendum_sha256}
        if self.fixture:
            if any(value is not None for value in contracts.values()):
                raise ValueError("EWC_CPU_FIXTURE_ADDENDUM")
        else:
            init_evidence.check_contracts(contracts)
        if type(coefficient) is not int or coefficient not in (GRID + (0,) if self.fixture else GRID):
            raise ValueError("EWC_LAMBDA_GRID")
        if not self.fixture and (base_sha256 != BASE_WEIGHTS_SHA256 or tokenizer.eos_token_id != EOS):
            raise ValueError("EWC_BASE_OR_EOS_PIN")
        self.adapter, self.tokenizer, self.model_factory = adapter, tokenizer, model_factory
        self.fixture_layout = fixture_layout
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model = model_factory().eval()
        self.device = next(self.model.parameters()).device
        stream = init_stream(self.device, seed, self.fixture)
        if not torch.are_deterministic_algorithms_enabled():
            raise ValueError("EWC_DETERMINISTIC_ALGORITHMS_REQUIRED")
        if self.device.type == "cuda" and (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
            raise ValueError("EWC_TF32_FORBIDDEN")
        self.seed = seed
        probe = tokenizer.encode(TEMPLATE.format("check balance"), False)
        with torch.no_grad():
            bare = logits(self.model, probe, [1] * len(probe)).clone()
        self.params = register_lora(self.model, seed, fixture_layout)
        with torch.no_grad():
            if not torch.equal(bare, logits(self.model, probe, [1] * len(probe))):
                raise ValueError("EWC_ZERO_ADAPTER_LOGITS")
        self.optimizer = torch.optim.AdamW(tuple(self.params.values()), **OPTIMIZER)
        self.optimizer_groups = self.optimizer.state_dict()["param_groups"]
        self.base_state_sha256 = tensor_digest(base_tensors(self.model))
        self.binding = {
            "arm": "EWC", "scope": "CPU_FIXTURE" if self.fixture else "QWEN_PREVIEW_CANDIDATE",
            "run_id": run_id, "cohort": cohort, "seed": seed, "lambda": coefficient,
            "base_file_sha256": pin(base_sha256), "runtime_manifest_sha256": pin(runtime_sha256),
            "base_tensor_sha256": self.base_state_sha256, "source_pins": source_pins,
            "optimizer": OPTIMIZER,
            "tensor_manifest": [[n, list(p.shape), str(p.dtype)] for n, p in self.params.items()],
        }
        if self.fixture:
            self.binding["initialization_sha256"] = tensor_digest(self.params)
        else:
            self.initialization_bytes = b"".join(tensor_bytes(p) for p in self.params.values())
            digests = init_evidence.content_digests(self.binding["tensor_manifest"], self.initialization_bytes)
            self.binding.update(contracts, initialization_stream=stream, model=init_evidence.MODEL,
                                initialization_payload=init_evidence.payload_descriptor(self.initialization_bytes),
                                **digests)
        self.stage, self.parent, self.reference, self.cumulative = 0, None, None, None
        self.failed = False

    def bind_initialization(self, output, allocation, witness_sha, capture):
        """Publish or check the original witness before any stage work."""
        if self.fixture or self.stage or "initialization_witness_sha256" in self.binding:
            raise ValueError("EWC_INITIALIZATION_STATE")
        init_evidence.validate_allocation(allocation)
        path = output / init_evidence.WITNESS_PATH
        if witness_sha is None:
            witness = dict(self.binding, schema=init_evidence.WITNESS_SCHEMA, allocation=allocation)
            raw = init_evidence.canonical(witness) + b"\n"
            publish(output / init_evidence.PAYLOAD_PATH, self.initialization_bytes)
            publish(path, raw)
            witness_sha = digest(raw)
        init_evidence.read_witness(path, witness_sha, capture, self.binding)
        self.binding["initialization_witness_sha256"] = witness_sha
        del self.initialization_bytes
        return witness_sha

    def _require_initialization(self):
        if not self.fixture:
            pin(self.binding.get("initialization_witness_sha256"))

    def _views(self, stage):
        key = {"cohort": self.binding["cohort"], "seed": self.seed, "stage": stage}
        return self.adapter.training(**key), self.adapter.evaluation(**key)

    def _candidates(self, evaluation):
        return tuple((label, tuple(self.tokenizer.encode(" " + label, False)) + (self.tokenizer.eos_token_id,))
                     for label in evaluation.ordered_candidates)

    def _stage_binding(self, stage, training, evaluation, candidates):
        return {
            "stage": stage, "parent_checkpoint_sha256": self.parent,
            "seen_classes_and_spans_sha256": digest(canonical(candidates)),
            "current_train_ids_sha256": digest(canonical(row_ids(training.current_train))),
            "awake_ids_sha256": digest(canonical(row_ids(training.paired_awake))),
            "fisher_ids_sha256": digest(canonical(row_ids(training.current_train))),
            "dev_ids_sha256": digest(canonical(row_ids(evaluation.seen_dev))),
        }

    def _copy_model(self, values):
        before = rng_state(self.device)
        try:
            model = self.model_factory()
            if model is self.model or next(model.parameters()).device != self.device:
                raise ValueError("EWC_COPY_MODEL_DEVICE_OR_ALIAS")
            params = register_lora(model, self.seed, self.fixture_layout)
            if tensor_digest(base_tensors(model)) != self.base_state_sha256:
                raise ValueError("EWC_COPY_BASE_MISMATCH")
            load_parameters(params, values)
            return model, params
        finally:
            restore_rng(self.device, before)

    def _optimizer_payload(self):
        # Serialize optimizer values independently of object aliases introduced by load_state_dict.
        raw = self.optimizer.state_dict()
        if raw["param_groups"] != self.optimizer_groups:
            raise ValueError("EWC_OPTIMIZER_GROUP_CHANGED")
        slots = ("step", "exp_avg", "exp_avg_sq")
        state = {index: {slot: values[slot].detach().cpu().clone() for slot in slots}
                 for index, values in sorted(raw["state"].items())}
        return {"state": state, "param_groups": self.optimizer_groups}

    def _state_audit(self):
        return {"theta": tensor_digest(self.params), "optimizer": digest(pack(self._optimizer_payload())),
                "anchor": tensor_digest(self.reference or {}), "cumulative": tensor_digest(self.cumulative or {}),
                "rng": digest(pack(rng_state(self.device))), "base": tensor_digest(base_tensors(self.model))}

    def checkpoint_path(self, stage):
        return self.directory / f"stage-{stage:02d}.pt"

    @contextmanager
    def _stage_lock(self):
        with (self.directory / ".ewc.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def advance(self):
        self._require_initialization()
        stage = self.stage + 1
        path = self.checkpoint_path(stage)
        with self._stage_lock():
            if self.failed or path.exists():
                raise ValueError("EWC_STAGE_ALREADY_COMMITTED_OR_DIRTY")
            if self.parent is not None and digest(self.checkpoint_path(self.stage).read_bytes()) != self.parent:
                raise ValueError("EWC_ADVANCE_PARENT")
            training, evaluation = self._views(stage)
            stage_binding = self._stage_binding(stage, training, evaluation, self._candidates(evaluation))
            self.failed = True
            observation = self.adamw_observer
            update_scope = nullcontext() if observation is None else observation.awake_steps(
                self.optimizer, self.params, stage=stage)
            with update_scope:
                updates = awake(self.model, self.params, self.optimizer, self.tokenizer, training.paired_awake,
                                self.reference, self.cumulative, self.binding["lambda"])
            anchor = owned(self.params)
            before = self._state_audit()
            fisher_model, fisher_params = self._copy_model(anchor)
            frozen_fisher = tensor_digest(fisher_params)
            fisher, cumulative, rows = estimate_fisher(fisher_model, fisher_params, self.tokenizer,
                                                        training.current_train, self.cumulative)
            after = self._state_audit()
            if (before != after or before["base"] != self.base_state_sha256
                    or before["theta"] != tensor_digest(anchor)
                    or tensor_digest(fisher_params) != frozen_fisher
                    or tensor_digest(base_tensors(fisher_model)) != self.base_state_sha256):
                raise ValueError("EWC_FISHER_MUTATION")
            if digest(canonical([r[0] for r in rows])) != stage_binding["fisher_ids_sha256"]:
                raise ValueError("EWC_FISHER_ORDER")
            metrics = {
                "optimizer_steps": len(updates), "fisher_rows": len(rows),
                "awake_input_tokens": sum(row[1] for row in updates),
                "awake_target_tokens": sum(row[2] for row in updates),
                "fisher_input_tokens": sum(row[1] for row in rows),
                "fisher_target_tokens": sum(row[2] for row in rows),
                "fisher_sha256": tensor_digest(fisher), "fisher_dtype": "torch.float64",
                **({} if self.fixture else {"fisher_device": str(self.device),
                    "cumulative_device": str(next(iter(cumulative.values())).device),
                    "fisher_row_loss_readback": "one_stage_boundary_vector"}),
                "fisher_zero_coordinates": sum(torch.count_nonzero(t == 0).item() for t in fisher.values()),
                "fisher_max": max(t.max().item() for t in fisher.values()),
                "fisher_live_state_before": before, "fisher_live_state_after": after,
                "awake_trace": updates, "fisher_trace": rows,
            }
            export_scope = nullcontext() if observation is None else observation.window(
                "checkpoint_export", stage=stage, segment="checkpoint_pack_publish", checkpoint_stage=stage,
                metadata=lambda: observation.optimizer_snapshot(self.optimizer, self.params))
            with export_scope:
                payload = pack({
                    "schema": SCHEMA, "run": self.binding, "stage": stage_binding,
                    "cursor": {"next_stage": stage + 1, "next_awake_row": 0, "committed_stages": stage},
                    "theta": owned(self.params, "cpu"), "anchor": owned(anchor, "cpu"),
                    "cumulative": owned(cumulative, "cpu"),
                    "optimizer": self._optimizer_payload(), "rng": rng_state(self.device), "metrics": metrics,
                })
                publish(path, payload)
            self.parent, self.stage = digest(payload), stage
            self.reference, self.cumulative = anchor, cumulative
            self.failed = False
            return {"checkpoint_sha256": self.parent, "stage": stage_binding, "metrics": metrics}

    def _read_checkpoint(self, stage, expected_sha256, parent_sha256, *, capture=None):
        self._require_initialization()
        path = self.checkpoint_path(stage)
        raw = path.read_bytes() if capture is None else capture(path, expected_sha256)
        if digest(raw) != pin(expected_sha256):
            raise ValueError("EWC_CHECKPOINT_DIGEST")
        saved = unpack(raw)
        training, evaluation = self._views(stage)
        candidates = self._candidates(evaluation)
        expected = self._stage_binding(stage, training, evaluation, candidates)
        expected["parent_checkpoint_sha256"] = None if stage == 1 else pin(parent_sha256)
        if stage == 1 and parent_sha256 is not None:
            raise ValueError("EWC_CHECKPOINT_PARENT")
        if (saved["schema"] != SCHEMA or saved["run"] != self.binding or saved["stage"] != expected
                or saved["cursor"] != {"next_stage": stage + 1, "next_awake_row": 0, "committed_stages": stage}):
            raise ValueError("EWC_CHECKPOINT_BINDING")
        for name in ("theta", "anchor", "cumulative"):
            saved[name] = stage_tensors(self.params, saved[name], self.device, nonnegative=name == "cumulative")
        if any(not torch.equal(tensor.contiguous().view(torch.int32), saved["anchor"][name].contiguous().view(torch.int32))
               for name, tensor in saved["theta"].items()):
            raise ValueError("EWC_CHECKPOINT_ANCHOR")
        saved["optimizer"] = self._stage_optimizer(saved["optimizer"], stage)
        validate_rng(self.device, saved["rng"])
        return saved, evaluation, candidates

    def _stage_optimizer(self, optimizer, stage):
        if not isinstance(optimizer, dict) or set(optimizer) != {"param_groups", "state"}:
            raise ValueError("EWC_CHECKPOINT_OPTIMIZER")
        groups, slots = optimizer["param_groups"], optimizer["state"]
        names = tuple(self.params)
        if (groups != self.optimizer_groups or not isinstance(slots, dict)
                or tuple(slots) != tuple(range(len(names))) or any(type(i) is not int for i in slots)):
            raise ValueError("EWC_CHECKPOINT_OPTIMIZER")
        staged = {}
        for i, n in enumerate(names):
            slot = slots[i]
            if not isinstance(slot, dict) or slot.keys() != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("EWC_CHECKPOINT_OPTIMIZER_SLOT")
            step = stage_tensor(slot["step"], (), self.device)
            if not bool(step == 200 * stage):
                raise ValueError("EWC_CHECKPOINT_OPTIMIZER_STEP")
            staged[i] = {"step": step, **{
                key: stage_tensor(slot[key], self.params[n].shape, self.device, nonnegative=key == "exp_avg_sq")
                for key in ("exp_avg", "exp_avg_sq")
            }}
        return {"param_groups": groups, "state": staged}

    def restore(self, stage, expected_sha256, *, parent_sha256=None):
        if self.stage or self.failed:
            raise ValueError("EWC_RESTORE_REQUIRES_FRESH_RUN")
        saved, _, _ = self._read_checkpoint(stage, expected_sha256, parent_sha256)
        self._apply_restore(stage, expected_sha256, saved)

    def _apply_restore(self, stage, expected_sha256, saved):
        optimizer = torch.optim.AdamW(tuple(self.params.values()), **OPTIMIZER)
        # Non-capturable AdamW uses a CPU step counter. Only move the already checked scalar.
        for slot in saved["optimizer"]["state"].values():
            slot["step"] = slot["step"].cpu()
        optimizer.load_state_dict(saved["optimizer"])
        self.failed = True
        load_parameters(self.params, saved["theta"])
        self.optimizer = optimizer
        self.reference = saved["anchor"]
        self.cumulative = saved["cumulative"]
        restore_rng(self.device, saved["rng"])
        self.stage, self.parent, self.failed = stage, expected_sha256, False

    def score(self, stage, expected_sha256, *, parent_sha256=None, check_query_prefill=False):
        saved, evaluation, candidates = self._read_checkpoint(stage, expected_sha256, parent_sha256)
        model, params = self._copy_model(saved["theta"])
        return self._score_snapshot(saved, evaluation, candidates, model, params,
                                    expected_sha256, check_query_prefill)

    def score_fixed_stage_one(self, expected_sha256, *, restore, capture, dev_pin, dev_rows, forward_accounting):
        """Score the live committed model or its cold restoration under the same byte pins."""
        if self.failed or ((self.stage, self.parent) !=
                           ((0, None) if restore else (1, expected_sha256))):
            raise ValueError("EWC_FIXED_STAGE_ONE_STATE")
        observation = self.adamw_observer
        restore_scope = nullcontext() if not restore or observation is None else observation.window(
            "cold_restore_load", stage=1, segment="checkpoint_read_apply", checkpoint_stage=1,
            metadata=lambda: observation.optimizer_snapshot(self.optimizer, self.params))
        with restore_scope:
            saved, evaluation, candidates = self._read_checkpoint(1, expected_sha256, None, capture=capture)
            if saved["stage"]["dev_ids_sha256"] != dev_pin or len(evaluation.seen_dev) != dev_rows:
                raise ValueError("EWC_FIXED_STAGE_ONE_DEV")
            if restore:
                self._apply_restore(1, expected_sha256, saved)
        theta = tensor_digest(self.params)
        base = tensor_digest(base_tensors(self.model))
        if theta != tensor_digest(saved["theta"]) or base != self.base_state_sha256 or self.model.training:
            raise ValueError("EWC_FIXED_STAGE_ONE_WEIGHTS")
        frozen = {"base_tensor_sha256": base, "theta_sha256": theta}
        from .query_prefill import PrefillDrift
        try:
            result = self._score_snapshot(saved, evaluation, candidates, self.model, self.params,
                                          expected_sha256, check_query_prefill=True,
                                          forward_accounting=forward_accounting)
        except PrefillDrift as exc:
            exc.evidence["frozen_state"] = frozen
            raise
        return result, frozen

    def _score_snapshot(self, saved, evaluation, candidates, model, params,
                        expected_sha256, check_query_prefill, *, forward_accounting=None):
        if forward_accounting is not None and not check_query_prefill:
            raise ValueError("EWC_FORWARD_ACCOUNTING_REQUIRES_PAIR")
        if not evaluation.seen_dev:
            raise ValueError("EWC_EMPTY_DEV")
        prefixes = [tuple(self.tokenizer.encode(TEMPLATE.format(row.text), False)) for row in evaluation.seen_dev]
        require_context_budget(max(map(len, prefixes)), max(len(span) for _, span in candidates))

        def candidate_logprobs(tokens, attention, positions, targets):
            return selected_logprobs(logits(model, tokens, attention)[positions], targets).tolist()

        scorer = SharedCandidateScorer(candidate_logprobs, eos=self.tokenizer.eos_token_id,
                                       pad=getattr(self.tokenizer, "pad_token_id", PAD))
        scope = forward_accounting.path if forward_accounting is not None else nullcontext
        if check_query_prefill:
            from .query_prefill import PairedCudaScorer, PrefillDrift
            pair = PairedCudaScorer(model, lambda tokens, mask, positions: logits(model, tokens, mask)[positions],
                                    candidates=candidates, class_ids=evaluation.ordered_candidates,
                                    eos=self.tokenizer.eos_token_id, pad=getattr(self.tokenizer, "pad_token_id", PAD),
                                    padded_reference=True, scope=scope)
        before = self._state_audit()
        state = tensor_digest(model.state_dict())
        results = []
        observer = forward_accounting.observe(model, candidates) if forward_accounting is not None else nullcontext()
        with observer, torch.no_grad():
            for index, (row, prefix) in enumerate(zip(evaluation.seen_dev, prefixes, strict=True)):
                row_scope = forward_accounting.row(row.row_id, len(prefix)) if forward_accounting is not None else nullcontext()
                with row_scope:
                    with scope("historical"):
                        ranked, detail = scorer.score(prefix_ids=prefix, candidates=candidates)
                    record = {"id": row.row_id, "gold": row.label, "ranking": ranked, **detail}
                    if check_query_prefill:
                        try:
                            record["query_prefill_pair"] = pair.check(prefix_ids=prefix, historical=(ranked, detail))
                        except PrefillDrift as failure:
                            failure.evidence.update(row_id=row.row_id, row_index=index, snapshot_sha256=expected_sha256)
                            raise
                results.append(record)
        if (state != tensor_digest(model.state_dict()) or before != self._state_audit()
                or tensor_digest(params) != tensor_digest(saved["theta"])):
            raise ValueError("EWC_SCORE_MUTATION")
        return {"checkpoint_sha256": expected_sha256, "stage": saved["stage"],
                "correct": sum(row["predicted"] == row["gold"] for row in results),
                "actual_dev_rows": len(results), "candidate_scans": len(results) * len(candidates),
                "predictions": results,
                **({"query_prefill_counts": dict(pair.stats)} if check_query_prefill else {})}
