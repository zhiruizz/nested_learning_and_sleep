"""Opt-in source, metadata and Kineto capture for the real first EWC preview cell."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import get_native_id
from time import monotonic_ns
from uuid import uuid4


UNAVAILABLE = "unavailable"
CONTRACTS = {
    "base_preregistration_sha256": "contracts/EWC_METHOD_PREREG.json",
    "initialization_addendum_sha256": "contracts/EWC_CUDA_INIT_ADDENDUM.json",
}
SOURCES = (*CONTRACTS.values(), "runtime/ewc_lora.py", "runtime/ewc_candidate.py",
           "contracts/C_15_STAGE_CALL_CONTRACT.json")
PHASES = ("awake_update", "checkpoint_export", "cold_restore_load", "restored_awake_update")
SLOTS = ("step", "exp_avg", "exp_avg_sq")


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_pin(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("EWC_OBSERVER_INVALID_SHA256")
    return value


def source_binding(manifest_bytes, manifest_sha256, data, *, preview_bytes=None):
    """Bind only bytes already captured by the signed entry."""
    if sha256(manifest_bytes).hexdigest() != require_pin(manifest_sha256):
        raise ValueError("EWC_OBSERVER_MANIFEST_SHA256")
    manifest = json.loads(manifest_bytes)
    if manifest["cell"] != {"cohort": "preview", "lambda": 100, "seed": 91241, "stages": [1, 2, 3]}:
        raise ValueError("EWC_OBSERVER_CELL")
    source = {name: sha256(data[name]).hexdigest() for name in SOURCES}
    if any(manifest["overlay_files"][name] != digest for name, digest in source.items()):
        raise ValueError("EWC_OBSERVER_OVERLAY_SHA256")
    for key, name in CONTRACTS.items():
        if manifest[key] != source[name]:
            raise ValueError("EWC_OBSERVER_CONTRACT_SHA256")
    if preview_bytes is not None:
        source["preview.py"] = sha256(preview_bytes).hexdigest()
        if source["preview.py"] != manifest["entry_files"]["preview.py"]:
            raise ValueError("EWC_OBSERVER_PREVIEW_SHA256")
    return {
        "cell": manifest["cell"], "run_manifest_sha256": manifest_sha256,
        "method_contract_sha256": {name: source[name] for name in CONTRACTS.values()},
        "lora_sha256": source["runtime/ewc_lora.py"], "source_sha256": source,
    }


def process_identity():
    stat_tail = Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()
    return {"hostname": os.uname().nodename, "pid": os.getpid(),
            "pid_start_ticks": int(stat_tail[19]),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def tensor_metadata(tensor):
    return {
        "device": str(tensor.device), "dtype": str(tensor.dtype), "layout": str(tensor.layout),
        "shape": list(tensor.shape), "stride": list(tensor.stride()),
        "logical_bytes": tensor.numel() * tensor.element_size(),
    }


def slot_metadata(slots):
    slots = slots or {}
    return {name: tensor_metadata(slots[name]) if name in slots else "absent" for name in SLOTS}


def optimizer_metadata(optimizer, params):
    by_id = {id(param): name for name, param in params.items()}
    return {
        "optimizer_class": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        "param_groups": [{"names": [by_id[id(p)] for p in group["params"]],
                          "options": {key: value for key, value in group.items() if key != "params"}}
                         for group in optimizer.param_groups],
        "parameters": {
            name: {"theta": tensor_metadata(param),
                   "grad": tensor_metadata(param.grad) if param.grad is not None else "absent",
                   "slots": slot_metadata(optimizer.state.get(param))}
            for name, param in params.items()
        },
    }


def checkpoint_optimizer_metadata(payload, params):
    names = tuple(params)
    groups = [group | {"params": list(group["params"])} for group in payload["param_groups"]]
    return {"param_groups": groups,
            "slots": {names[index]: slot_metadata(slots)
                      for index, slots in payload["state"].items()}}


def runtime_metadata(torch):
    source = {}
    for name in ("torch.optim.adamw", "torch.optim.adam", "torch.optim.optimizer"):
        path = Path(import_module(name).__file__)
        source[name] = {"path": str(path), "sha256": file_sha256(path)}
    return {"torch": str(torch.__version__), "torch_git": torch.version.git_version,
            "cuda_build": torch.version.cuda, "torch_optimizer_source": source}


def publish(path, write):
    """Publish bytes from a private staging directory, without replacing prior evidence."""
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=path.parent) as tmp:
        staging = Path(tmp) / path.name
        write(staging)
        os.link(staging, path)


def write_json(path, value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode() + b"\n"
    publish(path, lambda staging: staging.write_bytes(raw))


class Observer:
    """One instance per signed process. Call finish once outside measured windows."""

    def __init__(self, torch, root, source, *, run_id, descriptor, role, activities,
                 evidence_scope="allocation"):
        roles = {"allocation": {"warm", "cold"}, "source_fixture": {"source_check"}}
        if role not in roles.get(evidence_scope, ()):
            raise ValueError("EWC_OBSERVER_ROLE")
        self.torch = torch
        self.identity = process_identity()
        self.role = role
        self.pid = self.identity["pid"]
        if evidence_scope == "allocation" and (
            descriptor.get("pid_start_ticks") != self.identity["pid_start_ticks"]
            or descriptor.get("pid", self.pid) != self.pid
            or descriptor.get("job_id") is None or not descriptor.get("gpu_uuid")
            or descriptor.get("allocation_started_epoch") is None
        ):
            raise ValueError("EWC_OBSERVER_ALLOCATION_IDENTITY")
        self.envelope = {
            **source, "run_id": run_id, "role": role, "evidence_scope": evidence_scope,
            "allocation": {key: descriptor.get(key, UNAVAILABLE) for key in (
                "job_id", "gpu_uuid", "allocation_started_epoch", "attempt_id", "descriptor_sha256", "uid",
            )}, "process": self.identity,
        }
        self.root = Path(root).resolve(strict=True)
        self.directory = self.root / "adamw-observation" / f"{role}-{self.pid}-{uuid4().hex}"
        self.activities = None if activities is None else tuple(activities)
        if self.activities is not None and torch.profiler.ProfilerActivity.CPU not in self.activities:
            raise ValueError("EWC_OBSERVER_CPU_ACTIVITY_REQUIRED")
        self.runtime = runtime_metadata(torch)
        self.windows = []
        self.errors = []
        self.owned_profiles = {}
        self.borrowed = None
        self.active = False
        self.closed = False

    def error(self, where, exc):
        self.errors.append({"where": where, "error_type": type(exc).__name__})

    def optimizer_snapshot(self, optimizer, params):
        return optimizer_metadata(optimizer, params)

    def snapshot(self, row, key, read):
        if row is not None:
            try:
                row["snapshots"][key] = read()
            except Exception as exc:
                row["snapshots"][key] = UNAVAILABLE
                self.error(key, exc)

    @contextmanager
    def window(self, phase, *, stage, optimizer_step=None, segment=None, checkpoint_stage=None,
               metadata=None):
        if self.closed or self.active or os.getpid() != self.pid:
            self.error("window", RuntimeError())
            yield None
            return
        phases = ("source_check",) if self.role == "source_check" else PHASES
        if phase not in phases:
            raise ValueError("EWC_OBSERVER_PHASE")
        correlation = f"nls.ewc.adamw/{self.directory.name}/{len(self.windows) + 1}/{phase}"
        row = {"phase": phase, "stage": stage,
               "optimizer_step": UNAVAILABLE if optimizer_step is None else optimizer_step,
               "segment": segment, "checkpoint_stage": checkpoint_stage,
               "correlation_id": correlation, "native_tid": get_native_id(), "snapshots": {},
               "work": "incomplete", "trace": UNAVAILABLE}
        self.windows.append(row)
        self.active = True
        profile = None
        stack = ExitStack()
        scoped = False
        try:
            if metadata is not None:
                self.snapshot(row, "before", metadata)
            try:
                if self.activities is not None:
                    profile = self.torch.profiler.profile(activities=list(self.activities),
                                                          record_shapes=False, with_stack=False,
                                                          profile_memory=False)
                    stack.enter_context(profile)
                stack.enter_context(self.torch.profiler.record_function(correlation))
                scoped = True
            except Exception as exc:
                self.error("profiler_enter", exc)
            row["start_monotonic_ns"] = monotonic_ns()
            yield row
            row["work"] = "completed"
        finally:
            row["end_monotonic_ns"] = monotonic_ns()
            try:
                stack.close()
            except Exception as exc:
                self.error("profiler_exit", exc)
            else:
                if scoped:
                    if profile is not None:
                        self.owned_profiles[correlation] = profile
                    row["trace"] = "pending"
            finally:
                if metadata is not None:
                    self.snapshot(row, "after", metadata)
                self.active = False

    @contextmanager
    def awake_steps(self, optimizer, params, *, stage, local_steps=(1,), restored_checkpoint_stage=None):
        """Hook only the actual optimizer call. Step numbers use signed 200-row stage order."""
        if not local_steps:
            yield
            return
        phase = "awake_update" if restored_checkpoint_stage is None else "restored_awake_update"
        wanted = set(local_steps)
        ordinal = 0
        current = None
        hooks = []
        update_completed = False

        def before(actual, args, kwargs):
            nonlocal current, ordinal
            ordinal += 1
            if ordinal in wanted:
                current = ExitStack()
                current.enter_context(self.window(
                    phase, stage=stage, optimizer_step=(stage - 1) * 200 + ordinal,
                    segment="optimizer.step", checkpoint_stage=restored_checkpoint_stage or stage,
                    metadata=lambda: optimizer_metadata(actual, params),
                ))

        def after(actual, args, kwargs):
            nonlocal current
            if current is not None:
                scope, current = current, None
                scope.close()

        try:
            try:
                hooks.append(optimizer.register_step_pre_hook(before))
                hooks.append(optimizer.register_step_post_hook(after))
            except Exception as exc:
                self.error("optimizer_hook_registration", exc)
                for hook in hooks:
                    hook.remove()
                hooks.clear()
            yield
            update_completed = True
        finally:
            for hook in hooks:
                hook.remove()
            if current is not None:
                # A post-hook was never reached. Throw an exception into the observation
                # generator so this window cannot be marked as a completed update.
                incomplete = RuntimeError("OBSERVED_STEP_INCOMPLETE")
                current.__exit__(type(incomplete), incomplete, None)
            if update_completed and hooks and ordinal != 200:
                self.error("unexpected_awake_step_count", ValueError())

    def use_existing_trace(self, path):
        """Register a closed profiler export that covered all borrowed marker windows."""
        if self.activities is not None or self.borrowed is not None or self.closed or self.active:
            raise ValueError("EWC_OBSERVER_BORROWED_TRACE_STATE")
        self.borrowed = Path(path)

    def _reference(self, path, kind):
        return {"path": path.relative_to(self.root).as_posix(), "sha256": file_sha256(path),
                "kind": kind, "bytes": path.stat().st_size}

    def finish(self, checkpoints):
        """Write the original traces and metadata, then the index. Pass signed checkpoint pins."""
        if self.active or self.closed or os.getpid() != self.pid:
            raise ValueError("EWC_OBSERVER_FINISH_STATE")
        links = {stage: {"path": f"checkpoints/stage-{stage:02d}.pt",
                         "sha256": require_pin(pin), "kind": "signed_checkpoint",
                         "bytes": UNAVAILABLE, "digest_origin": "signed_caller"}
                 for stage, pin in checkpoints.items() if pin is not None}
        self.closed = True
        self.directory.mkdir(mode=0o700, parents=True)
        borrowed_ref = UNAVAILABLE
        if self.borrowed is not None:
            try:
                path = self.directory / "borrowed.kineto.json"
                publish(path, lambda tmp: shutil.copyfile(self.borrowed, tmp))
                borrowed_ref = self._reference(path, "kineto_chrome_trace")
            except Exception as exc:
                self.error("borrowed_trace", exc)
        for index, row in enumerate(self.windows, 1):
            if row["trace"] == "pending":
                row["trace"] = borrowed_ref
                profile = self.owned_profiles.pop(row["correlation_id"], None)
                if profile is not None:
                    try:
                        path = self.directory / f"window-{index:03d}.kineto.json"
                        publish(path, lambda tmp: profile.export_chrome_trace(str(tmp)))
                        row["trace"] = self._reference(path, "kineto_chrome_trace")
                    except Exception as exc:
                        self.error("owned_trace", exc)
        metadata_path = self.directory / "observations.json"
        write_json(metadata_path, {"runtime": self.runtime, "errors": self.errors, "windows": self.windows})
        metadata_ref = self._reference(metadata_path, "window_metadata")
        index = {"schema": "nls.ewc-adamw-observation.v1", "path_base": "run_output_root",
                 "envelope": self.envelope, "metadata": metadata_ref,
                 "profiler": {"mode": "borrowed" if self.activities is None else "owned_per_window",
                              "requested_activities": [str(a) for a in self.activities]
                              if self.activities is not None else UNAVAILABLE},
                 "coverage": {phase: "indexed_windows" if any(w["phase"] == phase for w in self.windows)
                              else UNAVAILABLE for phase in PHASES},
                 "windows": [{
                     key: row[key] for key in ("phase", "stage", "optimizer_step", "segment",
                                                "correlation_id", "native_tid", "start_monotonic_ns",
                                                "end_monotonic_ns", "work", "trace")
                 } | {"checkpoint": links.get(row["checkpoint_stage"], UNAVAILABLE),
                      "metadata_pointer": f"/windows/{i}"} for i, row in enumerate(self.windows)],
                 "checkpoints": links, "physical_attribution": UNAVAILABLE}
        path = self.directory / "index.json"
        write_json(path, index)
        return path
