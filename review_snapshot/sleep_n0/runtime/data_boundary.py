"""Exact safe-asset allowlist checked before any open. Never infer role from filename."""
import hashlib
import math
import os
import re
import stat

from .io_boundary import capture, strict_json

RUNTIME_BOUND_STATUS = "RUNTIME_BOUND_SAME_JOB"
DIAGNOSTIC_BOUND_STATUS = "SUPERVISOR_BOUND_DIAGNOSTIC_ATTEMPT"
RUNTIME_BINDING_SCHEMA = "NLS_R3_SAME_JOB_RUNTIME_BINDING_V1"
DIAGNOSTIC_BINDING_SCHEMA = "NLS_PROCESS_LOCAL_DIAGNOSTIC_RUNTIME_BINDING_V1"
SAFE_ROLES = ("class_orders", "train_validation_data")


class SafeAssets:
    def __init__(self, refs, audit=None, *, runtime_locations=None,
                 signed_locations=None, descriptor_sha256=None):
        self.refs = refs["safe_assets"]
        self.audit = audit
        self.runtime_locations = runtime_locations
        self.signed_locations = signed_locations
        self.descriptor_sha256 = descriptor_sha256

    def _validate_runtime_binding(self):
        runtime = self.runtime_locations
        signed = self.signed_locations
        if not isinstance(runtime, dict) or not isinstance(signed, dict):
            raise ValueError("SAFE_RUNTIME_BINDING_REQUIRED_BEFORE_OPEN")
        binding = runtime.get("runtime_binding")
        if not isinstance(binding, dict):
            raise ValueError("SAFE_RUNTIME_BINDING_RECORD_REQUIRED")
        status = runtime.get("status")
        if status == RUNTIME_BOUND_STATUS:
            if (binding.get("schema") != RUNTIME_BINDING_SCHEMA or
                    binding.get("status") != RUNTIME_BOUND_STATUS or
                    binding.get("validated_before") != "N0_AND_PROTECTED_ASSET_MATERIALIZATION" or
                    binding.get("descriptor_sha256") != self.descriptor_sha256 or
                    binding.get("attempt_id") != signed.get("attempt_id") or
                    binding.get("formal_TEST_access") is not False or
                    binding.get("J3_released") is not False):
                raise ValueError("SAFE_RUNTIME_BINDING_CONTRACT")
            if runtime.get("attempt_id") != signed.get("attempt_id"):
                raise ValueError("SAFE_RUNTIME_ATTEMPT_BINDING")
            if runtime.get("owner") != signed.get("owner"):
                raise ValueError("SAFE_RUNTIME_OWNER_BINDING")
            job_id = binding.get("job_id")
            pid = binding.get("pid")
            start_ticks = binding.get("pid_start_ticks")
            uid = binding.get("uid")
            gpu_uuid = binding.get("gpu_uuid")
            cgroup = binding.get("cgroup")
            started = binding.get("allocation_started_epoch")
            if (not isinstance(job_id, str) or not job_id.isdecimal() or
                    type(pid) is not int or pid <= 0 or
                    type(start_ticks) is not int or start_ticks <= 0 or
                    type(uid) is not int or uid < 0 or
                    not isinstance(gpu_uuid, str) or
                    not re.fullmatch(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", gpu_uuid) or
                    not isinstance(cgroup, str) or not cgroup.strip() or
                    type(started) not in (int, float) or not math.isfinite(started) or started <= 0):
                raise ValueError("SAFE_RUNTIME_IDENTITY_INCOMPLETE")
            owner = signed.get("owner")
            if not isinstance(owner, dict) or owner.get("uid") != uid:
                raise ValueError("SAFE_RUNTIME_UID_BINDING")
            if os.environ.get("SLURM_JOB_ID") != job_id:
                raise ValueError("SAFE_RUNTIME_JOB_BINDING")
            if os.getpid() != pid or os.getuid() != uid or os.geteuid() != uid:
                raise ValueError("SAFE_RUNTIME_PROCESS_BINDING")
            from .job_lifecycle import job_component, native_process_record, validate_process
            actual = native_process_record(pid, gpu_uuid, uid)
            binding_handle = getattr(actual, "_nls_binding", None)
            try:
                expected = {"pid": pid, "start_ticks": start_ticks, "uid": uid,
                            "job_id": job_id, "gpu_uuid": gpu_uuid, "cgroup": cgroup}
                validate_process(actual, expected)
                job_component(cgroup, job_id)
            finally:
                # SafeAssets only needs a one-shot identity read. Unlike the
                # lifecycle owner, it does not retain a child process binding.
                # Close after both the accept and reject paths so a failed
                # pre-open guard cannot leak /proc/<pid> directory handles.
                if binding_handle is not None:
                    binding_handle.close()
        elif status == DIAGNOSTIC_BOUND_STATUS:
            active = signed.get("active_attempt")
            if (runtime.get("runtime_mode") != "diagnostic_slice" or
                    runtime.get("allow_submit") is not True or
                    runtime.get("active_attempt") != active or
                    not isinstance(active, dict) or
                    binding.get("schema") != DIAGNOSTIC_BINDING_SCHEMA or
                    binding.get("attempt_id") != active.get("attempt_id") or
                    binding.get("phase") not in ("driver", "awake-cold", "active-R-cold") or
                    binding.get("scheduler_job_id") != os.environ.get("SLURM_JOB_ID") or
                    not isinstance(binding.get("output_path"), str) or
                    not re.fullmatch(r"[0-9a-f]{64}", str(binding.get("permit_sha256", ""))) or
                    not re.fullmatch(r"[0-9a-f]{64}", str(binding.get("source_manifest_sha256", "")))):
                raise ValueError("SAFE_DIAGNOSTIC_RUNTIME_BINDING")
            if runtime.get("owner") != signed.get("owner"):
                raise ValueError("SAFE_DIAGNOSTIC_OWNER_BINDING")
        else:
            raise ValueError("SAFE_RUNTIME_BINDING_REQUIRED_BEFORE_OPEN")

        signed_assets = signed.get("safe_assets")
        runtime_assets = runtime.get("safe_assets")
        if (not isinstance(signed_assets, dict) or set(signed_assets) != set(SAFE_ROLES) or
                not isinstance(runtime_assets, dict) or set(runtime_assets) != set(SAFE_ROLES) or
                not isinstance(self.refs, dict) or set(self.refs) != set(SAFE_ROLES)):
            raise ValueError("SAFE_ROLE_COVERAGE")
        for role in SAFE_ROLES:
            signed_record = signed_assets.get(role)
            runtime_record = runtime_assets.get(role)
            ref_record = self.refs.get(role)
            if not all(isinstance(row, dict) for row in
                       (signed_record, runtime_record, ref_record)):
                raise ValueError("SAFE_ROLE_RECORD:" + role)
            path = signed_record.get("path")
            digest = signed_record.get("sha256")
            size = signed_record.get("bytes")
            if (not isinstance(path, str) or not path.startswith("/") or ".." in path.split("/") or
                    not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or
                    type(size) is not int or size <= 0):
                raise ValueError("SAFE_ROLE_SIGNED_METADATA:" + role)
            expected = {"path": path, "sha256": digest, "bytes": size}
            for label, row in (("runtime", runtime_record), ("refs", ref_record)):
                if any(row.get(key) != value for key, value in expected.items()):
                    raise ValueError("SAFE_ROLE_" + label.upper() + "_BINDING:" + role)

    def validate_runtime_binding(self):
        self._validate_runtime_binding()
        return True

    def read(self, role, path):
        if role not in SAFE_ROLES:
            raise ValueError("ROLE_DENIED_BEFORE_OPEN")
        bound = self.refs[role]
        if path != bound["path"]:
            raise ValueError("PATH_DENIED_BEFORE_OPEN")
        # During the sleep event every protected on-disk access is rejected before
        # capture/materialization. M2 is a read-boundary audit, not a cache flag.
        if self.audit is not None and self.audit.active:
            self.audit.observe("SafeAssets.read", "old_raw")
        self._validate_runtime_binding()
        try:
            before = os.lstat(path)
        except OSError as exc:
            raise ValueError("SAFE_ASSET_STAT_FAILED") from exc
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("SAFE_ASSET_NOT_REGULAR")
        if before.st_size != bound["bytes"]:
            raise ValueError("SAFE_ROLE_BYTE_LENGTH")
        # capture uses a no-follow descriptor walk and hashes the bytes read.
        b = capture(path, bound["sha256"])
        if len(b) != bound["bytes"]:
            raise ValueError("SAFE_ROLE_BYTE_LENGTH")
        if role == "class_orders":
            x = strict_json(b)
            if x["task_count"] != 15 or x["labels_per_task"] != 10 or x["preview_seeds"] != [91241, 91242, 91243]:
                raise ValueError("ORDER_SOURCE")
            return x
        rows = [strict_json(line) for line in b.splitlines() if line]
        if any(r["split"] not in ("train", "val") for r in rows):
            raise ValueError("FORBIDDEN_ROLE")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("DUPLICATE_ROW")
        if len({r["normalized_text"] for r in rows}) != len(rows):
            # Within-role repeats are not forbidden; only cross-role normalized duplicates.
            roles = {}
            for r in rows:
                old = roles.setdefault(r["normalized_text"], r["split"])
                if old != r["split"]:
                    raise ValueError("CROSS_ROLE_DUPLICATE")
        return rows

    def context(self, record, seen_classes, current_classes, phase):
        if record["split"] != "train" or record["label"] not in seen_classes:
            raise ValueError("FUTURE_OR_NONTRAIN_CONTEXT")
        if phase == "sleep" and record.get("source") == "old_raw":
            raise ValueError("OLD_RAW_REPLAY")
        if phase not in ("fixture",):
            raise RuntimeError("UNCONFIGURED:CC-ROUTE-SCOPE:INPUT_CONTEXT")
        if record["label"] not in current_classes:
            raise ValueError("OLD_TASK_CONTEXT")
        return record
