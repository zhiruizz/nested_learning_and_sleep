"""R3 JF-v1 single joint event binding; values derive from frozen R3 v0.2."""
import hashlib
import json

OWNER_SHA = "0000000000000000000000000000000000000000000000000000000000000000"
SPEC_SHA = "0000000000000000000000000000000000000000000000000000000000000000"
FREEZE_SHA = "0000000000000000000000000000000000000000000000000000000000000000"
ATTEMPT = "nls-j2a-r3-50512cfa-job190-deadline-56d178ce-73f1063e"
ROUTE = {
    "event_id": "joint",
    "teacher_candidates": 64,
    "top": 32,
    "random": 8,
    "selected": 40,
    "updates": 100,
    "teacher_per_update": 4,
    "student_per_update": 4,
    "student_draws": 400,
    "max_generations": 464,
    "receiver_level": 3,
    "joint_slots": [0, 1, 2, 3],
}


def validate_binding(binding, owner_bytes, recipe_authority_bytes):
    if not isinstance(binding, dict) or binding.get("schema") != "NLS_R3_J2A_JF_V1":
        raise ValueError("R3_BINDING_SCHEMA")
    if binding.get("attempt_id") != ATTEMPT or binding.get("allow_submit") is not False:
        raise ValueError("R3_CANDIDATE_SCOPE_CLOSED")
    if binding.get("spec_sha256") != SPEC_SHA or binding.get("reviewer_freeze_sha256") != FREEZE_SHA:
        raise ValueError("R3_FROZEN_SPEC_BINDING")
    if hashlib.sha256(owner_bytes).hexdigest() != OWNER_SHA or binding.get("owner_freeze_sha256") != OWNER_SHA:
        raise ValueError("R3_OWNER_FREEZE_BINDING")
    if binding.get("route") != ROUTE:
        raise ValueError("R3_JOINT_ROUTE_BINDING")
    authority = json.loads(recipe_authority_bytes)
    if authority.get("owner_freeze_sha256") != OWNER_SHA:
        raise ValueError("R3_RECIPE_OWNER_BINDING")
    expected = {
        "awake_steps": 200,
        "periods": [16, 64, 256, 1024],
        "M1b_gap_pp": 3,
        "M1a_peak_fraction": 0.5,
        "M1c_random_multiple": 3,
        "J2_max_seconds": 21600,
        "host_memory_bytes": 80_000_000_000,
        "device_limit_bytes": 24_000_000_000,
        "device_qualification_bytes": 24 * 1024**3,
        "remaining_work_projection_seconds": 960,
        "formal_TEST_access": False,
        "J3_released": False,
    }
    if binding.get("unchanged_gates") != expected:
        raise ValueError("R3_UNCHANGED_GATE_BINDING")
    return ROUTE.copy()


class JointRouteBook:
    """One task event, strict counts, unique IDs, and no replacement draws."""
    def __init__(self, plan, task):
        if plan != ROUTE or type(task) is not int or not 0 <= task < 15:
            raise ValueError("R3_ROUTE_PLAN")
        self.plan = plan
        self.task = task
        self.events = []
        self.active = None
        self.draw_ids = set()
        self.failed = None

    def begin(self, event_id, teacher_pin):
        if (self.active is not None or self.events or event_id != 0 or self.failed or
                not isinstance(teacher_pin, str) or len(teacher_pin) != 64):
            raise ValueError("R3_JOINT_EVENT_REENTRY")
        self.active = {"event_id": "joint", "teacher_pin": teacher_pin,
                       "teacher_draws": 0, "student_draws": 0, "updates": 0,
                       "teacher_replay_examples": 0, "teacher_replay_cursor": 0,
                       "teacher_replay_counts": {},
                       "teacher_version": None, "selected_ids": [],
                       "top_ids": [], "random_ids": [], "draws": []}
        return self.plan.copy()

    def draw(self, route, draw_id, version):
        if self.active is None or self.failed or draw_id in self.draw_ids:
            raise ValueError("R3_DRAW_REUSE_OR_NO_ACTIVE_EVENT")
        field, limit = (("teacher_draws", 64) if route == "teacher_offline" else
                        ("student_draws", 400) if route == "current_student" else (None, None))
        if field is None:
            raise ValueError("R3_ROUTE_KIND")
        if route == "teacher_offline":
            if self.active["selected_ids"] or self.active["updates"]:
                raise ValueError("R3_TEACHER_DRAW_AFTER_SELECTION")
            if self.active["teacher_version"] is None:
                self.active["teacher_version"] = version
            elif version != self.active["teacher_version"]:
                raise ValueError("R3_TEACHER_SNAPSHOT_CHANGED")
        else:
            if not self.active["selected_ids"]:
                raise ValueError("R3_STUDENT_BEFORE_SELECTION")
            if version != self.active["updates"]:
                raise ValueError("R3_STUDENT_NOT_CURRENT_UPDATE_VERSION")
        if self.active[field] >= limit:
            raise ValueError("R3_GENERATION_BUDGET_EXHAUSTED")
        self.draw_ids.add(draw_id)
        self.active[field] += 1
        self.active["draws"].append({"route": route, "draw_id": draw_id, "student_version": version})

    def selected(self, ids, top_ids, random_ids):
        teacher_ids={r["draw_id"] for r in self.active["draws"] if r["route"]=="teacher_offline"} if self.active else set()
        if (self.active is None or len(ids) != 40 or len(set(ids)) != 40 or
                self.active["teacher_draws"] != 64 or
                len(top_ids) != 32 or len(set(top_ids)) != 32 or
                len(random_ids) != 8 or len(set(random_ids)) != 8 or
                set(top_ids) & set(random_ids) or list(ids) != list(top_ids) + list(random_ids) or
                not set(ids).issubset(teacher_ids) or
                self.active["student_draws"] or self.active["updates"]):
            raise ValueError("R3_SELECTED_POOL_COUNT")
        self.active["selected_ids"] = list(ids)
        self.active["top_ids"] = list(top_ids)
        self.active["random_ids"] = list(random_ids)

    def update(self, teacher_ids):
        self.validate_teacher_replay(teacher_ids)
        if self.active["student_draws"] != (self.active["updates"] + 1) * 4:
            raise ValueError("R3_STUDENT_FRESH4_UPDATE")
        counts=self.active["teacher_replay_counts"]
        for teacher_id in teacher_ids:
            counts[teacher_id]=counts.get(teacher_id,0)+1
        self.active["teacher_replay_cursor"]+=4
        self.active["teacher_replay_examples"] += 4
        self.active["updates"] += 1

    def validate_teacher_replay(self, teacher_ids):
        if (self.active is None or self.active["updates"] >= 100 or
                len(self.active["selected_ids"]) != 40 or len(teacher_ids)!=4 or
                any(x not in self.active["selected_ids"] for x in teacher_ids)):
            raise ValueError("R3_STUDENT_FRESH4_UPDATE")
        start=self.active["teacher_replay_cursor"] % 40
        expected=self.active["selected_ids"][start:start+4]
        if list(teacher_ids)!=expected:
            raise ValueError("R3_TEACHER_REPLAY_SEQUENCE")

    def end(self):
        e = self.active
        if (e is None or e["teacher_draws"] != 64 or e["student_draws"] != 400 or
                e["updates"] != 100 or e["teacher_replay_examples"] != 400 or
                len(e["selected_ids"]) != 40 or e["teacher_replay_cursor"] != 400 or
                set(e["teacher_replay_counts"]) != set(e["selected_ids"]) or
                any(e["teacher_replay_counts"].get(x) != 10 for x in e["selected_ids"]) or
                len(e["top_ids"]) != 32 or len(e["random_ids"]) != 8 or
                len(self.draw_ids) != 464):
            raise ValueError("R3_JOINT_EVENT_INCOMPLETE")
        self.events.append(e)
        self.active = None

    def stop(self, cause):
        self.failed = str(cause)

    def fail_closed_receipt(self, cause):
        """Close a failed event without converting it to a successful receipt."""
        self.stop(cause)
        receipt = self.receipt()
        receipt["status"] = "FAILED_CLOSED"
        return receipt

    def receipt(self):
        return {"schema": "NLS_R3_JF_V1_ROUTE_RECEIPT", "task": self.task,
                "planned": self.plan.copy(), "events": self.events,
                "active": self.active, "actual_draws": len(self.draw_ids),
                "hidden_retries": 0, "no_redistribution": True,
                "failure": self.failed, "science_status": "HOLD"}

    def finish(self):
        if len(self.events) != 1 or self.active is not None or self.failed:
            raise ValueError("R3_JOINT_TASK_INCOMPLETE")
        e = self.events[0]
        if (e["teacher_draws"], e["student_draws"], e["teacher_replay_examples"],
                e["updates"], len(e["selected_ids"])) != (64, 400, 400, 100, 40):
            raise ValueError("R3_JOINT_TASK_TOTALS")
        return self.receipt()


class M2ReadAudit:
    """Independent access hooks for pinned raw readers and validation scoring."""
    OBSERVERS = ("SafeAssets.read", "NativeBackend.accuracy", "TaskSource.cached_source")
    ALLOWED_ROLES = ("teacher_synthetic", "current_student_new")

    def __init__(self, run_id, event_id):
        self.run_id = run_id
        self.event_id = event_id
        self.active = False
        self.old_raw_reads = 0
        self.observed_accesses = 0
        self.allowed_accesses = 0
        self.boundary_events = []
        self.bound_observers = {}
        self.action_counts = {}
        self.history = []

    def bind_observers(self, observers):
        if self.active or self.bound_observers:
            raise ValueError("M2_OBSERVER_BINDING_REENTRY")
        if not isinstance(observers, dict) or set(observers) != set(self.OBSERVERS):
            raise ValueError("M2_OBSERVER_COVERAGE")
        expected={"SafeAssets.read":"SafeAssets.read",
                  "NativeBackend.accuracy":"NativeBackend.accuracy",
                  "TaskSource.cached_source":"TaskSource.cached_source"}
        bound={}
        for name,fn in observers.items():
            if not callable(fn) or getattr(fn,"__qualname__",None)!=expected[name]:
                raise ValueError("M2_OBSERVER_BINDING:"+name)
            bound[name]=fn
        self.bound_observers=bound
        return {name:fn.__qualname__ for name,fn in bound.items()}

    def begin(self):
        if self.active:
            raise ValueError("M2_AUDIT_REENTRY")
        if self.boundary_events or self.observed_accesses or getattr(self,"failure",None):
            self.history.append(self.receipt())
            self.old_raw_reads=0;self.observed_accesses=0;self.allowed_accesses=0
            self.boundary_events=[];self.action_counts={}
            if hasattr(self,"failure"):del self.failure
        self.active = True
        return self.receipt()

    def observe(self, source, role, action="read", identity=None):
        if not self.active:
            return
        if source not in self.bound_observers:
            self.failure="M2_UNREGISTERED_OBSERVER"
            raise ValueError("M2_UNREGISTERED_OBSERVER")
        self.observed_accesses += 1
        row={"source": source, "role": role, "action":action}
        if identity is not None:
            import hashlib
            sample_id=identity.get("sample_id") if isinstance(identity,dict) else None
            if not isinstance(sample_id,str) or not sample_id:
                self.failure="M2_SAMPLE_IDENTITY_BINDING"
                raise ValueError(self.failure)
            row["identity"]={"run_id":identity.get("run_id"),"event_id":identity.get("event_id"),
                              "version":identity.get("version"),"route":identity.get("route"),
                              "sample_id_sha256":hashlib.sha256(sample_id.encode()).hexdigest()}
        self.boundary_events.append(row)
        key=(role,action);self.action_counts[key]=self.action_counts.get(key,0)+1
        if source not in self.OBSERVERS:
            self.failure="M2_UNREGISTERED_OBSERVER"
            raise ValueError("M2_UNREGISTERED_OBSERVER")
        if role in ("old_raw", "raw_train", "raw_label", "validation", "cache", "iterator"):
            self.old_raw_reads += 1
            self.failure = "M2_OLD_RAW_SLEEP_READ"
            raise ValueError("M2_OLD_RAW_SLEEP_READ")
        if role not in self.ALLOWED_ROLES:
            self.failure="M2_UNCLASSIFIED_SOURCE_READ"
            raise ValueError("M2_UNCLASSIFIED_SOURCE_READ")
        if action not in ("generation","replay") or (role=="current_student_new" and action!="generation"):
            self.failure="M2_ACCESS_ACTION_BINDING"
            raise ValueError("M2_ACCESS_ACTION_BINDING")
        if not isinstance(identity,dict) or identity.get("run_id")!=self.run_id or identity.get("event_id")!=self.event_id or type(identity.get("version")) is not int or identity.get("version")<0 or not isinstance(identity.get("route"),str):
            self.failure="M2_SAMPLE_IDENTITY_BINDING"
            raise ValueError(self.failure)
        if (role=="teacher_synthetic" and identity.get("route")!="teacher_offline") or (role=="current_student_new" and identity.get("route")!="current_student"):
            self.failure="M2_SAMPLE_ROUTE_BINDING"
            raise ValueError(self.failure)
        self.allowed_accesses += 1

    def receipt(self):
        return {"schema": "NLS_R3_M2_ACCESS_AUDIT_V1", "run_id": self.run_id,
                "event_id": self.event_id, "active": self.active,
                "old_raw_reads": self.old_raw_reads,
                "observed_accesses": self.observed_accesses,
                "allowed_accesses": self.allowed_accesses,
                "observer_coverage": sorted(self.bound_observers),
                "action_counts": {role+"/"+action:count for (role,action),count in sorted(self.action_counts.items())},
                "observers": list(self.OBSERVERS), "boundary_events": list(self.boundary_events),
                "registered": set(self.bound_observers)==set(self.OBSERVERS), "read_gate": "FAIL_CLOSED",
                "failure": getattr(self, "failure", None)}

    def finish(self, expected_counts=None):
        receipt = self.receipt()
        if set(self.bound_observers) != set(self.OBSERVERS):
            self.failure="M2_OBSERVER_COVERAGE"
            raise ValueError(self.failure)
        if self.observed_accesses == 0:
            self.failure="M2_NO_OBSERVED_READS"
            raise ValueError(self.failure)
        if expected_counts is not None and self.action_counts != expected_counts:
            self.failure="M2_READ_COUNT_MISMATCH"
            raise ValueError(self.failure)
        if getattr(self, "failure", None) or self.old_raw_reads != 0:
            raise ValueError(getattr(self,"failure",None) or "M2_OLD_RAW_SLEEP_READ")
        self.active = False
        receipt["active"] = False
        receipt["status"] = "CPU_FIXTURE_NO_OLD_RAW_READS" if self.run_id.startswith("CPU_") else "MEASURED_NO_OLD_RAW_READS_PENDING_INDEPENDENT_REVIEW"
        return receipt

    def abort(self, cause):
        """Record a denied access and close the hook for failure cleanup."""
        self.failure = str(cause)
        self.active = False
        result = self.receipt()
        result["status"] = "FAILED_CLOSED"
        return result
