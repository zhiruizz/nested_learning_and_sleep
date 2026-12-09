"""Pure R2 scoring and M1 evaluation contracts.

This module operates only on caller-supplied token IDs, log probabilities, row
IDs, labels, and snapshot metadata. The scoring API has no model, tokenizer,
data, or task-ID input. The score plan freezes all inputs that define a scoring
pass before the rows are evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import re
from decimal import Decimal
from typing import Mapping, Sequence


class EvaluationError(ValueError):
    """Raised when frozen evaluation inputs or scoring rows do not agree."""


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PEAK_STEPS = (50, 100, 150, 200)


class SnapshotRole(str, Enum):
    TEACHER_PREUPDATE_PREEXPANSION = "teacher_preupdate_preexpansion"
    PERIODIC_VAL_PEAK = "periodic_val_peak"
    S0_PROSPECTIVE_RESET_EXPANDED_PREOPTIMIZATION = "s0_prospective_reset_expanded_preoptimization"


def _check_sha256(value: str, name: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise EvaluationError(f"{name} must be a lowercase 64-character SHA-256")


def _as_unique_strings(values: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise EvaluationError(f"{name} must be a sequence of strings, not one string")
    result = tuple(values)
    if not result:
        raise EvaluationError(f"{name} must be non-empty")
    if any(not isinstance(value, str) or not value for value in result):
        raise EvaluationError(f"{name} entries must be non-empty strings")
    if len(set(result)) != len(result):
        raise EvaluationError(f"{name} entries must be unique")
    return result


def _plan_payload(
    spec_sha256: str,
    state_sha256: str,
    snapshot_identity: str,
    snapshot_role: SnapshotRole,
    candidate_ids: tuple[str, ...],
    sample_ids: tuple[str, ...],
) -> bytes:
    payload = {
        "candidate_ids": candidate_ids,
        "sample_ids": sample_ids,
        "snapshot_identity": snapshot_identity,
        "snapshot_role": snapshot_role.value,
        "spec_sha256": spec_sha256,
        "state_sha256": state_sha256,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class FrozenScorePlan:
    """Immutable identity for a score pass, frozen before scoring starts."""

    spec_sha256: str
    state_sha256: str
    snapshot_identity: str
    snapshot_role: SnapshotRole
    candidate_ids: tuple[str, ...]
    sample_ids: tuple[str, ...]
    plan_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        _check_sha256(self.spec_sha256, "spec_sha256")
        _check_sha256(self.state_sha256, "state_sha256")
        if not isinstance(self.snapshot_identity, str) or not self.snapshot_identity:
            raise EvaluationError("snapshot_identity must be a non-empty string")
        if not isinstance(self.snapshot_role, SnapshotRole):
            raise EvaluationError("snapshot_role must be a SnapshotRole")
        candidate_ids = _as_unique_strings(self.candidate_ids, "candidate_ids")
        sample_ids = _as_unique_strings(self.sample_ids, "sample_ids")
        # Candidate order is immaterial to a set, so canonicalize it for stable
        # plan identity. Sample order is retained as part of the frozen rows.
        candidate_ids = tuple(sorted(candidate_ids))
        object.__setattr__(self, "candidate_ids", candidate_ids)
        object.__setattr__(self, "sample_ids", sample_ids)
        digest = hashlib.sha256(
            _plan_payload(
                self.spec_sha256,
                self.state_sha256,
                self.snapshot_identity,
                self.snapshot_role,
                candidate_ids,
                sample_ids,
            )
        ).hexdigest()
        object.__setattr__(self, "plan_sha256", digest)


@dataclass(frozen=True)
class ScoreRequest:
    """The identity presented at execution time and checked against a plan."""

    spec_sha256: str
    state_sha256: str
    snapshot_identity: str
    snapshot_role: SnapshotRole
    candidate_ids: tuple[str, ...]
    sample_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_sha256(self.spec_sha256, "request spec_sha256")
        _check_sha256(self.state_sha256, "request state_sha256")
        if not isinstance(self.snapshot_identity, str) or not self.snapshot_identity:
            raise EvaluationError("request snapshot_identity must be non-empty")
        if not isinstance(self.snapshot_role, SnapshotRole):
            raise EvaluationError("request snapshot_role must be a SnapshotRole")
        object.__setattr__(self, "candidate_ids", _as_unique_strings(self.candidate_ids, "request candidate_ids"))
        object.__setattr__(self, "sample_ids", _as_unique_strings(self.sample_ids, "request sample_ids"))

    @classmethod
    def from_plan(cls, plan: FrozenScorePlan) -> "ScoreRequest":
        return cls(
            spec_sha256=plan.spec_sha256,
            state_sha256=plan.state_sha256,
            snapshot_identity=plan.snapshot_identity,
            snapshot_role=plan.snapshot_role,
            candidate_ids=plan.candidate_ids,
            sample_ids=plan.sample_ids,
        )


def _validate_request(plan: FrozenScorePlan, request: ScoreRequest) -> None:
    mismatches = []
    for field_name in ("spec_sha256", "state_sha256", "snapshot_identity", "snapshot_role"):
        if getattr(plan, field_name) != getattr(request, field_name):
            mismatches.append(field_name)
    if set(plan.candidate_ids) != set(request.candidate_ids):
        mismatches.append("candidate_ids")
    if plan.sample_ids != request.sample_ids:
        mismatches.append("sample_ids")
    if mismatches:
        raise EvaluationError("score request differs from frozen plan: " + ", ".join(mismatches))


@dataclass(frozen=True)
class CandidateSequence:
    """One candidate's valid log probabilities and class-name-plus-EOS span.

    The attended prefix may contain a prompt. The scored span must be a
    contiguous suffix ending at the sole EOS. Right padding is excluded from
    attention and the span; its log-probability values are ignored.
    """

    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    attention_mask: tuple[bool, ...]
    span_mask: tuple[bool, ...]
    eos_token_id: int
    pad_token_id: int

    def __post_init__(self) -> None:
        token_ids = tuple(self.token_ids)
        logprobs = tuple(self.logprobs)
        attention = tuple(self.attention_mask)
        span = tuple(self.span_mask)
        n = len(token_ids)
        if n == 0 or len(logprobs) != n or len(attention) != n or len(span) != n:
            raise EvaluationError("token IDs, logprobs, attention mask, and span mask must have equal non-zero length")
        if any(not isinstance(token, int) or isinstance(token, bool) for token in token_ids):
            raise EvaluationError("token IDs must be integers")
        if not isinstance(self.eos_token_id, int) or isinstance(self.eos_token_id, bool):
            raise EvaluationError("eos_token_id must be an integer")
        if not isinstance(self.pad_token_id, int) or isinstance(self.pad_token_id, bool):
            raise EvaluationError("pad_token_id must be an integer")
        if any(type(value) is not bool for value in attention + span):
            raise EvaluationError("attention and span masks must contain booleans")
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in logprobs):
            raise EvaluationError("logprobs must be numeric")
        if not any(attention) or not any(span):
            raise EvaluationError("attention and class span must each contain at least one token")
        seen_padding = False
        for index, is_attended in enumerate(attention):
            if is_attended:
                if seen_padding:
                    raise EvaluationError("attention mask must use right padding")
                if token_ids[index] == self.pad_token_id and not (
                    self.eos_token_id == self.pad_token_id
                    and token_ids[index] == self.eos_token_id
                    and span[index]
                ):
                    raise EvaluationError("an attended token cannot be the padding token")
                if span[index]:
                    value = float(logprobs[index])
                    if not math.isfinite(value):
                        raise EvaluationError("scored class-span logprobs must be finite")
                    if value > 0.0:
                        raise EvaluationError("valid logprobs cannot be positive")
            else:
                seen_padding = True
                if token_ids[index] != self.pad_token_id:
                    raise EvaluationError("masked padding positions must contain pad_token_id")
                if span[index]:
                    raise EvaluationError("padding positions cannot be in the class span")
        attended_indices = [i for i, flag in enumerate(attention) if flag]
        span_indices = [i for i, flag in enumerate(span) if flag]
        if any(not attention[i] for i in span_indices):
            raise EvaluationError("class span must be inside the attention mask")
        if span_indices != list(range(span_indices[0], span_indices[-1] + 1)):
            raise EvaluationError("class span must be contiguous")
        if span_indices[-1] != attended_indices[-1]:
            raise EvaluationError("class-name-plus-EOS span must end at the final attended token")
        if len(span_indices) < 2:
            raise EvaluationError("class span must contain a class-name token and EOS")
        eos_positions = [i for i in attended_indices if token_ids[i] == self.eos_token_id]
        if eos_positions != [span_indices[-1]]:
            raise EvaluationError("EOS must appear exactly once, at the end of the scored class span")

        object.__setattr__(self, "token_ids", token_ids)
        object.__setattr__(self, "logprobs", tuple(float(value) for value in logprobs))
        object.__setattr__(self, "attention_mask", attention)
        object.__setattr__(self, "span_mask", span)

    @property
    def class_span_logprobs(self) -> tuple[float, ...]:
        return tuple(value for value, include in zip(self.logprobs, self.span_mask) if include)


@dataclass(frozen=True)
class CandidateScore:
    class_id: str
    mean_logprob: float
    sum_logprob: float


@dataclass(frozen=True)
class RankedSample:
    sample_id: str
    candidates: tuple[CandidateScore, ...]

    @property
    def prediction(self) -> str:
        return self.candidates[0].class_id


def rank_candidates(candidates: Mapping[str, CandidateSequence]) -> tuple[CandidateScore, ...]:
    """Rank by mean logprob, then sum logprob, then lexical class ID."""

    if not candidates:
        raise EvaluationError("at least one candidate is required")
    scored: list[CandidateScore] = []
    for class_id, sequence in candidates.items():
        if not isinstance(class_id, str) or not class_id:
            raise EvaluationError("class IDs must be non-empty strings")
        if not isinstance(sequence, CandidateSequence):
            raise EvaluationError("each candidate row must be a CandidateSequence")
        values = sequence.class_span_logprobs
        total = math.fsum(values)
        scored.append(CandidateScore(class_id, total / len(values), total))
    return tuple(sorted(scored, key=lambda item: (-item.mean_logprob, -item.sum_logprob, item.class_id)))


def score_frozen_rows(
    plan: FrozenScorePlan,
    request: ScoreRequest,
    rows: Mapping[str, Mapping[str, CandidateSequence]],
) -> tuple[RankedSample, ...]:
    """Score rows deterministically after checking every frozen identity."""

    _validate_request(plan, request)
    if set(rows) != set(plan.sample_ids):
        raise EvaluationError("row sample IDs differ from the frozen plan")
    ranked: list[RankedSample] = []
    for sample_id in plan.sample_ids:
        sample_rows = rows[sample_id]
        if set(sample_rows) != set(plan.candidate_ids):
            raise EvaluationError(f"candidate IDs for sample {sample_id!r} differ from the frozen plan")
        ranked.append(RankedSample(sample_id, rank_candidates(sample_rows)))
    return tuple(ranked)


def accuracy_from_frozen_rows(
    plan: FrozenScorePlan,
    request: ScoreRequest,
    rows: Mapping[str, Mapping[str, CandidateSequence]],
    gold_class_ids: Mapping[str, str],
) -> float:
    """Return accuracy over the frozen sample order and candidate set."""

    if set(gold_class_ids) != set(plan.sample_ids):
        raise EvaluationError("gold-label sample IDs differ from the frozen plan")
    if any(value not in plan.candidate_ids for value in gold_class_ids.values()):
        raise EvaluationError("every gold class ID must be in the frozen candidate set")
    ranked = score_frozen_rows(plan, request, rows)
    correct = sum(item.prediction == gold_class_ids[item.sample_id] for item in ranked)
    return correct / len(plan.sample_ids)


def global_random_baseline(seen_class_count: int) -> float:
    """Random accuracy for the 10*t globally seen classes (t=1..15)."""

    if not isinstance(seen_class_count, int) or isinstance(seen_class_count, bool):
        raise EvaluationError("seen_class_count must be an integer")
    if seen_class_count < 10 or seen_class_count > 150 or seen_class_count % 10:
        raise EvaluationError("seen_class_count must be one of 10, 20, ..., 150")
    return 1.0 / seen_class_count


class EvidenceKind(str, Enum):
    REAL_SNAPSHOT = "real_snapshot"
    SYNTHETIC_CONTROL = "synthetic_control"


@dataclass(frozen=True)
class AccuracySnapshot:
    role: SnapshotRole
    task_number: int
    plan: FrozenScorePlan
    accuracy: float
    evidence_kind: EvidenceKind
    effective_step: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, SnapshotRole):
            raise EvaluationError("snapshot role must be a SnapshotRole")
        if not isinstance(self.evidence_kind, EvidenceKind):
            raise EvaluationError("evidence_kind must be an EvidenceKind")
        if self.plan.snapshot_role is not self.role:
            raise EvaluationError("snapshot role differs from the role frozen in its score plan")
        if not isinstance(self.task_number, int) or isinstance(self.task_number, bool) or not 1 <= self.task_number <= 15:
            raise EvaluationError("task_number must be in 1..15")
        if not math.isfinite(self.accuracy) or not 0.0 <= self.accuracy <= 1.0:
            raise EvaluationError("accuracy must be finite and in [0, 1]")
        if self.role is SnapshotRole.PERIODIC_VAL_PEAK and self.effective_step not in _PEAK_STEPS:
            raise EvaluationError("periodic val peak snapshots must be recorded at a 50-step boundary")
        if self.role is SnapshotRole.TEACHER_PREUPDATE_PREEXPANSION and self.effective_step is not None:
            raise EvaluationError("teacher snapshot has no current-task optimization step")
        if self.role is SnapshotRole.S0_PROSPECTIVE_RESET_EXPANDED_PREOPTIMIZATION and self.effective_step != 0:
            raise EvaluationError("S0 must be the pre-optimization step 0 snapshot")


@dataclass(frozen=True)
class PeakReference:
    """Independent immutable val reference captured at one 50-step boundary."""

    task_number: int
    effective_step: int
    plan: FrozenScorePlan
    accuracy: float
    evidence_kind: EvidenceKind

    def __post_init__(self) -> None:
        if not isinstance(self.task_number, int) or isinstance(self.task_number, bool) or not 1 <= self.task_number <= 15:
            raise EvaluationError("peak task_number must be in 1..15")
        if self.effective_step not in _PEAK_STEPS:
            raise EvaluationError("peak reference step must be one of 50, 100, 150, 200")
        if not math.isfinite(self.accuracy) or not 0.0 <= self.accuracy <= 1.0:
            raise EvaluationError("peak accuracy must be finite and in [0, 1]")
        if not isinstance(self.evidence_kind, EvidenceKind):
            raise EvaluationError("peak evidence_kind must be an EvidenceKind")
        if self.plan.snapshot_role is not SnapshotRole.PERIODIC_VAL_PEAK:
            raise EvaluationError("peak role must be frozen in its score plan before scoring")

    def as_snapshot(self) -> AccuracySnapshot:
        return AccuracySnapshot(
            role=SnapshotRole.PERIODIC_VAL_PEAK,
            task_number=self.task_number,
            plan=self.plan,
            accuracy=self.accuracy,
            evidence_kind=self.evidence_kind,
            effective_step=self.effective_step,
        )


def select_task_peak(references: Sequence[PeakReference]) -> PeakReference:
    """Require the full frozen 50-step cadence and choose the best val record.

    Accuracy ties choose the earliest step, making peak selection deterministic.
    """

    records = tuple(references)
    if len(records) != len(_PEAK_STEPS) or any(not isinstance(item, PeakReference) for item in records):
        raise EvaluationError("exactly four periodic val peak references are required")
    if tuple(sorted(item.effective_step for item in records)) != _PEAK_STEPS:
        raise EvaluationError("periodic val peak references must cover every 50-step boundary")
    if len({item.task_number for item in records}) != 1:
        raise EvaluationError("peak references must belong to one task")
    identities = [item.plan.snapshot_identity for item in records]
    if len(set(identities)) != len(identities):
        raise EvaluationError("each periodic peak must have an independent snapshot identity")
    frozen = records[0].plan
    for item in records[1:]:
        if (
            item.plan.spec_sha256 != frozen.spec_sha256
            or item.plan.candidate_ids != frozen.candidate_ids
            or item.plan.sample_ids != frozen.sample_ids
        ):
            raise EvaluationError("periodic peak references must share the frozen spec, candidates, and samples")
    return min(records, key=lambda item: (-item.accuracy, item.effective_step))


@dataclass(frozen=True)
class M1Result:
    task_number: int
    teacher_accuracy: float
    peak_accuracy: float
    s0_accuracy: float
    random_baseline: float
    retention_gate: bool
    transfer_gap_gate: bool
    teacher_floor_gate: bool
    three_times_random_gate: bool
    numeric_gates_pass: bool
    real_qualification: bool
    status: str
    peak_step: int


def evaluate_m1(
    teacher: AccuracySnapshot,
    periodic_peak_references: Sequence[PeakReference],
    s0: AccuracySnapshot,
) -> M1Result:
    """Apply the frozen current-task M1 thresholds without labeling controls real."""

    if teacher.role is not SnapshotRole.TEACHER_PREUPDATE_PREEXPANSION:
        raise EvaluationError("M1 teacher must be the independent pre-update, pre-expansion snapshot")
    if s0.role is not SnapshotRole.S0_PROSPECTIVE_RESET_EXPANDED_PREOPTIMIZATION:
        raise EvaluationError("M1 S0 must be prospective, sender-reset, receiver-expanded, and pre-optimization")
    peak_records = tuple(periodic_peak_references)
    peak_ref = select_task_peak(peak_records)
    peak = peak_ref.as_snapshot()
    snapshots = (teacher, peak, s0)
    if len({item.task_number for item in snapshots}) != 1:
        raise EvaluationError("teacher, peak, and S0 must belong to the same current task")
    if len({item.plan.snapshot_identity for item in snapshots}) != 3:
        raise EvaluationError("teacher, peak, and S0 must be distinct snapshots")
    all_peak_ids = {item.plan.snapshot_identity for item in peak_records}
    if all_peak_ids.intersection({teacher.plan.snapshot_identity, s0.plan.snapshot_identity}):
        raise EvaluationError("all periodic peak records must be independent of teacher and S0 snapshots")
    reference_plan = teacher.plan
    for item in (peak, s0):
        if (
            item.plan.spec_sha256 != reference_plan.spec_sha256
            or item.plan.candidate_ids != reference_plan.candidate_ids
            or item.plan.sample_ids != reference_plan.sample_ids
        ):
            raise EvaluationError("M1 snapshots must share the frozen spec, ten candidates, and sample IDs")
    if len(reference_plan.candidate_ids) != 10:
        raise EvaluationError("M1 is restricted to the current task's ten classes")

    random_baseline = 1.0 / len(reference_plan.candidate_ids)
    teacher_exact = Decimal(str(teacher.accuracy))
    peak_exact = Decimal(str(peak.accuracy))
    s0_exact = Decimal(str(s0.accuracy))
    retention = teacher_exact >= Decimal("0.5") * peak_exact
    gap = teacher_exact - s0_exact >= Decimal("0.03")
    teacher_floor = teacher_exact >= Decimal("0.30")
    three_x_random = teacher_exact >= Decimal(3) / Decimal(len(reference_plan.candidate_ids))
    numeric_pass = retention and gap and teacher_floor and three_x_random
    all_evidence = snapshots + peak_records
    all_records_marked_real = all(item.evidence_kind is EvidenceKind.REAL_SNAPSHOT for item in all_evidence)
    if not all_records_marked_real:
        status = "SYNTHETIC_CONTROL_ONLY"
    elif numeric_pass:
        status = "REAL_NUMERIC_RULES_SATISFIED_PENDING_NATIVE_VERIFICATION"
    else:
        status = "REAL_NUMERIC_RULES_FAILED_PENDING_NATIVE_VERIFICATION"
    return M1Result(
        task_number=teacher.task_number,
        teacher_accuracy=teacher.accuracy,
        peak_accuracy=peak.accuracy,
        s0_accuracy=s0.accuracy,
        random_baseline=random_baseline,
        retention_gate=retention,
        transfer_gap_gate=gap,
        teacher_floor_gate=teacher_floor,
        three_times_random_gate=three_x_random,
        numeric_gates_pass=numeric_pass,
        # CPU score records cannot establish that native snapshots/inference
        # were independently captured and wired correctly.
        real_qualification=False,
        status=status,
        peak_step=peak_ref.effective_step,
    )


@dataclass(frozen=True)
class ForgettingDiagnostic:
    label: str
    per_task: tuple[tuple[int, float], ...]
    mean_forgetting: float


def val_based_forgetting(history_by_task: Mapping[int, Sequence[float]]) -> ForgettingDiagnostic:
    """Compute mean historical-maximum minus current accuracy on exposed val."""

    if not history_by_task:
        raise EvaluationError("val history must contain at least one task")
    task_ids = sorted(history_by_task)
    if task_ids != list(range(1, len(task_ids) + 1)):
        raise EvaluationError("val history task numbers must be consecutive from 1")
    values: list[tuple[int, float]] = []
    for task_number in task_ids:
        trajectory = tuple(history_by_task[task_number])
        if len(trajectory) < 2:
            raise EvaluationError("each task needs a historical and a current val accuracy")
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in trajectory):
            raise EvaluationError("val accuracies must be finite and in [0, 1]")
        values.append((task_number, max(trajectory[:-1]) - trajectory[-1]))
    return ForgettingDiagnostic(
        label="val-based forgetting (historically exposed validation; diagnostic only)",
        per_task=tuple(values),
        mean_forgetting=math.fsum(value for _, value in values) / len(values),
    )
