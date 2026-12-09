"""Read-only stage inputs for the prospective CLINC150 five-arm comparison."""

from collections import Counter, defaultdict
from dataclasses import astuple, dataclass
from hashlib import sha256
import json
import re


TRAIN_DEV_SHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
CLASS_ORDER_SHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
VERSION = "nls.c.five-arm-stage-input.v1"
COHORTS = {"preview": (range(91241, 91244), 3), "formal": (range(92241, 92249), 15)}
ARMS = frozenset(("ICL", "EWC", "InCA", "Hope", "Sleep", "FakeSleep"))


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def digest(value):
    return sha256(canonical_json(value)).hexdigest()


@dataclass(frozen=True, slots=True)
class Example:
    row_id: str
    label: str
    text: str


@dataclass(frozen=True, slots=True)
class TrainingView:
    current_classes: tuple[str, ...]
    current_train: tuple[Example, ...]
    paired_awake: tuple[Example, ...]


@dataclass(frozen=True, slots=True)
class EvaluationView:
    ordered_candidates: tuple[str, ...]
    seen_dev: tuple[Example, ...]

    def requests(self, prefix_for_text, tokenizer):
        """Keep DEV ID and gold beside, rather than inside, the score request."""
        if tokenizer.eos_token_id != 151643:
            raise ValueError("FIVE_ARM_SCORE_EOS")
        candidates = tuple((label, tuple(tokenizer.encode(" " + label, False)) + (151643,))
                           for label in self.ordered_candidates)
        for row in self.seen_dev:
            yield row, {"prefix_ids": tuple(prefix_for_text(row.text)), "candidates": candidates}


@dataclass(frozen=True, slots=True)
class StageIdentity:
    version: str
    cohort: str
    seed: int
    stage: int
    arm: str
    model_sha256: str
    method_state_sha256: str
    train_dev_sha256: str
    class_order_sha256: str
    current_class_ids_sha256: str
    seen_class_ids_sha256: str
    current_train_ids_sha256: str
    paired_awake_ids_sha256: str
    seen_dev_ids_sha256: str


class FiveArmStageInputs:
    """Consume exact approved TRAIN/DEV and order bytes, supplied by the caller."""

    def __init__(self, train_dev_bytes, order_bytes):
        if sha256(train_dev_bytes).hexdigest() != TRAIN_DEV_SHA256:
            raise ValueError("FIVE_ARM_TRAIN_DEV_PIN")
        if sha256(order_bytes).hexdigest() != CLASS_ORDER_SHA256:
            raise ValueError("FIVE_ARM_CLASS_ORDER_PIN")
        rows = [json.loads(line) for line in train_dev_bytes.splitlines()]
        if Counter(row["split"] for row in rows) != {"train": 14996, "val": 2997}:
            raise ValueError("FIVE_ARM_ROLE_COUNTS")
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("FIVE_ARM_DUPLICATE_ROW_ID")
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["split"]].append(Example(row["id"], row["label"], row["text"]))
        self._train = tuple(grouped["train"])
        self._dev = tuple(grouped["val"])
        orders = json.loads(order_bytes)
        roster = set(orders["class_roster"])
        if len(roster) != 150 or any({row.label for row in space} != roster for space in (self._train, self._dev)):
            raise ValueError("FIVE_ARM_ROSTER")
        self._orders = {}
        for cohort, (seeds, _) in COHORTS.items():
            entries = orders[cohort + "_orders"]
            if [entry["seed"] for entry in entries] != list(seeds):
                raise ValueError("FIVE_ARM_SEED_BINDING")
            for entry in entries:
                ordered = tuple(entry["class_order"])
                tasks = tuple(tuple(task["classes"]) for task in entry["tasks"])
                if len(ordered) != 150 or set(ordered) != roster or tasks != tuple(
                    ordered[offset:offset + 10] for offset in range(0, 150, 10)
                ):
                    raise ValueError("FIVE_ARM_CLASS_SEQUENCE")
                self._orders[cohort, entry["seed"]] = ordered

    def _seen(self, cohort, seed, stage):
        if cohort not in COHORTS or type(seed) is not int or (cohort, seed) not in self._orders:
            raise ValueError("FIVE_ARM_COHORT_SEED")
        if type(stage) is not int or not 1 <= stage <= COHORTS[cohort][1]:
            raise ValueError("FIVE_ARM_STAGE_RANGE")
        return self._orders[cohort, seed][:10 * stage]

    def training(self, *, cohort, seed, stage):
        current = self._seen(cohort, seed, stage)[-10:]
        current_set = set(current)
        pool = tuple(row for row in self._train if row.label in current_set)
        buckets = {label: [] for label in current}
        for row in pool:
            buckets[row.label].append(row)
        for bucket in buckets.values():
            if len(bucket) < 20:
                raise ValueError("FIVE_ARM_INSUFFICIENT_CURRENT_TRAIN")
            bucket.sort(key=lambda row: (digest([seed, stage, row.row_id]), row.row_id.encode("utf-8")))
        awake = tuple(buckets[label][index] for index in range(20) for label in current)
        return TrainingView(current, pool, awake)

    def evaluation(self, *, cohort, seed, stage):
        seen = self._seen(cohort, seed, stage)
        seen_set = set(seen)
        dev = tuple(row for row in self._dev if row.label in seen_set)
        return EvaluationView(seen, dev)

    def bind(self, *, cohort, seed, stage, arm, model_sha256, method_state_sha256):
        if arm not in ARMS:
            raise ValueError("FIVE_ARM_ARM")
        if any(not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin)
               for pin in (model_sha256, method_state_sha256)):
            raise ValueError("FIVE_ARM_STATE_PIN")
        train = self.training(cohort=cohort, seed=seed, stage=stage)
        evaluation = self.evaluation(cohort=cohort, seed=seed, stage=stage)
        return StageIdentity(
            VERSION, cohort, seed, stage, arm, model_sha256, method_state_sha256,
            TRAIN_DEV_SHA256, CLASS_ORDER_SHA256,
            digest(train.current_classes), digest(evaluation.ordered_candidates),
            digest(tuple(row.row_id for row in train.current_train)),
            digest(tuple(row.row_id for row in train.paired_awake)),
            digest(tuple(row.row_id for row in evaluation.seen_dev)),
        )

    def require_resume(self, stored, **stage_and_state):
        expected = self.bind(**stage_and_state)
        if type(stored) is not StageIdentity or canonical_json(astuple(stored)) != canonical_json(astuple(expected)):
            raise ValueError("FIVE_ARM_RESUME_IDENTITY")
        return expected
