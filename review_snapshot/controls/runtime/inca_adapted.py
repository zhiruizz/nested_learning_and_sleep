"""Frozen InCA-Qwen-Top3Summaries-AllSeen method and stage transactions."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata

import numpy as np

from .five_arm_stage_inputs import (
    CLASS_ORDER_SHA256, COHORTS, TRAIN_DEV_SHA256, FiveArmStageInputs, digest,
)
from .scoring import SharedCandidateScorer, require_context_budget


METHOD = "InCA-Qwen-Top3Summaries-AllSeen"
SCHEMA = "nls.inca.stage.v1"
EOS = 151643
REPLAY_SHA = "0000000000000000000000000000000000000000000000000000000000000000"
TAG = (
    'Describe the request with a JSON array of short tags for intent, topic, entities, keywords or related concepts. Output only the array, on one line.\n'
    'Query: "When does the sculpture garden open?"\n'
    'Tags: ["opening hours","sculpture garden","visit planning"]\n'
    'Query: "My bicycle chain keeps slipping."\n'
    'Tags: ["bicycle repair","slipping chain","maintenance"]\n'
    'Query: {query_json}\nTags:'
)
SUMMARY = (
    "Summarize the shared intent of these requests. Describe the general purpose in prose and omit specific named entities.\n"
    "Requests: {requests_json}\nSummary:"
)
HEADER = "Retrieved class summaries for reference:\n"
QUERY = "Classify intent.\nQuery: {text}\nIntent:"


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                      allow_nan=False).encode("utf-8")


def checked_json(blob, expected):
    if sha256(blob).hexdigest() != expected:
        raise ValueError("INCA_INPUT_PIN")
    return json.loads(blob)


@dataclass(frozen=True)
class Endpoint:
    classes: tuple
    train_count: int
    dev_count: int
    train_sha: str
    dev_sha: str


def stage_plan(order_bytes, replay_bytes, cohort, seed):
    orders = checked_json(order_bytes, CLASS_ORDER_SHA256)
    replay = checked_json(replay_bytes, REPLAY_SHA)
    if cohort not in COHORTS or type(seed) is not int or seed not in COHORTS[cohort][0]:
        raise ValueError("INCA_COHORT_SEED")
    count = COHORTS[cohort][1]
    order = next(row["class_order"] for row in orders[cohort + "_orders"] if row["seed"] == seed)
    result = {}
    for record in replay["endpoints"]:
        if (record["cohort"], record["seed"]) != (cohort, seed):
            continue
        stage, train, dev, train_sha, _, dev_sha = record["stage_table_row"]
        seen = tuple(order[:10 * stage])
        if len(seen) != record["candidate_count"] or digest(seen) != record["seen_class_ids_sha256"]:
            raise ValueError("INCA_PLAN_CLASS_ORDER")
        result[stage] = Endpoint(seen, train, dev, train_sha, dev_sha)
    if set(result) != set(range(1, count + 1)):
        raise ValueError("INCA_PLAN_STAGES")
    return result


@dataclass(frozen=True)
class Generation:
    text: str
    new_tokens: int
    stop: str


def encode(backend, text):
    ids = tuple(backend.encode(text, False))
    if any(type(token) is not int or token < 0 or token == EOS for token in ids):
        raise ValueError("INCA_ENCODED_TOKEN")
    return ids


def generate(backend, prompt, budget, stop_at_lf, usage):
    ids = encode(backend, prompt)
    require_context_budget(len(ids), budget)
    if not ids:
        raise ValueError("INCA_EMPTY_PROMPT")
    out = backend.generate(ids, budget, stop_at_lf=stop_at_lf)
    allowed = {"eos", "lf"} if stop_at_lf else {"eos", "limit"}
    if (not isinstance(out, Generation) or out.stop not in allowed
            or type(out.new_tokens) is not int or not 1 <= out.new_tokens <= budget
            or (out.stop == "limit" and out.new_tokens != budget)
            or (stop_at_lf and "\n" in out.text)):
        raise ValueError("INCA_GENERATION_TERMINATION")
    usage["qwen_generation_calls"] += 1
    usage["generation_prompt_tokens"] += len(ids)
    usage["generation_new_tokens"] += out.new_tokens
    usage["generation_stop_" + out.stop] += 1
    return out.text


def embed_text(backend, text, usage):
    line = generate(backend, TAG.format(query_json=compact(text)), 128, True, usage)
    value = json.loads(line.strip())
    if not isinstance(value, list) or not 1 <= len(value) <= 8:
        raise ValueError("INCA_TAG_JSON")
    tags = []
    for item in value:
        if not isinstance(item, str) or any(unicodedata.category(c) == "Cc" for c in item):
            raise ValueError("INCA_TAG_ITEM")
        tag = unicodedata.normalize("NFC", item).strip()
        if not tag or backend.has_special(tag):
            raise ValueError("INCA_TAG_ITEM")
        tags.append(tag)
    vectors = np.asarray(backend.embed(tuple(tags)), dtype="<f8")
    if vectors.shape != (len(tags), backend.dimension) or not np.isfinite(vectors).all():
        raise ValueError("INCA_TAG_VECTOR")
    usage["sbert_tag_sequences"] += len(tags)
    return vectors


def summary_order(seed, label, row_id):
    return sha256(compact(["inca-summary-v1", seed, label, row_id]).encode("utf-8")).digest(), row_id


def packed(array):
    return np.asarray(array, dtype="<f8", order="C").tobytes().hex()


def unpacked(encoded, shape):
    if not isinstance(encoded, str) or len(encoded) != 16 * int(np.prod(shape)):
        raise ValueError("INCA_SNAPSHOT_ARRAY")
    array = np.frombuffer(bytes.fromhex(encoded), dtype="<f8").reshape(shape)
    if not np.isfinite(array).all():
        raise ValueError("INCA_SNAPSHOT_NONFINITE")
    return array


class Moments:
    def __init__(self, dimension):
        self.n = 0
        self.mean = np.zeros(dimension, dtype="<f8")
        self.m2 = np.zeros((dimension, dimension), dtype="<f8")

    def add(self, z):
        self.n += 1
        delta = z - self.mean
        self.mean += delta / self.n
        self.m2 += np.outer(delta, z - self.mean)


class Retrieval:
    def __init__(self, state, dimension):
        self.labels = tuple(row["class_id"] for row in state["classes"])
        within = unpacked(state["sum_covariance"], (dimension, dimension)) / state["class_count"]
        cov = (within + within.T) * 0.5 + np.eye(dimension) * 1e-6
        self.lower = np.linalg.cholesky(cov)
        if not np.isfinite(self.lower).all():
            raise ValueError("INCA_CHOLESKY")
        self.means = self.whiten(np.stack([unpacked(row["mean"], (dimension,)) for row in state["classes"]]))

    def whiten(self, vectors):
        # Forward substitution on a shared Cholesky factor, one row for all RHS.
        solved = np.empty_like(vectors.T)
        for index, row in enumerate(self.lower):
            solved[index] = (vectors[:, index] - row[:index] @ solved[:index]) / row[index]
        return solved.T

    def select(self, vectors):
        delta = self.whiten(vectors)[:, None, :] - self.means[None, :, :]
        scores = np.linalg.norm(delta, axis=-1).mean(axis=0)
        if not np.isfinite(scores).all():
            raise ValueError("INCA_DISTANCE")
        pairs = sorted(zip(self.labels, map(float, scores)), key=lambda item: (item[1], item[0]))
        return tuple(label for label, _ in pairs[:3]), dict(pairs)


class Candidate:
    """Own the commit chain for one cohort/seed. Backends receive no gold or stage IDs."""

    def __init__(self, root, *, run_id, cohort, seed, plan, backend, source_pins):
        if not isinstance(run_id, str) or not run_id or backend.eos_token_id != EOS:
            raise ValueError("INCA_RUN_BINDING")
        self.root = Path(root)
        self.seed = seed
        self.cohort = cohort
        self.plan = dict(plan)
        self.backend = backend
        self.dimension = backend.dimension
        if type(self.dimension) is not int or self.dimension <= 0:
            raise ValueError("INCA_EMBEDDING_DIMENSION")
        self.identity = json.loads(canonical({
            "schema": SCHEMA, "method": METHOD, "arm": "InCA", "run_id": run_id,
            "cohort": cohort, "seed": seed, "backend": backend.binding,
            "source_pins": source_pins, "dimension": self.dimension,
            "train_dev_sha256": TRAIN_DEV_SHA256, "class_order_sha256": CLASS_ORDER_SHA256,
            "plan_sha256": sha256(canonical({str(k): vars(v) for k, v in plan.items()})).hexdigest(),
            "numeric": {"stats": "little-endian-fp64", "numpy": np.__version__,
                        "ridge": 1e-6, "k": 3, "tag_cap": 128, "summary_cap": 256},
        }))

    def _path(self, stage):
        if type(stage) is not int or stage not in self.plan:
            raise ValueError("INCA_STAGE_RANGE")
        return self.root / ("stage-%02d.json" % stage)

    def _validate(self, state, stage, parent, parent_sha):
        endpoint = self.plan[stage]
        if (state["identity"] != self.identity or state["stage"] != stage
                or state["parent_sha256"] != parent_sha):
            raise ValueError("INCA_RESUME_IDENTITY")
        classes = state["classes"]
        old = parent["classes"] if parent else []
        train_ids = state["train_ids"]
        cursor = parent["train_cursor"] if parent else 0
        if (tuple(row["class_id"] for row in classes) != endpoint.classes
                or classes[:len(old)] != old or state["class_count"] != len(classes)
                or len(train_ids) != endpoint.train_count or digest(train_ids) != endpoint.train_sha
                or len(set(train_ids)) != len(train_ids) or state["train_cursor"] != cursor + len(train_ids)):
            raise ValueError("INCA_RESUME_LEDGER")
        for row in classes[len(old):]:
            unpacked(row["mean"], (self.dimension,))
            rows = row["summary_source"]
            if (type(row["train_rows"]) is not int or row["train_rows"] < 1
                    or type(row["n"]) is not int or not row["train_rows"] <= row["n"] <= 8 * row["train_rows"]
                    or len(rows) != min(20, row["train_rows"])
                    or not row["summary"].strip() or self.backend.has_special(row["summary"])):
                raise ValueError("INCA_RESUME_CLASS")
            ids = [item["row_id"] for item in rows]
            selected = sorted(ids, key=lambda key: summary_order(self.seed, row["class_id"], key))
            if (ids != selected or len(set(ids)) != len(ids) or not set(ids) <= set(train_ids)
                    or any(not re.fullmatch(r"[0-9a-f]{64}", item["text_sha256"]) for item in rows)):
                raise ValueError("INCA_RESUME_SUMMARY_SOURCE")
        ids = [item["row_id"] for row in classes[len(old):] for item in row["summary_source"]]
        if (len(ids) != len(set(ids))
                or sum(row["train_rows"] for row in classes[len(old):]) != len(train_ids)):
            raise ValueError("INCA_RESUME_TRAIN_COUNTS")
        unpacked(state["sum_covariance"], (self.dimension, self.dimension))

    def restore(self, stage):
        """Verify the committed parent chain with order metadata and no TRAIN/DEV view."""
        self._path(stage)
        parent, parent_sha = None, None
        for number in range(1, stage + 1):
            blob = self._path(number).read_bytes()
            envelope = json.loads(blob)
            state, pin = envelope["state"], envelope["sha256"]
            if blob != canonical(envelope) or sha256(canonical(state)).hexdigest() != pin:
                raise ValueError("INCA_SNAPSHOT_HASH")
            self._validate(state, number, parent, parent_sha)
            parent, parent_sha = state, pin
        return parent, parent_sha

    def _publish(self, stage, state):
        path = self._path(stage)
        pin = sha256(canonical(state)).hexdigest()
        blob = canonical({"state": state, "sha256": pin})
        self.root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.root, prefix=".inca-") as temp:
            temp.write(blob)
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(temp.name, path)
            except FileExistsError:
                if path.read_bytes() != blob:
                    raise ValueError("INCA_COMMIT_CONFLICT")
            directory = os.open(self.root, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        return pin

    @contextmanager
    def _frozen_backend(self):
        before = json.loads(canonical(self.backend.fingerprint()))
        try:
            yield before
        finally:
            if self.backend.fingerprint() != before:
                raise ValueError("INCA_BACKEND_STATE_MUTATED")

    def advance(self, stage, stage_inputs):
        """Read the authorized TRAIN view and consume it once per committed generation."""
        if self._path(stage).exists():
            _, pin = self.restore(stage)
            return {"sha256": pin, "reused": True, "usage": {}}
        if type(stage_inputs) is not FiveArmStageInputs:
            raise ValueError("INCA_SIGNED_STAGE_INPUT_REQUIRED")
        training = stage_inputs.training(cohort=self.cohort, seed=self.seed, stage=stage)
        return self._advance(stage, training)

    def _advance(self, stage, training):
        path = self._path(stage)
        endpoint = self.plan[stage]
        if path.exists():
            _, pin = self.restore(stage)
            return {"sha256": pin, "reused": True, "usage": {}}
        parent, parent_sha = self.restore(stage - 1) if stage > 1 else (None, None)
        rows = training.current_train
        row_ids = [row.row_id for row in rows]
        labels = endpoint.classes[-10:]
        if (training.current_classes != labels or len(rows) != endpoint.train_count
                or digest(row_ids) != endpoint.train_sha or len(set(row_ids)) != len(row_ids)
                or {row.label for row in rows} != set(labels)):
            raise ValueError("INCA_TRAIN_ROLE")
        buckets = {label: [] for label in labels}
        moments = {label: Moments(self.dimension) for label in labels}
        cov = np.zeros((self.dimension, self.dimension), dtype="<f8")
        classes = []
        cursor = len(rows)
        if parent:
            cov += unpacked(parent["sum_covariance"], cov.shape)
            classes.extend(parent["classes"])
            cursor += parent["train_cursor"]
        usage = Counter(train_rows=len(rows), optimizer_steps=0)
        with self._frozen_backend():
            for row in rows:
                buckets[row.label].append(row)
                for vector in embed_text(self.backend, row.text, usage):
                    moments[row.label].add(vector)
            for label in labels:
                bucket = buckets[label]
                selected = sorted(bucket, key=lambda row: summary_order(self.seed, label, row.row_id))[:20]
                prompt = SUMMARY.format(requests_json=compact([row.text for row in selected]))
                summary = unicodedata.normalize("NFC", generate(self.backend, prompt, 256, False, usage)).strip()
                if not summary or self.backend.has_special(summary) or len(encode(self.backend, summary)) > 256:
                    raise ValueError("INCA_SUMMARY")
                stats = moments[label]
                cov += stats.m2 / stats.n
                classes.append({
                    "class_id": label, "n": stats.n, "mean": packed(stats.mean), "summary": summary,
                    "train_rows": len(bucket), "summary_source": [
                        {"row_id": row.row_id, "text_sha256": sha256(row.text.encode("utf-8")).hexdigest()}
                        for row in selected
                    ],
                })
                usage["summary_calls"] += 1
                usage["summary_source_rows"] += len(selected)
        state = {"identity": self.identity, "stage": stage, "parent_sha256": parent_sha, "classes": classes,
                 "train_ids": row_ids, "train_cursor": cursor, "class_count": len(classes),
                 "sum_covariance": packed(cov)}
        self._validate(state, stage, parent, parent_sha)
        Retrieval(state, self.dimension)
        return {"sha256": self._publish(stage, state), "reused": False, "usage": dict(usage)}

    def evaluate(self, stage, stage_inputs, *, check_query_prefill=False):
        """Read the authorized DEV view and return one frozen checkpoint."""
        if type(stage_inputs) is not FiveArmStageInputs:
            raise ValueError("INCA_SIGNED_STAGE_INPUT_REQUIRED")
        evaluation = stage_inputs.evaluation(cohort=self.cohort, seed=self.seed, stage=stage)
        return self._evaluate(stage, evaluation, check_query_prefill=check_query_prefill)

    def _evaluate(self, stage, evaluation, *, check_query_prefill=False):
        self._path(stage)
        endpoint = self.plan[stage]
        rows = evaluation.seen_dev
        if (evaluation.ordered_candidates != endpoint.classes or len(rows) != endpoint.dev_count
                or digest([row.row_id for row in rows]) != endpoint.dev_sha
                or any(row.label not in endpoint.classes for row in rows)):
            raise ValueError("INCA_DEV_ROLE")
        state, pin = self.restore(stage)
        retrieval = Retrieval(state, self.dimension)
        summaries = {row["class_id"]: row["summary"] for row in state["classes"]}
        traces = []
        usage = Counter(dev_rows=len(rows), optimizer_steps=0)

        def prefix(text):
            vectors = embed_text(self.backend, text, usage)
            retrieved, distances = retrieval.select(vectors)
            parts = [HEADER, *(compact([label, summaries[label]]) + "\n" for label in retrieved),
                     QUERY.format(text=text)]
            result = tuple(token for part in parts for token in encode(self.backend, part))
            return result, retrieved, distances

        def logprobs(tokens, attention, positions, targets):
            usage["scorer_sequences"] += 1
            usage["scorer_active_tokens"] += sum(attention)
            usage["scored_tokens_including_eos"] += len(targets)
            return self.backend.candidate_logprobs(tokens, attention, positions, targets)

        scorer = SharedCandidateScorer(logprobs, eos=EOS, pad=EOS)
        candidates = tuple((label, encode(self.backend, " " + label) + (EOS,)) for label in endpoint.classes)
        if check_query_prefill:
            from .query_prefill import PairedCudaScorer, PrefillDrift
            import torch
            qwen = self.backend.qwen

            def full_logits(tokens, attention, positions):
                ids = torch.tensor([tokens[:sum(attention)]], dtype=torch.long, device=self.backend.device)
                return qwen(input_ids=ids, use_cache=False).logits[0, positions]

            pair = PairedCudaScorer(qwen, full_logits, candidates=candidates, class_ids=endpoint.classes,
                                    eos=EOS, pad=EOS, padded_reference=False)
        with self._frozen_backend() as before:
            for row in rows:
                prefix_ids, retrieved, distances = prefix(row.text)
                ranked, scores = scorer.score(prefix_ids=prefix_ids, candidates=candidates)
                retrieved_winner = next(item["class_id"] for item in ranked if item["class_id"] in retrieved)
                record = {
                    "row_id": row.row_id, "gold": row.label, "prefix_ids": prefix_ids, "retrieved": retrieved,
                    "distances": distances, "ranked": ranked, "scores": scores, "restricted": retrieved_winner,
                }
                if check_query_prefill:
                    try:
                        record["query_prefill_pair"] = pair.check(prefix_ids=prefix_ids, historical=(ranked, scores))
                    except PrefillDrift as failure:
                        failure.evidence.update(row_id=row.row_id, snapshot_sha256=pin)
                        raise
                traces.append(record)
        _, after_pin = self.restore(stage)
        if after_pin != pin:
            raise ValueError("INCA_FROZEN_STAGE_MUTATED")
        correct = sum(row["gold"] == row["scores"]["predicted"] for row in traces)
        return {
            "scope": self.backend.binding["scope"], "state_before_sha256": pin, "state_after_sha256": after_pin,
            "backend_before": before, "backend_after": before, "usage": dict(usage),
            "candidate_spans": candidates, "rows": traces,
            **({"query_prefill_counts": dict(pair.stats)} if check_query_prefill else {}),
            "report": {"denominator": len(rows), "all_seen_correct": correct,
                       "gold_in_retrieval": sum(row["gold"] in row["retrieved"] for row in traces),
                       "outside_retrieval": sum(row["scores"]["predicted"] not in row["retrieved"] for row in traces),
                       "restricted_correct": sum(row["gold"] == row["restricted"] for row in traces)},
        }
