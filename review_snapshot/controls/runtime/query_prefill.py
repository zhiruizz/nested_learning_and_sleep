"""Experimental one-query Qwen3 prefix reuse with a mandatory paired reference."""

from contextlib import contextmanager, nullcontext
import math
import time

import torch

from .cuda_scoring import CudaCandidateScorer


class PrefillDrift(ValueError):
    def __init__(self, evidence):
        super().__init__("SCORER_PREFILL_PAIR_DRIFT")
        self.evidence = evidence


@contextmanager
def qwen_query_forward(model, prefix, counters, *, scope=nullcontext):
    """Own one unpadded DynamicCache and reset to the prefix after each suffix."""
    from transformers.cache_utils import DynamicCache, DynamicLayer

    if model.training or model.config.model_type != "qwen3" or model.config.use_sliding_window:
        raise ValueError("SCORER_PREFILL_QWEN_BINDING")
    device = next(model.parameters()).device
    length = len(prefix)
    cache = DynamicCache(config=model.config)
    if not cache.layers or any(type(layer) is not DynamicLayer for layer in cache.layers):
        raise ValueError("SCORER_PREFILL_REQUIRES_FULL_DYNAMIC_CACHE")

    def assert_length(expected):
        if any(layer.get_seq_length() != expected for layer in cache.layers):
            raise ValueError("SCORER_PREFILL_CACHE_LENGTH")

    head = None
    try:
        with torch.no_grad():
            input_ids = torch.tensor([prefix], dtype=torch.long, device=device)
            with scope("cache_prefix"):
                prefill = model(
                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                    cache_position=torch.arange(length, device=device), past_key_values=cache,
                    use_cache=True, logits_to_keep=1,
                )
            assert_length(length)
            if prefill.past_key_values is not cache or prefill.logits.shape[:2] != (1, 1):
                raise ValueError("SCORER_PREFILL_OUTPUT")
            head = prefill.logits[0]
            del prefill
        counters["physical_prefills"] += 1
        counters["prefill_tokens"] += length

        @torch.no_grad()
        def forward(tokens, attention, positions):
            if cache is None or head is None:
                raise ValueError("SCORER_PREFILL_CLOSED")
            active = sum(attention)
            if (tokens[:length] != prefix or positions != slice(length - 1, active - 1)
                    or active <= length + 1 or attention != (True,) * active + (False,) * (len(tokens) - active)):
                raise ValueError("SCORER_PREFILL_CAUSAL_BINDING")
            # The last prefix logit predicts the first label token. Feed every
            # label token, excluding EOS, so the final suffix logit predicts EOS.
            continuation = tokens[length:active - 1]
            assert_length(length)
            try:
                with scope("cache_suffix"):
                    result = model(
                        input_ids=torch.tensor([continuation], dtype=torch.long, device=device),
                        attention_mask=torch.ones((1, active - 1), dtype=torch.long, device=device),
                        cache_position=torch.arange(length, active - 1, device=device),
                        past_key_values=cache, use_cache=True,
                    )
                assert_length(active - 1)
                if result.past_key_values is not cache or result.logits.shape[:2] != (1, len(continuation)):
                    raise ValueError("SCORER_PREFILL_SUFFIX_OUTPUT")
                counters["suffix_forwards"] += 1
                counters["suffix_tokens"] += len(continuation)
                return torch.cat((head, result.logits[0]), dim=0)
            finally:
                cache.crop(length)
                assert_length(length)

        yield forward
    finally:
        cache = None
        head = None


def comparison(reference, candidate):
    ranked_a, row_a = reference
    ranked_b, row_b = candidate
    if row_a["candidate_order"] != row_b["candidate_order"]:
        raise ValueError("SCORER_PREFILL_CANDIDATE_ORDER")
    order = row_a["candidate_order"]
    ra = [item["class_id"] for item in ranked_a]
    rb = [item["class_id"] for item in ranked_b]
    by_class = [{item["class_id"]: item for item in ranked} for ranked in (ranked_a, ranked_b)]
    first = None
    maxima = dict(token=0.0, mean=0.0, total=0.0)
    for i, label in enumerate(order):
        a, b = (table[label] for table in by_class)
        if not a["includes_EOS"] or not b["includes_EOS"]:
            raise ValueError("SCORER_PREFILL_EOS")
        fields = {
            "token": tuple(zip(a["logprobs"], b["logprobs"], strict=True)),
            "mean": ((row_a["class_scores"][i], row_b["class_scores"][i]),),
            "total": ((row_a["class_totals"][i], row_b["class_totals"][i]),),
        }
        for field, values in fields.items():
            for index, (left, right) in enumerate(values):
                if not math.isfinite(left) or not math.isfinite(right):
                    raise ValueError("SCORER_PREFILL_NONFINITE")
                maxima[field] = max(maxima[field], abs(left-right))
                if first is None and left != right:
                    first = {"class_id": label, "field": field, "index": index, "reference": left, "candidate": right}
    rank_equal = ra == rb and row_a["predicted"] == row_b["predicted"]
    return {"equal": first is None and rank_equal, "rank_equal": rank_equal,
            "first_difference": first, "maximum_absolute_drift": maxima,
            "reference_rank": ra, "candidate_rank": rb}


class PairedCudaScorer:
    """Acceptance entry only; returns the historical row iff both paired paths match."""

    def __init__(self, model, full_logits, *, candidates, class_ids, eos, pad, padded_reference, scope=nullcontext):
        self.model = model
        self.device = next(model.parameters()).device
        self.stats = {"logical_candidates": 0, "full_forwards": 0, "reference_input_tokens": 0,
                      "physical_prefills": 0, "prefill_tokens": 0, "suffix_forwards": 0, "suffix_tokens": 0}
        self.options = dict(device=self.device, candidates=candidates, class_ids=class_ids,
                            eos=eos, pad=pad, scope="all_seen")
        self.count = len(class_ids)
        self.scope = scope

        def reference(tokens, attention, positions):
            self.stats["full_forwards"] += 1
            self.stats["reference_input_tokens"] += len(tokens) if padded_reference else sum(attention)
            return full_logits(tokens, attention, positions)

        self.reference = CudaCandidateScorer(reference, **self.options)

    def _measure(self, function):
        torch.cuda.synchronize(self.device)
        before = torch.cuda.memory_allocated(self.device)
        start = time.perf_counter()
        result = function()
        torch.cuda.synchronize(self.device)
        cost = {"wall_seconds": time.perf_counter()-start, "start_allocated_bytes": before,
                "process_high_water_bytes": torch.cuda.max_memory_allocated(self.device)}
        return result, cost

    def check(self, *, prefix_ids, historical):
        prefix = tuple(prefix_ids)
        baseline = dict(self.stats)
        with self.scope("cuda_full"):
            reference, ref_cost = self._measure(lambda: self.reference.score(prefix_ids=prefix))

        def cached_run():
            with qwen_query_forward(self.model, prefix, self.stats, scope=self.scope) as provider:
                return CudaCandidateScorer(provider, **self.options).score(prefix_ids=prefix)

        cached, cached_cost = self._measure(cached_run)
        self.stats["logical_candidates"] += self.count
        delta = {key: value-baseline[key] for key, value in self.stats.items()}
        if (delta["full_forwards"], delta["physical_prefills"], delta["suffix_forwards"]) != (self.count, 1, self.count):
            raise ValueError("SCORER_PREFILL_COUNTERS")
        receipt = {"counts": delta, "reference_cost": ref_cost, "prefill_cost": cached_cost,
                   "historical_vs_cuda": comparison(historical, reference),
                   "cuda_full_vs_prefill": comparison(reference, cached)}
        if any(not receipt[key]["equal"] for key in ("historical_vs_cuda", "cuda_full_vs_prefill")):
            raise PrefillDrift(receipt)
        return receipt
