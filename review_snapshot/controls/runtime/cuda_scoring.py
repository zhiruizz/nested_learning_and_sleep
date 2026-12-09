"""EOS-inclusive scoring for frozen candidate tables on one CUDA device."""

import torch
from torch.nn.functional import pad as right_pad

from .row_math import row_log_softmax


CONTEXT_LIMIT = 32768


def _token(token):
    return type(token) is int and token >= 0


def _signed_totals(values):
    """Match signed CPython 3.12 float sum in token order, across candidates."""
    total = torch.zeros_like(values[:, 0])
    correction = torch.zeros_like(total)
    for value in values.unbind(dim=1):
        updated = total + value
        correction = correction + torch.where(
            total.abs() >= value.abs(), (total - updated) + value, (value - updated) + total
        )
        total = updated
    return total + correction


class CudaCandidateScorer:
    """Bind a frozen scope once, then score each query using only its prefix.

    forward_logits(tokens, attention, positions) returns the CUDA logits for
    the requested causal rows as a [class_name_tokens + 1, vocabulary] tensor.
    """

    def __init__(self, forward_logits, *, device, eos, pad, candidates, class_ids, scope):
        device = torch.device(device)
        if device.type != "cuda" or device.index is None:
            raise ValueError("SCORER_EXPLICIT_CUDA_DEVICE_REQUIRED")
        if not _token(eos) or not _token(pad):
            raise ValueError("SCORER_SPECIAL_TOKEN")

        if isinstance(class_ids, str):
            raise ValueError("SCORER_CANDIDATE_IDS")
        class_ids = tuple(class_ids)
        if (any(not isinstance(label, str) or not label for label in class_ids)
                or len(set(class_ids)) != len(class_ids)):
            raise ValueError("SCORER_CANDIDATE_IDS")
        count = len(class_ids)
        if scope == "all_seen":
            if not 10 <= count <= 150 or count % 10:
                raise ValueError("SCORER_ALL_SEEN_COUNT")
        elif scope == "r2_current":
            if count != 10:
                raise ValueError("SCORER_R2_CURRENT_COUNT")
        else:
            raise ValueError("SCORER_SCOPE")
        candidates = tuple((label, tuple(span)) for label, span in candidates)
        if tuple(label for label, _ in candidates) != class_ids:
            raise ValueError("SCORER_FROZEN_CANDIDATE_ORDER")
        for _, span in candidates:
            if (len(span) < 2 or any(not _token(token) for token in span)
                    or span[-1] != eos or any(token in (pad, eos) for token in span[:-1])):
                raise ValueError("CLASS_NAME_EOS_SPAN")

        self._forward_logits = forward_logits
        self._device = device
        self._pad = pad
        self._eos = eos
        self._candidates = candidates
        self._class_ids = class_ids
        self._lengths = tuple(len(span) for _, span in candidates)
        self._width = max(self._lengths)
        if self._width >= CONTEXT_LIMIT:
            raise ValueError("ICL_CONTEXT_OVERFLOW")
        self._lexical_indices = tuple(sorted(range(count), key=class_ids.__getitem__))

    @torch.no_grad()
    def score(self, *, prefix_ids):
        prefix = tuple(prefix_ids)
        if not prefix or any(not _token(token) or token in (self._pad, self._eos) for token in prefix):
            raise ValueError("SCORER_PREFIX_TOKEN")
        if len(prefix) + self._width > CONTEXT_LIMIT:
            raise ValueError("ICL_CONTEXT_OVERFLOW")

        selected = []
        for (_, span), length in zip(self._candidates, self._lengths, strict=True):
            active_end = len(prefix) + length
            padding = self._width - length
            tokens = prefix + span + (self._pad,) * padding
            attention = (True,) * active_end + (False,) * padding
            positions = slice(len(prefix) - 1, active_end - 1)
            logits = self._forward_logits(tokens, attention, positions)
            if not isinstance(logits, torch.Tensor) or logits.device != self._device:
                raise ValueError("SCORER_LOGITS_CUDA_DEVICE")
            if (logits.ndim != 2 or logits.shape[0] != length or logits.shape[1] <= max(span)
                    or not logits.is_floating_point()):
                raise ValueError("SCORER_LOGITS_SHAPE_OR_DTYPE")

            # Match the original single-row FP32 normalization, then gather the
            # class-name tokens and EOS. Prompt and model padding never enter it.
            targets = torch.tensor(span, device=self._device, dtype=torch.long)
            values = row_log_softmax(logits).gather(1, targets[:, None]).squeeze(1)
            selected.append(right_pad(values, (0, padding)))
            del logits

        values = torch.stack(selected).to(torch.float64)
        invalid = (~values.isfinite() | (values > 0)).any(dim=1)
        lengths = torch.tensor(self._lengths, device=self._device, dtype=torch.float64)
        totals = _signed_totals(values)
        means = totals / lengths

        # Stable sorts from least to most significant key implement the tuple
        # (-mean, -total, class_id) without an epsilon or dtype conversion.
        order = torch.tensor(self._lexical_indices, device=self._device, dtype=torch.long)
        order = order[totals[order].argsort(descending=True, stable=True)]
        order = order[means[order].argsort(descending=True, stable=True)]

        # Transfer only the completed scores, rank indices and audit span.
        packet = torch.cat(
            (totals[:, None], means[:, None], order[:, None].to(torch.float64),
             invalid[:, None].to(torch.float64), values), dim=1
        ).tolist()
        if any(row[3] for row in packet):
            raise ValueError("SCORER_INVALID_LOGPROB")

        ranked = []
        for row in packet:
            index = int(row[2])
            ranked.append({
                "class_id": self._class_ids[index],
                "includes_EOS": True,
                "logprobs": packet[index][4:4 + self._lengths[index]],
            })
        return ranked, {
            "candidate_order": list(self._class_ids),
            "class_scores": [row[1] for row in packet],
            "class_totals": [row[0] for row in packet],
            "predicted": ranked[0]["class_id"],
        }
