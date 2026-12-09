"""Frozen single-anchor cumulative diagonal EWC in LoRA coordinates."""

from hashlib import sha256
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .proposed_inputs import build


AWAKE_RECIPE = {"awake_input_construction": {
    "header": "Classify intent.\nQuery: ", "suffix": "\nIntent:", "max_total_tokens": 128,
}}
OPTIMIZER = dict(lr=0.0002, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 amsgrad=False, fused=False, foreach=False)
QWEN_LAYOUT = {"layers": 28, "input": 1024, "q_proj": 2048, "v_proj": 1024}
BASE_WEIGHTS_SHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
CUDA_INIT_VERSION = "ewc-lora-cuda-generator-uniform-v1"


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def tensor_bytes(tensor):
    return tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()


def tensor_digest(state):
    h = sha256()
    for name, tensor in sorted(state.items()):
        h.update(canonical([name, str(tensor.dtype), list(tensor.shape),
                            tensor.numel() * tensor.element_size()]))
        h.update(tensor_bytes(tensor))
    return h.hexdigest()


def owned(params, device=None):
    return {name: p.detach().to(device=device or p.device, copy=True) for name, p in params.items()}


def init_stream(device, seed, fixture):
    if fixture:
        return {"version": "ewc-lora-cpu-legacy-v1", "seed": seed}
    if device.type != "cuda":
        raise ValueError("EWC_CUDA_REQUIRED")
    return {"version": CUDA_INIT_VERSION, "seed": seed,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device))}


class LoRAProjection(nn.Module):
    def __init__(self, base, generator):
        super().__init__()
        self.base = base
        a = torch.empty(8, base.in_features, dtype=torch.float32, device=base.weight.device)
        a.uniform_(-1 / math.sqrt(base.in_features), 1 / math.sqrt(base.in_features), generator=generator)
        self.lora_A = nn.Module()
        self.lora_A.weight = nn.Parameter(a)
        self.lora_B = nn.Module()
        self.lora_B.weight = nn.Parameter(torch.zeros(base.out_features, 8, dtype=torch.float32,
                                                      device=base.weight.device))

    def forward(self, x):
        native = self.base(x)
        with torch.autocast(x.device.type, enabled=False):
            low_rank = F.linear(F.linear(x.float(), self.lora_A.weight), self.lora_B.weight)
            return (native.float() + 2 * low_rank).to(native.dtype)


def register_lora(model, seed, fixture_layout=None):
    layout = QWEN_LAYOUT if fixture_layout is None else fixture_layout
    device = next(model.parameters()).device
    if fixture_layout is None and device.type != "cuda":
        raise ValueError("EWC_CUDA_REQUIRED")
    dtype = torch.bfloat16 if fixture_layout is None else torch.float32
    if any(p.device != device or p.dtype != dtype for p in model.parameters()):
        raise ValueError("EWC_BASE_DTYPE_OR_DEVICE")
    if fixture_layout is not None and device.type != "cpu":
        raise ValueError("EWC_FIXTURE_CPU_REQUIRED")
    if len(model.model.layers) != layout["layers"]:
        raise ValueError("EWC_LAYER_COUNT")
    model.requires_grad_(False).eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    expected = {}
    for path in sorted(f"model.layers.{i}.self_attn.{proj}"
                       for i in range(layout["layers"]) for proj in ("q_proj", "v_proj")):
        parent, proj = path.rsplit(".", 1)
        attention = model.get_submodule(parent)
        base = getattr(attention, proj)
        if not isinstance(base, nn.Linear) or (base.in_features, base.out_features) != (layout["input"], layout[proj]):
            raise ValueError("EWC_CANONICAL_PROJECTION")
        setattr(attention, proj, LoRAProjection(base, generator))
        expected[path + ".lora_A.weight"] = (8, layout["input"])
        expected[path + ".lora_B.weight"] = (layout[proj], 8)
    params = dict(sorted((n, p) for n, p in model.named_parameters() if p.requires_grad))
    if {n: tuple(p.shape) for n, p in params.items()} != expected:
        raise ValueError("EWC_CANONICAL_TENSORS")
    if len({p.untyped_storage().data_ptr() for p in params.values()}) != len(params):
        raise ValueError("EWC_PARAMETER_ALIAS")
    return params


def logits(model, ids, attention):
    device = next(model.parameters()).device
    with torch.autocast(device.type, enabled=False):
        return model(input_ids=torch.tensor([ids], device=device, dtype=torch.long),
                     attention_mask=torch.tensor([attention], device=device, dtype=torch.long),
                     use_cache=False).logits[0]


def row_loss(model, tokenizer, row, *, check_finite=True):
    example = build({"id": row.row_id, "label": row.label, "text": row.text, "split": "train"},
                    tokenizer, AWAKE_RECIPE, enabled=True)
    ids, start = example["tokens"], example["prefix_length"]
    z = logits(model, ids, [1] * len(ids))
    targets = torch.tensor(ids[start:], device=z.device, dtype=torch.long)
    loss = F.cross_entropy(z[start - 1:-1].float(), targets)
    if check_finite and not torch.isfinite(loss):
        raise ValueError("EWC_NONFINITE_ROW_LOSS")
    return loss, len(ids), targets.numel()


def penalty(params, reference, cumulative, coefficient):
    first = next(iter(params.values()))
    value = first.new_zeros(())
    if reference is not None:
        for name, theta in params.items():
            value = value + (cumulative[name] * (theta - reference[name]).square()).sum()
    return value * (coefficient / 2)


def awake(model, params, optimizer, tokenizer, rows, reference, cumulative, coefficient):
    if len(rows) != 200 or len({r.row_id for r in rows}) != 200:
        raise ValueError("EWC_AWAKE_COVERAGE")
    device = next(iter(params.values())).device
    if reference is not None and any(t.device != device for state in (reference, cumulative) for t in state.values()):
        raise ValueError("EWC_PENALTY_DEVICE")
    trace = []
    optimizer.zero_grad(set_to_none=True)
    for row in rows:
        loss, tokens, targets = row_loss(model, tokenizer, row)
        regularizer = penalty(params, reference, cumulative, coefficient)
        objective = loss + regularizer
        if not torch.isfinite(objective):
            raise ValueError("EWC_NONFINITE_OBJECTIVE")
        objective.backward()
        if any(p.grad is None for p in params.values()):
            raise ValueError("EWC_MISSING_AWAKE_GRADIENT")
        grad_norm = nn.utils.clip_grad_norm_(tuple(params.values()), 1.0, norm_type=2.0,
                                             error_if_nonfinite=True, foreach=False)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        trace.append([row.row_id, tokens, targets, loss.item(), regularizer.item(), grad_norm.item()])
    return trace


def estimate_fisher(model, params, tokenizer, rows, old_cumulative):
    if not rows or len(rows) != len({r.row_id for r in rows}):
        raise ValueError("EWC_FISHER_COVERAGE")
    device = next(iter(params.values())).device
    if any(p.device != device for p in params.values()):
        raise ValueError("EWC_FISHER_DEVICE")
    if old_cumulative is not None and any(t.device != device for t in old_cumulative.values()):
        raise ValueError("EWC_CUMULATIVE_DEVICE")
    totals = {n: torch.zeros_like(p, dtype=torch.float64) for n, p in params.items()}
    finite = torch.ones((), dtype=torch.bool, device=device)
    trace = []
    losses = []
    for row in rows:
        loss, tokens, targets = row_loss(model, tokenizer, row, check_finite=False)
        finite.logical_and_(torch.isfinite(loss.detach()))
        grads = torch.autograd.grad(loss, tuple(params.values()))
        for total, grad in zip(totals.values(), grads, strict=True):
            if grad.dtype != torch.float32 or grad.device != device:
                raise ValueError("EWC_FISHER_GRADIENT")
            detached = grad.detach()
            finite.logical_and_(torch.isfinite(detached).all())
            total.add_(detached.double().square())
        trace.append([row.row_id, tokens, targets])
        losses.append(loss.detach())
    if not bool(finite):
        raise ValueError("EWC_FISHER_NONFINITE")
    fisher = {n: acc.div_(len(trace)) for n, acc in totals.items()}
    cumulative = {n: (t if old_cumulative is None else t + old_cumulative[n].double()).float()
                  for n, t in fisher.items()}
    if not bool(torch.stack([torch.isfinite(t).all() for t in cumulative.values()]).all()):
        raise ValueError("EWC_FISHER_OVERFLOW")
    for entry, loss in zip(trace, torch.stack(losses).cpu().tolist(), strict=True):
        entry.append(loss)
    return fisher, cumulative, trace
