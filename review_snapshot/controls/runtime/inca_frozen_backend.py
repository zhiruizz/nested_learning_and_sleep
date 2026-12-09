"""Local-only Qwen/SBERT adapter. Supply approved SBERT file hashes before real runs."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import random
import re

import numpy as np

from .inca_adapted import EOS, Generation, canonical


QWEN_MODEL = "Qwen/Qwen3-0.6B-Base"
QWEN_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
QWEN_PINS = {
    "model.safetensors": "0000000000000000000000000000000000000000000000000000000000000000",
    "tokenizer.json": "0000000000000000000000000000000000000000000000000000000000000000",
    "tokenizer_config.json": "0000000000000000000000000000000000000000000000000000000000000000",
    "config.json": "0000000000000000000000000000000000000000000000000000000000000000",
    "generation_config.json": "0000000000000000000000000000000000000000000000000000000000000000",
}
SBERT_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"
SBERT_REVISION = "c9a2bfebc254878aee8c3aca9e6844d5bbb102d1"
SBERT_FILES = {
    "model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
    "sentence_bert_config.json", "1_Pooling/config.json",
}


def read_pins(root, pins):
    root = Path(root)
    blobs = {}
    for name, pin in pins.items():
        blob = (root / name).read_bytes()
        if sha256(blob).hexdigest() != pin:
            raise ValueError("INCA_MODEL_FILE_PIN:" + name)
        blobs[name] = blob
    return blobs


class FrozenModels:
    """Use bare frozen Qwen and separately encode each tag with frozen MiniLM."""

    dimension = 384
    eos_token_id = EOS

    def __init__(self, *, qwen_root, sbert_root, sbert_pins, device):
        import torch
        from safetensors.torch import load
        from tokenizers import Tokenizer
        from transformers import BertConfig, BertModel, Qwen3Config, Qwen3ForCausalLM

        if set(sbert_pins) != SBERT_FILES or any(not re.fullmatch(r"[0-9a-f]{64}", pin) for pin in sbert_pins.values()):
            raise ValueError("INCA_APPROVED_SBERT_PINS_REQUIRED")
        if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
            raise ValueError("INCA_DETERMINISTIC_TORCH_REQUIRED")
        self.torch = torch
        self.device = torch.device(device)
        self.binding = {
            "scope": "REAL_FROZEN_BACKEND",
            "qwen": {"model": QWEN_MODEL, "revision": QWEN_REVISION, "files": QWEN_PINS.copy()},
            "sbert": {"model": SBERT_MODEL, "revision": SBERT_REVISION, "files": dict(sbert_pins)},
            "device": str(self.device), "precision": {"qwen": "bf16", "sbert": "fp32", "log_softmax": "fp32"},
            "software": {name: version(name) for name in ("torch", "transformers", "tokenizers", "safetensors")},
            "deterministic_algorithms": True,
        }
        if self.device.type == "cuda":
            self.binding["cuda_device"] = torch.cuda.get_device_name(self.device)
            self.binding["cuda_version"] = torch.version.cuda

        qwen = read_pins(qwen_root, QWEN_PINS)
        config = Qwen3Config.from_dict(json.loads(qwen["config.json"]))
        generation = json.loads(qwen["generation_config.json"])
        if (config.eos_token_id != EOS or generation["eos_token_id"] != EOS
                or config.max_position_embeddings != 32768):
            raise ValueError("INCA_QWEN_CONFIG")
        config._attn_implementation = "eager"
        self.tokenizer = Tokenizer.from_buffer(qwen["tokenizer.json"])
        if self.tokenizer.token_to_id("<|endoftext|>") != EOS:
            raise ValueError("INCA_QWEN_EOS")
        self.qwen = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16)
        missing, unexpected = self.qwen.load_state_dict(load(qwen.pop("model.safetensors")), strict=False)
        if unexpected or (missing and not (missing == ["lm_head.weight"] and config.tie_word_embeddings)):
            raise ValueError("INCA_QWEN_STATE_KEYS")
        self.qwen.tie_weights()
        self.qwen.to(self.device).requires_grad_(False).eval()

        sbert = read_pins(sbert_root, sbert_pins)
        config = BertConfig.from_dict(json.loads(sbert["config.json"]))
        config._attn_implementation = "eager"
        pooling = json.loads(sbert["1_Pooling/config.json"])
        if (config.hidden_size != self.dimension or config.num_hidden_layers != 6
                or json.loads(sbert["sentence_bert_config.json"])["max_seq_length"] != 128
                or {key for key, enabled in pooling.items() if key.startswith("pooling_mode_") and enabled}
                != {"pooling_mode_mean_tokens"}):
            raise ValueError("INCA_SBERT_CONFIG")
        self.sbert_tokenizer = Tokenizer.from_buffer(sbert["tokenizer.json"])
        self.sbert_tokenizer.no_truncation()
        self.sbert_tokenizer.no_padding()
        self.sbert = BertModel(config, add_pooling_layer=False)
        state = {key.removeprefix("bert."): tensor for key, tensor in load(sbert.pop("model.safetensors")).items()}
        missing, unexpected = self.sbert.load_state_dict(state, strict=False)
        if missing or any(key not in {"pooler.dense.weight", "pooler.dense.bias", "embeddings.position_ids",
                                      "embeddings.token_type_ids"} for key in unexpected):
            raise ValueError("INCA_SBERT_STATE_KEYS")
        self.sbert.to(device=self.device, dtype=torch.float32).requires_grad_(False).eval()
        self.specials = tuple(token.content for token in self.tokenizer.get_added_tokens_decoder().values()
                              if token.special)

    def encode(self, text, special=False):
        return self.tokenizer.encode(text, add_special_tokens=special).ids

    def has_special(self, text):
        return any(token in text for token in self.specials)

    def generate(self, ids, budget, *, stop_at_lf):
        torch = self.torch
        generated = []
        cache = None
        inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            for step in range(1, budget + 1):
                output = self.qwen(input_ids=inputs, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                logits = output.logits[0, -1]
                if not torch.isfinite(logits).all().item():
                    raise ValueError("INCA_QWEN_GENERATION_NONFINITE")
                token = int(logits.argmax())
                if token == EOS:
                    return Generation(self.tokenizer.decode(generated, skip_special_tokens=False), step, "eos")
                generated.append(token)
                if stop_at_lf:
                    decoded = self.tokenizer.decode(generated, skip_special_tokens=False)
                    if "\n" in decoded:
                        return Generation(decoded.split("\n", 1)[0], step, "lf")
                inputs = torch.tensor([[token]], dtype=torch.long, device=self.device)
        return Generation(self.tokenizer.decode(generated, skip_special_tokens=False), budget, "limit")

    def embed(self, tags):
        torch = self.torch
        encoded = [self.sbert_tokenizer.encode(tag, add_special_tokens=True) for tag in tags]
        if any(not 1 <= len(row.ids) <= 128 for row in encoded):
            raise ValueError("INCA_SBERT_CONTEXT")
        results = []
        with torch.no_grad():
            for row in encoded:
                ids = torch.tensor([row.ids], device=self.device)
                mask = torch.tensor([row.attention_mask], device=self.device)
                hidden = self.sbert(input_ids=ids, attention_mask=mask).last_hidden_state[0].float()
                results.append((hidden * mask.T).sum(0) / mask.sum())
        return torch.stack(results).cpu().numpy()

    def candidate_logprobs(self, tokens, attention, positions, targets):
        from .row_math import selected_logprobs

        torch = self.torch
        inputs = torch.tensor([tokens[:sum(attention)]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.qwen(input_ids=inputs, use_cache=False).logits[0, positions]
            return selected_logprobs(logits, targets).cpu().tolist()

    def fingerprint(self):
        """Hash live parameter, buffer, tokenizer and RNG state before/after a pass."""
        torch = self.torch
        models = {}
        for name, module in (("qwen", self.qwen), ("sbert", self.sbert)):
            checksum = sha256()
            for key, tensor in (*module.named_parameters(), *module.named_buffers()):
                checksum.update(canonical([key, str(tensor.dtype), list(tensor.shape), tensor.requires_grad]))
                checksum.update(tensor.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())
            checksum.update(canonical([(key, child.training) for key, child in module.named_modules()]))
            models[name] = checksum.hexdigest()
        rng = sha256(repr((random.getstate(), np.random.get_state())).encode())
        rng.update(torch.get_rng_state().numpy().tobytes())
        if self.device.type == "cuda":
            rng.update(torch.cuda.get_rng_state(self.device).numpy().tobytes())
        return {
            "weights_buffers_sha256": models,
            "rng_sha256": rng.hexdigest(),
            "tokenizers_sha256": [sha256(tok.to_str().encode()).hexdigest()
                                  for tok in (self.tokenizer, self.sbert_tokenizer)],
        }
