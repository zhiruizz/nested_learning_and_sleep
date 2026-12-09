"""Byte format and binding checks for the CUDA v1 initialization witness."""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

BASE_CONTRACT = "contracts/EWC_METHOD_PREREG.json"
INIT_CONTRACT = "contracts/EWC_CUDA_INIT_ADDENDUM.json"
BASE_PIN = "0000000000000000000000000000000000000000000000000000000000000000"
INIT_PIN = "0000000000000000000000000000000000000000000000000000000000000000"
VERSION = "ewc-lora-cuda-generator-uniform-v1"
CONTRACTS = {"base_preregistration_sha256": BASE_PIN, "initialization_addendum_sha256": INIT_PIN}
LAYOUT_PIN = "0000000000000000000000000000000000000000000000000000000000000000"
MODEL = {"id": "Qwen/Qwen3-0.6B-Base", "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
         "base_precision": "BF16 frozen"}
BASE_WEIGHTS_PIN = "0000000000000000000000000000000000000000000000000000000000000000"
PAYLOAD_BYTES = 4587520
PAYLOAD_PATH = "initialization.bin"
WITNESS_PATH = "initialization.json"
WITNESS_SCHEMA = "nls.ewc-initialization-witness.v1"
DIGEST_FIELDS = ("initialization_sha256", "initialization_A_sha256", "initialization_B_sha256")
RUNTIME_FILES = ("runtime/shared_score_contract.py", "runtime/scoring.py", "runtime/row_math.py",
                 "runtime/cuda_scoring.py", "runtime/query_prefill.py",
                 "runtime/ewc_forward_accounting.py",
                 "runtime/proposed_inputs.py", "runtime/five_arm_stage_inputs.py",
                 "runtime/ewc_lora.py", "runtime/ewc_initialization.py", "runtime/ewc_candidate.py")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def strict_json(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("EWC_INITIALIZATION_DUPLICATE_KEY")
        return result

    def nonfinite(_):
        raise ValueError("EWC_INITIALIZATION_JSON_NONFINITE")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def check_contracts(binding):
    for field, approved in CONTRACTS.items():
        if binding.get(field) != approved:
            raise ValueError("EWC_CONTRACT_PIN:" + field)


def expected_run(manifest, manifest_sha, run_id):
    files = manifest["overlay_files"]
    qwen = manifest["qwen"]
    cell = manifest["cell"]
    if (qwen["model_id"] != MODEL["id"] or qwen["revision"] != MODEL["revision"]
            or qwen["precision"] != {"base": "BF16", "lora": "FP32"}
            or qwen["files"]["model.safetensors"]["sha256"] != BASE_WEIGHTS_PIN):
        raise ValueError("EWC_INITIALIZATION_MODEL_BINDING")
    return {
        "arm": "EWC", "scope": "QWEN_PREVIEW_CANDIDATE", "run_id": run_id,
        "seed": cell["seed"], "cohort": cell["cohort"], "lambda": cell["lambda"],
        "runtime_manifest_sha256": manifest_sha, **CONTRACTS, "model": MODEL,
        "base_file_sha256": BASE_WEIGHTS_PIN,
        "source_pins": {"method_contract": BASE_PIN, "initialization_addendum": INIT_PIN,
                        "stage_contract": files["contracts/C_15_STAGE_CALL_CONTRACT.json"],
                        "tokenizer_binding": qwen["files"]["tokenizer.json"]["sha256"],
                        **{name: files[name] for name in ("entry.py", *RUNTIME_FILES)}},
    }


def payload_descriptor(raw):
    return {"path": PAYLOAD_PATH, "sha256": sha(raw), "bytes": len(raw)}


def content_digests(layout, raw):
    # The reviewed tensor_digest format uses the device values' native FP32 bytes.
    if (sys.byteorder != "little" or sha(canonical(layout)) != LAYOUT_PIN
            or len(raw) != PAYLOAD_BYTES):
        raise ValueError("EWC_INITIALIZATION_LAYOUT_OR_SIZE")
    combined, a_only, b_only = (hashlib.sha256() for _ in DIGEST_FIELDS)
    offset = 0
    for name, shape, dtype in layout:
        size = 4 * shape[0] * shape[1]
        segment = memoryview(raw)[offset:offset + size]
        offset += size
        header = canonical([name, dtype, shape, size])
        if name.endswith(".lora_A.weight"):
            if any(not -0.03125 <= value < 0.03125 for (value,) in struct.iter_unpack("<f", segment)):
                raise ValueError("EWC_INITIALIZATION_A_RANGE")
            subset = a_only
        else:
            if segment != bytes(size):
                raise ValueError("EWC_INITIALIZATION_B_ZERO")
            subset = b_only
        for target in (combined, subset):
            target.update(header)
            target.update(segment)
    return dict(zip(DIGEST_FIELDS, (h.hexdigest() for h in (combined, a_only, b_only)), strict=True))


def validate_allocation(allocation):
    if (not isinstance(allocation, dict)
            or any(not isinstance(allocation.get(k), str) or not allocation[k]
                   for k in ("job_id", "gpu_uuid", "cgroup"))
            or any(type(allocation.get(k)) is not int or allocation[k] <= 0
                   for k in ("pid", "pid_start_ticks"))
            or type(allocation.get("allocation_started_epoch")) not in (int, float)
            or not 0 < allocation["allocation_started_epoch"] < float("inf")):
        raise ValueError("EWC_INITIALIZATION_ALLOCATION")


def read_witness(path, witness_sha, capture, expected):
    """Check pinned witness and payload bytes, as well as the caller's expected run fields."""
    if path.name != WITNESS_PATH:
        raise ValueError("EWC_INITIALIZATION_WITNESS_PATH")
    witness = strict_json(capture(path, witness_sha))
    json_expected = strict_json(canonical(expected))
    if (not isinstance(witness, dict) or witness.get("schema") != WITNESS_SCHEMA
            or any(witness.get(k) != v for k, v in json_expected.items())):
        raise ValueError("EWC_INITIALIZATION_WITNESS_BINDING")
    check_contracts(witness)
    validate_allocation(witness.get("allocation"))
    stream = witness.get("initialization_stream")
    if (not isinstance(stream, dict) or stream.get("version") != VERSION
            or stream.get("seed") != witness.get("seed")
            or any(not isinstance(stream.get(k), str) or not stream[k]
                   for k in ("device_name", "torch", "cuda"))
            or not isinstance(stream.get("capability"), list) or len(stream["capability"]) != 2
            or any(type(part) is not int or part < 0 for part in stream["capability"])):
        raise ValueError("EWC_INITIALIZATION_STREAM")
    pins = [witness.get(k) for k in ("base_file_sha256", "base_tensor_sha256", "runtime_manifest_sha256",
                                    *DIGEST_FIELDS)]
    payload = witness.get("initialization_payload")
    if (not isinstance(payload, dict) or payload.get("path") != PAYLOAD_PATH
            or payload.get("bytes") != PAYLOAD_BYTES):
        raise ValueError("EWC_INITIALIZATION_PAYLOAD_DESCRIPTOR")
    if any(not isinstance(p, str) or not re.fullmatch(r"[0-9a-f]{64}", p)
           for p in (*pins, payload.get("sha256"))):
        raise ValueError("EWC_INITIALIZATION_BAD_PIN")
    raw = capture(Path(path.parent, PAYLOAD_PATH), payload["sha256"])
    if payload != payload_descriptor(raw):
        raise ValueError("EWC_INITIALIZATION_PAYLOAD_DESCRIPTOR")
    actual = content_digests(witness.get("tensor_manifest"), raw)
    if any(witness[k] != v for k, v in actual.items()):
        raise ValueError("EWC_INITIALIZATION_CONTENT_DIGEST")
    return witness
