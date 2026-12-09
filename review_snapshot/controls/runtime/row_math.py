"""Single-row FP32 scoring primitive shared by generation and replay."""
import torch


def row_log_softmax(logits):
    if not isinstance(logits, torch.Tensor) or logits.ndim not in (1, 2):
        raise ValueError("R3_LOGIT_ROW_SHAPE")
    values = logits.float()
    if values.ndim == 1:
        return values.log_softmax(-1)
    return torch.stack([row.log_softmax(-1) for row in values], dim=0)


def selected_logprobs(logits, token_ids):
    rows = row_log_softmax(logits)
    if rows.ndim != 2 or rows.shape[0] != len(token_ids):
        raise ValueError("R3_TOKEN_ROW_COUNT")
    indices = torch.as_tensor(token_ids, device=rows.device, dtype=torch.long)
    return rows[torch.arange(len(token_ids), device=rows.device), indices]
