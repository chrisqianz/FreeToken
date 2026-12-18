"""Clamped relu^2 routed experts (Mistral Large 5 latent MoE, mxfp4 banks).

Reference path for the ``crelu2`` MXFP4 kernel: group the routes by expert/slot
id, dequantize the e2m1 + e8m0 banks per group, and run
``sum_k w_k * (clamp(x @ W1^T, 0, limit)^2 @ W2^T)``. The first matmul has no
gate branch, the activation is the square itself, not a gated swiglu. A fused
Triton sibling replaces this loop once the offload path is measured.
"""
from __future__ import annotations

import torch

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_LUTS: dict[torch.device, torch.Tensor] = {}


def _lut(device: torch.device) -> torch.Tensor:
    lut = _LUTS.get(device)
    if lut is None:
        lut = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=device)
        _LUTS[device] = lut
    return lut


def dequant_mxfp4(codes: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """[N, K//2] e2m1 pairs plus [N, K//32] e8m0 bytes -> the [N, K] fp32 matrix."""
    packed = codes.to(torch.int16)
    lo, hi = (packed & 0xF).long(), ((packed >> 4) & 0xF).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(codes.shape[0], -1)
    exp = scales.view(torch.uint8).to(torch.float32) - 127.0
    return vals * torch.exp2(exp).repeat_interleave(32, dim=1)


def routed_experts_crelu2(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    limit: float,
) -> torch.Tensor:
    """Route [T, K] ids (expert ids, or slot ids on the cache path) into the
    [S, ...] banks and return the [T, hidden] bf16 expert output."""
    total, hidden = x.shape
    top_k = topk_ids.shape[1]
    device = x.device
    lut = _lut(device)
    ids = topk_ids.reshape(-1).long()
    weights = topk_weights.reshape(-1).float()
    order = torch.argsort(ids)
    sorted_ids = ids[order]
    rows = torch.arange(total * top_k, device=device)[order] // top_k
    banks = gate_up.shape[0]
    bounds = torch.searchsorted(sorted_ids.cpu(), torch.arange(banks + 1))
    out = torch.zeros(total * top_k, hidden, dtype=torch.float32, device=device)
    for bank in range(banks):
        lo, hi = int(bounds[bank]), int(bounds[bank + 1])
        if hi <= lo:
            continue
        sel = order[lo:hi]
        w1 = dequant_mxfp4(gate_up[bank], gate_up_scale[bank], lut).to(torch.bfloat16)
        h = torch.matmul(x[rows[lo:hi]], w1.t())
        h = torch.clamp(h.float(), 0.0, limit).square_().to(torch.bfloat16)
        w2 = dequant_mxfp4(down[bank], down_scale[bank], lut).to(torch.bfloat16)
        out[sel] = torch.matmul(h, w2.t()).float() * weights[sel, None]
    return out.view(total, top_k, hidden).sum(1).to(x.dtype)


__all__ = ["dequant_mxfp4", "routed_experts_crelu2"]
