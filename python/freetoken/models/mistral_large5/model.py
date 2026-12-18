"""Mistral Large 5 decoder (NemoChonk-Nano-95B-A7B-Preview bring-up).

P0 scope: text-only inference with the checkpoint's own arithmetic. Dense and
MoE linears are plain bf16 ``torch.matmul`` over private fused buffers, the
mxfp4 routed experts dequantize on the fly in family-local banks, and the
lightning indexer / MTP / vision tower are skipped (``weight.py`` filters their
keys). The GDP recurrence runs through the engine fla kernels expanded into
``num_householder`` gated-delta-rule steps per token; the MQA blocks attend
densely through the engine attention backend (the BSA index pool does not pair
with hybrid-linear models yet).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from freetoken.attention.linear import build_fla_metadata
from freetoken.core import get_global_ctx
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen
from freetoken.kernel.fla import chunk_gated_delta_rule, rms_norm_gated
from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule
from freetoken.layers import (
    BaseOP,
    OPList,
    ParallelLMHead,
    RMSNorm,
    VocabParallelEmbedding,
    iter_ops,
)
from freetoken.models.blocks import BaseLLMModel, embed_input_ids

from .config import MistralLarge5Args, load_args


class ParamBag(BaseOP):
    """Named tensor bundle so checkpoint key paths map onto attribute paths."""

    weight: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor

    def __init__(self, **params: torch.Tensor):
        super().__init__()
        for name, tensor in params.items():
            setattr(self, name, tensor)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


class WideReader(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.n = n
        self.read_logit = torch.empty(n, dtype=torch.float32)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(self.read_logit.float())
        return torch.matmul(streams.float(), factors[:, None]).to(streams.dtype)


class WideDiscount(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.retention_logit = torch.empty(n, dtype=torch.float32)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class WideWriter(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.write_logit = torch.empty(n, dtype=torch.float32)
        self.discount = WideDiscount(n)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class WideConnection(BaseOP):
    """Per-stream sigmoid read / write / retention of the wide residual."""

    def __init__(self, n: int, max_forget: float):
        super().__init__()
        self.n = n
        self.max_forget = max_forget
        self.reader = WideReader(n)
        self.writer = WideWriter(n)

    def unpack(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total, _ = streams.shape
        x = self.reader.forward(streams.view(total, self.n, -1))
        return x, streams

    def write(
        self, streams: torch.Tensor, update: torch.Tensor, extra: torch.Tensor | None = None
    ) -> torch.Tensor:
        total, _ = streams.shape
        dim = update.shape[1]
        flat = streams.view(total, self.n, dim)
        retention = 1.0 - self.max_forget * torch.sigmoid(
            -self.writer.discount.retention_logit.float()
        )
        write = 2.0 * torch.sigmoid(self.writer.write_logit.float())
        if extra is not None:
            update = update + extra
        out = (
            flat.float() * retention[None, :, None]
            + update.float()[:, None, :] * write[None, :, None]
        )
        return out.to(streams.dtype).reshape(total, self.n * dim)


class GatedDeltaProduct(BaseOP):
    """Gated DeltaProduct mixer: wqkv|gate GEMM -> depthwise conv -> nh
    householder gated-delta steps per token -> gated RMSNorm -> o_proj."""

    def __init__(self, args: MistralLarge5Args, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.hidden = args.hidden_size
        self.hk = args.linear_num_key_heads
        self.hv = args.linear_num_value_heads
        self.dk = args.linear_key_head_dim
        self.dv = args.linear_value_head_dim
        self.nh = args.linear_num_householder
        self.conv_k = args.linear_conv_kernel_dim
        self.eps = args.linear_norm_eps
        h, hk, hv, dk, dv, nh = self.hidden, args.linear_num_key_heads, args.linear_num_value_heads, args.linear_key_head_dim, args.linear_value_head_dim, args.linear_num_householder
        self.q_dim, self.k_dim, self.v_dim = hk * dk, hk * nh * dk, hv * nh * dv
        self.gate_dim = hv * dv

        self.wq = ParamBag(weight=torch.empty(self.q_dim, h, dtype=torch.bfloat16))
        self.wk = ParamBag(weight=torch.empty(self.k_dim, h, dtype=torch.bfloat16))
        self.wv = ParamBag(weight=torch.empty(self.v_dim, h, dtype=torch.bfloat16))
        self.wo_gate = ParamBag(weight=torch.empty(self.gate_dim, h, dtype=torch.bfloat16))
        self.wo = ParamBag(weight=torch.empty(h, self.gate_dim, dtype=torch.bfloat16))
        self.q_conv1d = ParamBag(weight=torch.empty(self.q_dim, self.conv_k, dtype=torch.bfloat16))
        self.k_conv1d = ParamBag(weight=torch.empty(self.k_dim, self.conv_k, dtype=torch.bfloat16))
        self.v_conv1d = ParamBag(weight=torch.empty(self.v_dim, self.conv_k, dtype=torch.bfloat16))
        self.o_norm = ParamBag(weight=torch.empty(hv * dv, dtype=torch.bfloat16))
        self.w_decay = ParamBag(weight=torch.empty(hv, h, dtype=torch.bfloat16))
        self.w_beta = ParamBag(weight=torch.empty(hv * nh, h, dtype=torch.bfloat16))
        self.decay = ParamBag(
            A_log=torch.empty(hv, dtype=torch.bfloat16),
            dt_bias=torch.empty(hv, dtype=torch.bfloat16),
        )

    def _finalize(self) -> None:
        self._wqkv_gate = torch.cat(
            [self.wq.weight, self.wk.weight, self.wv.weight, self.wo_gate.weight], dim=0
        )
        self._conv_w = torch.cat(
            [self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight], dim=0
        ).unsqueeze(1).contiguous()
        self._decay_beta = torch.cat([self.w_decay.weight, self.w_beta.weight], dim=0)
        self._a_log = self.decay.A_log.float()
        self._dt_bias = self.decay.dt_bias.float()
        self._wo = self.wo.weight

    def forward(self, x: torch.Tensor, pool: Any) -> torch.Tensor:
        batch = get_global_ctx().batch
        total, device = x.shape[0], x.device
        hk, hv, dk, dv, nh = self.hk, self.hv, self.dk, self.dv, self.nh
        if batch.phase == "verify":
            raise NotImplementedError("mistral_large5 GDP does not support spec decode yet")
        fla = batch.fla_metadata
        if fla is None:
            fla = build_fla_metadata(batch, device, pool)
            batch.fla_metadata = fla
        li = pool.local_index(self.layer_id)

        qkvg = torch.matmul(x, self._wqkv_gate.t())
        mixed_full, gate = torch.split(
            qkvg, [self.q_dim + self.k_dim + self.v_dim, self.gate_dim], dim=-1
        )
        if batch.is_prefill:
            mixed = causal_conv1d_varlen(
                mixed_full.transpose(0, 1).contiguous(), self._conv_w, pool.conv_states[li],
                fla.cu_seqlens, fla.cache_indices, fla.has_initial_state,
            ).transpose(0, 1)
        else:
            mixed = causal_conv1d_decode(
                mixed_full, pool.conv_states[li], self._conv_w, fla.cache_indices
            )

        qf, kf, vf = torch.split(mixed, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q = qf.reshape(total, hk, dk)
        k = kf.reshape(total, hk, nh, dk)
        v = vf.reshape(total, hv, nh, dv)
        decay_beta = torch.matmul(x, self._decay_beta.t())
        a_raw, b_raw = torch.split(decay_beta, [hv, hv * nh], dim=-1)
        g = -self._a_log.exp() * F.softplus(a_raw.float() + self._dt_bias)  # [T, hv]
        beta = b_raw.float().sigmoid().reshape(total, hv, nh)  # [T, hv, nh]

        # householder expansion: nh delta-rule steps per token; only the last
        # step of q/k (l2-normed query/key), only the first step of the decay.
        q_e = q.new_zeros(total, hk, nh, dk)
        q_e[:, :, -1] = q
        k_e = k.new_zeros(total, hk, nh, dk)
        k_e[:, :, -1] = k
        g_e = torch.zeros(total, nh, hv, dtype=torch.float32, device=device)
        g_e[:, 0] = g
        b_e = beta.transpose(1, 2).reshape(total * nh, hv)

        if batch.is_prefill:
            if fla.fresh_state_indices is not None:
                pool.recurrent_states[li].index_fill_(0, fla.fresh_state_indices, 0.0)
            o, _, h = chunk_gated_delta_rule(
                q=q_e.reshape(1, total * nh, hk, dk),
                k=k_e.reshape(1, total * nh, hk, dk),
                v=v.reshape(1, total * nh, hv, dv),
                g=g_e.reshape(1, total * nh, hv),
                beta=b_e.reshape(1, total * nh, hv),
                scale=dk**-0.5,
                initial_state=pool.recurrent_states[li],
                initial_state_indices=fla.cache_indices.to(torch.int32),
                cu_seqlens=fla.cu_seqlens.to(torch.int64) * nh,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            core = o[0].reshape(total, nh, hv, dv)[:, -1]
            if fla.track_dst is not None:
                rec = pool.recurrent_states[li]
                rec.index_copy_(0, fla.track_dst, h[0, fla.track_h_row].to(rec.dtype))
                conv_win = mixed_full[fla.track_conv_src].transpose(-1, -2).contiguous()
                pool.conv_states[li].index_copy_(
                    0, fla.track_dst, conv_win.to(pool.conv_states[li].dtype)
                )
        else:
            core = fused_recurrent_gated_delta_rule(
                q=q_e.reshape(1, total * nh, hk, dk),
                k=k_e.reshape(1, total * nh, hk, dk),
                v=v.reshape(1, total * nh, hv, dv),
                g=g_e.reshape(1, total * nh, hv),
                beta=b_e.reshape(1, total * nh, hv),
                scale=dk**-0.5,
                initial_state=pool.recurrent_states[li],
                inplace_final_state=True,
                cu_seqlens=fla.cu_seqlens.to(torch.int64) * nh,
                ssm_state_indices=fla.cache_indices.view(-1, 1),
                use_qk_l2norm_in_kernel=True,
            )[0].reshape(total, nh, hv, dv)[:, -1]

        core = core.reshape(total, hv * dv)
        gated = rms_norm_gated(
            x=core, weight=self.o_norm.weight, bias=None, z=gate,
            eps=self.eps, group_size=dv, norm_before_gate=False,
            is_rms_norm=True, activation="silu",
        )
        return torch.matmul(gated, self._wo.t())


class SparseMQA(BaseOP):
    """NoPE multi-query attention for the ``*`` blocks (indexer skipped in P0)."""

    def __init__(self, args: MistralLarge5Args, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.hidden = args.hidden_size
        self.n_heads = args.num_heads
        self.head_dim = args.head_dim
        self.n_kv = args.num_kv_heads
        h, d, nq, nkv = self.hidden, args.head_dim, args.num_heads, args.num_kv_heads
        self.wq = ParamBag(weight=torch.empty(nq * d, h, dtype=torch.bfloat16))
        self.wk = ParamBag(weight=torch.empty(nkv * d, h, dtype=torch.bfloat16))
        self.wv = ParamBag(weight=torch.empty(nkv * d, h, dtype=torch.bfloat16))
        self.wo = ParamBag(weight=torch.empty(h, nq * d, dtype=torch.bfloat16))

    def _finalize(self) -> None:
        self._wqkv = torch.cat([self.wq.weight, self.wk.weight, self.wv.weight], dim=0)
        self._wo = self.wo.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        total = x.shape[0]
        qkv = torch.matmul(x, self._wqkv.t())
        q, k, v = torch.split(
            qkv,
            [self.n_heads * self.head_dim, self.n_kv * self.head_dim, self.n_kv * self.head_dim],
            dim=-1,
        )
        q = q.reshape(total, self.n_heads, self.head_dim)
        k = k.reshape(total, self.n_kv, self.head_dim)
        v = v.reshape(total, self.n_kv, self.head_dim)
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        return torch.matmul(o.reshape(total, -1), self._wo.t())


class ClampedReLU2FeedForward(BaseOP):
    def __init__(self, hidden: int, inter: int, clamp: float):
        super().__init__()
        self.clamp = clamp
        self.w1 = ParamBag(weight=torch.empty(inter, hidden, dtype=torch.bfloat16))
        self.w2 = ParamBag(weight=torch.empty(hidden, inter, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.matmul(x, self.w1.weight.t())
        h = torch.clamp(h.float(), 0.0, self.clamp).square_().to(x.dtype)
        return torch.matmul(h, self.w2.weight.t())


class _PackedExpertProj(BaseOP):
    def __init__(self, out: int, in_features: int):
        super().__init__()
        self._in = in_features
        self.weight = torch.empty(out, in_features // 2, dtype=torch.uint8)
        self.weight_scale = torch.empty(out, in_features // 32, dtype=torch.uint8)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class _PackedExpert(BaseOP):
    def __init__(self, inter: int, latent: int):
        super().__init__()
        self.w1 = _PackedExpertProj(inter, latent)
        self.w2 = _PackedExpertProj(latent, inter)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class LatentMoE(BaseOP):
    """Latent MoE: sigmoid routing over the mxfp4 routed experts behind a latent
    bottleneck. P0 dequantizes the touched experts per call (correctness-first);
    engine expert-bank kernels take over in P1."""

    def __init__(self, args: MistralLarge5Args):
        super().__init__()
        h = args.hidden_size
        self.hidden = h
        self.top_k = args.num_experts_per_tok
        self.n_experts = args.num_experts
        self.routed_scale = args.routed_scale
        self.clamp = args.activation_tanh_clamp_scale
        self.latent = args.expert_latent_size
        self.inter = args.moe_intermediate_size
        self.gate = ParamBag(weight=torch.empty(self.n_experts, h, dtype=torch.bfloat16))
        self.router_biases = torch.empty(self.n_experts, dtype=torch.float32)
        self.routed_expert_down_proj = ParamBag(
            weight=torch.empty(self.latent, h, dtype=torch.bfloat16)
        )
        self.routed_expert_norm = RMSNorm(self.latent, eps=1e-5)
        self.routed_expert_up_proj = ParamBag(
            weight=torch.empty(h, self.latent, dtype=torch.bfloat16)
        )
        self.shared_experts = ClampedReLU2FeedForward(h, self.inter, self.clamp)
        self.experts = OPList(
            [_PackedExpert(self.inter, self.latent) for _ in range(self.n_experts)]
        )
        self._lut: torch.Tensor | None = None

    def _finalize(self) -> None:
        self._lut = torch.tensor(_E2M1 + [-v for v in _E2M1], dtype=torch.float32,
                                 device=self.gate.weight.device)

    def _dequant(self, proj: _PackedExpertProj) -> torch.Tensor:
        lut = self._lut
        assert lut is not None, "LatentMoE._finalize has not run"
        packed = proj.weight.to(torch.int16)
        lo, hi = (packed & 0xF).long(), ((packed >> 4) & 0xF).long()
        vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(
            proj.weight.shape[0], proj._in
        )
        scales = torch.exp2(proj.weight_scale.to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
        return (vals * scales).to(torch.bfloat16)

    def forward(
        self, ffn_input: torch.Tensor, router_input: torch.Tensor, down_input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = ffn_input.device
        total = ffn_input.shape[0]
        logits = torch.matmul(router_input.float(), self.gate.weight.t().float())
        probs = torch.sigmoid(logits + self.router_biases)
        weights, ids = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True) * self.routed_scale

        down = torch.matmul(down_input, self.routed_expert_down_proj.weight.t())
        flat_ids = ids.reshape(-1)
        flat_w = weights.reshape(-1)
        tokens = torch.arange(total, device=device).repeat_interleave(self.top_k)
        order = torch.argsort(flat_ids)
        sorted_ids = flat_ids[order]
        sorted_tokens = tokens[order]
        boundaries = torch.searchsorted(
            sorted_ids, torch.arange(self.n_experts + 1, device=device)
        )
        out = torch.zeros(total, self.latent, dtype=torch.float32, device=device)
        for expert_id in range(self.n_experts):
            lo, hi = int(boundaries[expert_id]), int(boundaries[expert_id + 1])
            if hi <= lo:
                continue
            expert = self.experts.op_list[expert_id]
            tok = sorted_tokens[lo:hi]
            w = flat_w[order[lo:hi]][:, None]
            h = torch.matmul(down[tok], self._dequant(expert.w1).t())
            h = torch.clamp(h.float(), 0.0, self.clamp).square_().to(torch.bfloat16)
            y = torch.matmul(h, self._dequant(expert.w2).t())
            out.index_add_(0, tok, y.float() * w)
        routed = self.routed_expert_norm.forward(out.to(torch.bfloat16))
        routed = torch.matmul(routed, self.routed_expert_up_proj.weight.t())
        return routed, self.shared_experts.forward(ffn_input)


class DecoderLayer(BaseOP):
    def __init__(self, args: MistralLarge5Args, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        n = args.num_residual_streams
        mixer = args.block_mixers[layer_id]
        ffn = args.block_ffns[layer_id]
        h = args.hidden_size
        self.attention_norm = RMSNorm(h, eps=args.norm_eps)
        self.attention_connection = WideConnection(n, args.wide_residual_max_forget)
        if mixer == "linear_attention":
            self.attention = GatedDeltaProduct(args, layer_id)
            self._uses_linear_pool = True
        else:
            self.attention = SparseMQA(args, layer_id)
            self._uses_linear_pool = False
        self.mlp: BaseOP | None = None
        self.ffn_norm: RMSNorm | None = None
        self.ffn_connection: WideConnection | None = None
        self.shortcut_norm: RMSNorm | None = None
        if ffn == "moe":
            self.mlp = LatentMoE(args)
            self.ffn_norm = RMSNorm(h, eps=args.norm_eps)
            self.ffn_connection = WideConnection(n, args.wide_residual_max_forget)
            self.shortcut_norm = RMSNorm(h, eps=args.norm_eps)
        elif ffn == "dense":
            self.mlp = ClampedReLU2FeedForward(
                h, args.intermediate_size, args.activation_tanh_clamp_scale
            )
            self.ffn_norm = RMSNorm(h, eps=args.norm_eps)
            self.ffn_connection = WideConnection(n, args.wide_residual_max_forget)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        x, streams = self.attention_connection.unpack(streams)
        normed = self.attention_norm.forward(x)
        if isinstance(self.attention, GatedDeltaProduct):
            mixer_out = self.attention.forward(normed, get_global_ctx().linear_state_pool)
        else:
            mixer_out = self.attention.forward(normed)
        streams = self.attention_connection.write(streams, mixer_out)
        if self.mlp is None or self.ffn_norm is None or self.ffn_connection is None:
            return streams
        ffn_x, streams_r = self.ffn_connection.unpack(streams)
        ffn_in = self.ffn_norm.forward(ffn_x)
        if self.shortcut_norm is not None:
            down_input = self.shortcut_norm.forward(ffn_x)
            routed, shared = self.mlp.forward(ffn_in, ffn_in, down_input)
            return self.ffn_connection.write(streams_r, routed, shared)
        return self.ffn_connection.write(streams_r, self.mlp.forward(ffn_in))


class MistralLarge5Model(BaseOP):
    def __init__(self, args: MistralLarge5Args):
        super().__init__()
        self.n = args.num_residual_streams
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=args.vocab_size, embedding_dim=args.hidden_size
        )
        self.layers = OPList([DecoderLayer(args, i) for i in range(args.num_layers)])
        self.norm = RMSNorm(args.hidden_size, eps=args.norm_eps)
        self.wide_residual_readout = WideReader(args.num_residual_streams)

    def forward(self, input_ids: torch.Tensor, batch: Any) -> torch.Tensor:
        x = embed_input_ids(self.embed_tokens, input_ids, batch)
        streams = x.repeat(1, self.n)
        for layer in self.layers.op_list:
            streams = layer.forward(streams)
        total = streams.shape[0]
        x = self.wide_residual_readout.forward(streams.view(total, self.n, -1))
        return self.norm.forward(x)


class MistralLarge5ForConditionalGeneration(BaseLLMModel):
    def __init__(self, config):
        hf_config = config.hf_config
        args = load_args(hf_config)
        self.config = config
        self.args = args
        self.model = MistralLarge5Model(args)
        self.lm_head = ParallelLMHead(
            num_embeddings=args.vocab_size,
            embedding_dim=args.hidden_size,
            tie_word_embeddings=False,
        )
        super().__init__()

    def load_state_dict(self, state_dict, **kwargs):  # type: ignore[override]
        result = super().load_state_dict(state_dict, **kwargs)
        for module in iter_ops(self):
            finalize = getattr(module, "_finalize", None)
            if finalize is not None:
                finalize()
        return result

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        logits = self.lm_head.forward(
            self.model.forward(batch.input_ids, batch), export_hidden=False
        )
        if self.args.unemb_logits_in_fp32:
            logits = logits.float()
        return logits


__all__ = [
    "GatedDeltaProduct",
    "LatentMoE",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5Model",
    "SparseMQA",
    "WideConnection",
]
