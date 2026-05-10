from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiffusionConfig:
    vocab_size: int
    max_seq_len: int = 4096
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    ff_mult: int = 4
    dropout: float = 0.05
    time_embed_dim: int = 256
    rope_base: float = 10000.0

    frontend_type: str = "block_word"
    block_size: int = 16
    local_radius: int = 8
    global_stride: int = 16
    global_sinks: int = 4
    local_neighbor_radius_blocks: int = 1
    use_xsa: bool = True
    xsa_eps: float = 1e-6
    use_attention_residuals: bool = True

    def __post_init__(self) -> None:
        if self.frontend_type != "block_word":
            raise ValueError("This model supports only frontend_type='block_word'")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.max_seq_len % self.block_size != 0:
            raise ValueError("max_seq_len must be divisible by block_size")
        if self.local_neighbor_radius_blocks < 0:
            raise ValueError("local_neighbor_radius_blocks must be >= 0")
        if self.global_sinks < 0:
            raise ValueError("global_sinks must be >= 0")
        if self.local_radius < 0:
            raise ValueError("local_radius must be >= 0")
        if self.local_radius > self.block_size:
            raise ValueError("local_radius must be <= block_size for block halo attention")

    @classmethod
    def from_dict(cls, payload: dict) -> "DiffusionConfig":
        valid = {field.name for field in fields(cls)}
        data = dict(payload)
        data.setdefault("frontend_type", "block_word")
        data.setdefault("global_sinks", 4)
        data.setdefault("use_xsa", True)
        data.setdefault("xsa_eps", 1e-6)
        data.setdefault("use_attention_residuals", True)
        if "local_neighbor_radius_blocks" not in data:
            data["local_neighbor_radius_blocks"] = 0
        return cls(**{k: v for k, v in data.items() if k in valid})

    @property
    def seq_len(self) -> int:
        return self.max_seq_len

    @property
    def frontend_patch_size(self) -> int:
        return self.block_size

    @property
    def xsa_mode(self) -> str:
        return "block_global" if self.use_xsa else "off"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w1(x)) * self.w2(x)
        return self.dropout(self.out(x))


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(1, half - 1)
        )
        x = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        if emb.size(-1) < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.size(-1)))
        return self.proj(emb)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(self, seqlen: int, device: torch.device, dtype: torch.dtype):
        positions = torch.arange(seqlen, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq)
        return freqs.cos().to(dtype=dtype), freqs.sin().to(dtype=dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = torch.repeat_interleave(cos, repeats=2, dim=-1).unsqueeze(0).unsqueeze(0)
    sin = torch.repeat_interleave(sin, repeats=2, dim=-1).unsqueeze(0).unsqueeze(0)
    return x * cos + rotate_half(x) * sin


class GlobalSparseMask(nn.Module):
    """Fixed mask over block summaries: local band, sinks, landmarks, dilated hops."""

    def __init__(self, max_seq_len: int, local_radius: int, global_stride: int, global_sinks: int):
        super().__init__()
        idx = torch.arange(max_seq_len)
        dist = (idx[:, None] - idx[None, :]).abs()
        stride = max(1, int(global_stride))

        keep = dist <= int(local_radius)
        keep |= idx[None, :] < int(global_sinks)
        keep |= (idx[None, :] % stride) == 0
        keep |= idx[:, None].eq(idx[None, :])

        hop = stride
        while hop < max_seq_len:
            keep |= dist == hop
            hop *= 2

        self.register_buffer("mask", keep, persistent=False)

    def get(self, seqlen: int) -> torch.Tensor:
        return self.mask[:seqlen, :seqlen]


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        dropout: float,
        rope_base: float,
        use_xsa: bool = False,
        xsa_eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.use_xsa = use_xsa
        self.xsa_eps = xsa_eps

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, base=rope_base)

    def forward(self, x: torch.Tensor, keep_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = self.rope.get_cos_sin(seqlen, device=x.device, dtype=q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        if keep_mask is not None:
            if keep_mask.ndim == 2:
                keep_mask = keep_mask.unsqueeze(0).unsqueeze(0)
            elif keep_mask.ndim == 3:
                keep_mask = keep_mask.unsqueeze(1)
            elif keep_mask.ndim != 4:
                raise ValueError("keep_mask must be [T,T], [B,T,T], or [B,H,T,T]")
            neg_large = torch.finfo(scores.dtype).min / 2
            scores = scores.masked_fill(~keep_mask.to(device=scores.device), neg_large)

        scores = scores - scores.amax(dim=-1, keepdim=True)
        attn = self.dropout(F.softmax(scores, dim=-1))
        vf = v.float()
        out = torch.matmul(attn, vf)

        if self.use_xsa:
            value_norm = (vf * vf).sum(dim=-1, keepdim=True).clamp_min(self.xsa_eps)
            projection = (out * vf).sum(dim=-1, keepdim=True) / value_norm
            out = out - projection * vf

        out = out.to(dtype=x.dtype).transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.out(out)


class AttentionResidual(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.query = nn.Parameter(torch.empty(dim))
        self.out = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.1))
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.query, mean=0.0, std=0.01)
        nn.init.zeros_(self.out.weight)

    def forward(self, x: torch.Tensor, prev_states: list[torch.Tensor]) -> torch.Tensor:
        if not prev_states:
            return x
        stacked = torch.stack(prev_states, dim=2)
        keys = self.norm(stacked)
        logits = torch.einsum("d,btld->btl", self.query, keys) / math.sqrt(keys.size(-1))
        weights = self.dropout(F.softmax(logits, dim=-1))
        mixed = torch.einsum("btl,btld->btd", weights, stacked)
        return x + torch.tanh(self.gate).to(dtype=x.dtype) * self.out(mixed)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        config: DiffusionConfig,
        sparse_seq_len: int | None = None,
        use_xsa: bool = False,
    ):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = MultiHeadSelfAttention(
            config.d_model,
            config.n_heads,
            config.dropout,
            rope_base=config.rope_base,
            use_xsa=use_xsa,
            xsa_eps=config.xsa_eps,
        )
        self.norm2 = RMSNorm(config.d_model)
        self.ff = SwiGLUFFN(config.d_model, config.d_model * config.ff_mult, config.dropout)
        self.attn_res = AttentionResidual(config.d_model, config.dropout) if config.use_attention_residuals else None
        self.sparse_mask = None
        if sparse_seq_len is not None:
            self.sparse_mask = GlobalSparseMask(
                max_seq_len=sparse_seq_len,
                local_radius=config.local_radius,
                global_stride=config.global_stride,
                global_sinks=config.global_sinks,
            )

    def forward(
        self,
        x: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
        prev_states: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.attn_res is not None and prev_states is not None:
            x = self.attn_res(x, prev_states)
        if keep_mask is None and self.sparse_mask is not None:
            keep_mask = self.sparse_mask.get(x.size(1)).to(x.device)
        x = x + self.attn(self.norm1(x), keep_mask=keep_mask)
        x = x + self.ff(self.norm2(x))
        return x


class AttentiveBlockPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.query = nn.Parameter(torch.empty(dim))
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.query, mean=0.0, std=0.02)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        keys = self.norm(z)
        logits = torch.einsum("d,bnpd->bnp", self.query, keys) / math.sqrt(keys.size(-1))
        weights = F.softmax(logits, dim=-1)
        pooled = torch.einsum("bnp,bnpd->bnd", weights, z)
        return self.proj(pooled)


def build_block_halo_context(z: torch.Tensor, neighbor_blocks: int, halo_chars: int) -> tuple[torch.Tensor, int]:
    """Add token halos plus masked-away side summaries around the center block."""
    if neighbor_blocks <= 0 or halo_chars <= 0:
        return z, 0

    _, n_blocks, block_size, _ = z.shape
    halo_chars = min(halo_chars, block_size)
    side_width = block_size - halo_chars
    z_pad = F.pad(z, pad=(0, 0, 0, 0, neighbor_blocks, neighbor_blocks))

    pieces: list[torch.Tensor] = []
    left_width = 0
    for offset in range(-neighbor_blocks, 0):
        start = offset + neighbor_blocks
        if side_width > 0:
            left_side = z_pad[:, start : start + n_blocks, :side_width].mean(dim=2, keepdim=True)
            pieces.append(left_side)
            left_width += 1
        pieces.append(z_pad[:, start : start + n_blocks, block_size - halo_chars : block_size])
        left_width += halo_chars

    token_start = left_width
    pieces.append(z)

    for offset in range(1, neighbor_blocks + 1):
        start = offset + neighbor_blocks
        pieces.append(z_pad[:, start : start + n_blocks, :halo_chars])
        if side_width > 0:
            right_side = z_pad[:, start : start + n_blocks, halo_chars:block_size].mean(dim=2, keepdim=True)
            pieces.append(right_side)

    return torch.cat(pieces, dim=2), token_start


def build_block_halo_mask(
    n_blocks: int,
    block_size: int,
    neighbor_blocks: int,
    halo_chars: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Mask fake halo tokens at the sequence edges."""
    if neighbor_blocks <= 0 or halo_chars <= 0:
        return None

    halo_chars = min(halo_chars, block_size)
    side_width = block_size - halo_chars
    block_idx = torch.arange(n_blocks, device=device)
    valid_parts: list[torch.Tensor] = []

    for offset in range(-neighbor_blocks, 0):
        nb = block_idx + offset
        valid_neighbor = ((nb >= 0) & (nb < n_blocks))[:, None]
        if side_width > 0:
            valid_parts.append(valid_neighbor)
        valid_parts.append(valid_neighbor.expand(n_blocks, halo_chars))

    valid_parts.append(torch.ones(n_blocks, block_size, dtype=torch.bool, device=device))

    for offset in range(1, neighbor_blocks + 1):
        nb = block_idx + offset
        valid_neighbor = ((nb >= 0) & (nb < n_blocks))[:, None]
        valid_parts.append(valid_neighbor.expand(n_blocks, halo_chars))
        if side_width > 0:
            valid_parts.append(valid_neighbor)

    valid_keys = torch.cat(valid_parts, dim=1)
    local_len = valid_keys.size(1)
    return valid_keys[:, None, :].expand(n_blocks, local_len, local_len)


class CleanBlockWordDiffusion(nn.Module):
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        self.n_blocks = config.max_seq_len // config.block_size

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.time_emb = SinusoidalTimeEmbedding(config.time_embed_dim)
        self.time_proj = nn.Linear(config.time_embed_dim, config.d_model, bias=False)

        self.local_blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.pools = nn.ModuleList([AttentiveBlockPool(config.d_model) for _ in range(config.n_layers)])
        self.global_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config,
                    sparse_seq_len=self.n_blocks,
                    use_xsa=config.use_xsa,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.global_norms = nn.ModuleList([RMSNorm(config.d_model) for _ in range(config.n_layers)])
        self.global_projs = nn.ModuleList(
            [nn.Linear(config.d_model, config.d_model, bias=False) for _ in range(config.n_layers)]
        )

        self.final_local = TransformerBlock(config)
        self.final_norm = RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.token_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, AttentionResidual):
                nn.init.zeros_(module.out.weight)

    def _run_local(self, z: torch.Tensor, block: TransformerBlock, edge_mask: torch.Tensor | None) -> torch.Tensor:
        bsz, n_blocks, block_size, dim = z.shape
        neighbor_blocks = self.config.local_neighbor_radius_blocks
        halo_chars = self.config.local_radius

        if neighbor_blocks <= 0 or halo_chars <= 0:
            z_ctx = z.reshape(bsz * n_blocks, block_size, dim)
            return block(z_ctx).reshape(bsz, n_blocks, block_size, dim)

        z_ctx, token_start = build_block_halo_context(z, neighbor_blocks, halo_chars)
        halo_chars = min(halo_chars, block_size)
        side_width = block_size - halo_chars
        local_len = block_size + 2 * neighbor_blocks * halo_chars
        if side_width > 0:
            local_len += 2 * neighbor_blocks
        z_ctx = z_ctx.reshape(bsz * n_blocks, local_len, dim)
        keep_mask = edge_mask.repeat(bsz, 1, 1) if edge_mask is not None else None
        z_ctx = block(z_ctx, keep_mask=keep_mask)
        z_ctx = z_ctx[:, token_start : token_start + block_size]
        return z_ctx.reshape(bsz, n_blocks, block_size, dim)

    def forward(self, input_ids: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        if seqlen != self.config.max_seq_len:
            raise ValueError(f"Expected seq_len={self.config.max_seq_len}, got {seqlen}")

        x = self.token_emb(input_ids)
        x = x + self.time_proj(self.time_emb(t)).unsqueeze(1)
        z = x.view(bsz, self.n_blocks, self.config.block_size, self.config.d_model)

        edge_mask = build_block_halo_mask(
            n_blocks=self.n_blocks,
            block_size=self.config.block_size,
            neighbor_blocks=self.config.local_neighbor_radius_blocks,
            halo_chars=self.config.local_radius,
            device=x.device,
        )

        global_history: list[torch.Tensor] = []
        for local_block, pool, global_block, global_norm, global_proj in zip(
            self.local_blocks,
            self.pools,
            self.global_blocks,
            self.global_norms,
            self.global_projs,
        ):
            z_local = self._run_local(z, local_block, edge_mask)
            g = pool(z_local)
            g = global_block(g, prev_states=global_history)
            global_history.append(g)
            z = z_local + global_proj(global_norm(g)).unsqueeze(2)

        z = self._run_local(z, self.final_local, edge_mask)
        z = z.reshape(bsz, seqlen, self.config.d_model)
        z = self.final_norm(z)
        return self.head(z)


class DiffusionTransformer(nn.Module):
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        self.model = CleanBlockWordDiffusion(config)

    def forward(self, input_ids: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, t)


def remap_block_word_checkpoint_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state:
        return {}
    keys = list(state.keys())
    if any(key.startswith("model.") for key in keys):
        return dict(state)
    return {f"model.{key}": value for key, value in state.items()}
