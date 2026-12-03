"""High-Throughput Encoder-Decoder Autoregressive Event Transformer (Cadence / v7-Turbo).

Architecture & Hardware Optimizations:
  1. Pure-Audio Fine Stem + Bidirectional Full-Song Audio Encoder (Pre-RMSNorm, Half-Split RoPE,
     QK-Norm, SwiGLU, LayerScale):
       - Audio-only (independent of diff/quality) -> enables Multi-Difficulty Shared Song Encoding
         (encode 1 song ONCE, decode 2..6 difficulties in parallel: ~2.6x less encoder compute,
         VRAM, disk I/O, and PCIe traffic) AND 2x faster CFG inference!
  2. Packed 1D Zero-Padding Event Decoder (`FlexAttention` + `ARDecoderSelfBlock` /
     `ARDecoderCrossBlock` split classes):
       - Packs multiple charts & songs back-to-back (~99% real token efficiency, zero padding!)
         with exact per-chart local 0-based RoPE and block-diagonal FlexAttention masks.
       - Separate immutable Self vs Cross block classes guarantee 0 TorchDynamo recompiles.
       - Interleaved Cross-Attention (`cross_every=2` default) + direct millisecond `H_fine[slot_pos]`
         audio injection on every event token.
  3. Fast Batched KV-Cached Generation (`generate_ar_batch` + single-song `generate_ar`):
       - Generates all validation songs in parallel with 1x shared-encoder CFG and exact 4-bit
         `active_holds` grammar masking (0% illegal LNs).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

from model.ar_tokenizer import (
    ACTION_BASE,
    ACTION_GRAMMAR_LUT,
    ACTION_NOOP,
    AR_MIRROR_LUT,
    AR_VOCAB_SIZE,
    BOS_ID,
    EOS_ID,
    MAX_DELTA,
    PAD_ID,
    TIME_BASE,
    TIME_SKIP_96,
    next_hold_mask,
)
from model.hourglass_dit import SinusoidalScalarEmbed, precompute_rope


@dataclass
class CadenceConfig:
    arch: str = "cadence"
    audio_dim: int = 790            # 768 muscriptor + 16 48kHz onset + 6 macro energy/novelty
    vocab_size: int = AR_VOCAB_SIZE # 357
    d_fine: int = 256
    d_model: int = 512
    n_enc_layers: int = 6
    n_dec_layers: int = 10
    n_conv_layers: int = 2          # 1 or 2 PureConvNeXt1D fine-stem blocks
    n_heads: int = 8
    d_ff: int = 1536
    cross_every: int = 2            # 1 = every dec layer, 2 = interleaved every 2nd dec layer
    use_unet_skips: bool = True     # 0-FLOP Modded-NanoGPT U-Net skip connections across decoder halves
    use_value_residual: bool = False # 0-FLOP ResFormer/Modded-NanoGPT layer-0 value residual into deeper decoder layers
    use_cross_rope: bool = False    # v7.1: Audio-time-aligned RoPE in cross-attention (dec slot//6 vs enc patch)
    use_lookahead_audio: bool = False # v7.1: Direct [+6,+12,+24,+48] future fine-audio lookahead at dec input
    use_layer_film: bool = False    # v7.1: Per-layer shared AdaLN/FiLM in ALL decoder blocks + monotonic diff features
    dec_tok_drop_max: float = 0.0   # v7.1+: Per-chart random token-embedding dropout U(0, max) to prevent prefix shortcut
    diff_only: bool = False         # v8: Condition ONLY on difficulty (removes quality_tier, source_game, year_norm!)
    self_window: int = 0            # v8: Sliding-window causal self-attn (e.g. 128 tokens = 64 events -> kills pattern loops!)
    cross_window: int = 0           # v8: Local audio cross-attn half-window in patches (e.g. 96 patches = +-24 beats)
    use_audio_cfg: bool = False     # v8: Learned null audio branch for Audio-CFG (cancels blind causal pattern loops!)
    audio_drop_prob: float = 0.0    # v8: Per-chart probability of dropping audio during training (for Audio-CFG)
    action_corrupt_prob: float = 0.0 # v8: Random prefix action corruption probability during training (exposure-bias immunity)
    patch_size: int = 6             # 24 slots/beat -> 4 audio tokens/beat
    slots_per_beat: int = 24
    dropout: float = 0.05           # light residual dropout (attn dropout=0 for FlashAttn speed)
    audio_dropout: float = 0.08
    drop_path: float = 0.0
    num_source_games: int = 2       # 0=Quaver, 1=osu!mania (unused when diff_only=True)
    num_quality_tiers: int = 4      # 0=Q0 .. 3=Q3 (unused when diff_only=True)
    max_enc_len: int = 4096         # up to 1,024 beats
    max_dec_len: int = 8192         # up to 4,096 events = 8,192 [TIME, ACTION] tokens
    use_checkpoint: bool = False
    checkpoint_every: int = 0


def apply_rope_fast(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split RoPE (contiguous halves -> zero stride-2 gather/stack, fuses cleanly in Triton)."""
    # x: [B, H, N, D], cos/sin: [1, 1, N, D/2] or [B, 1, N, D/2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class PureConvNeXt1DBlock(nn.Module):
    """Pure-audio 1D ConvNeXt block with LayerScale (zero AdaLN overhead)."""

    def __init__(self, dim: int, kernel_size: int = 7, mult: int = 2):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.ls = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (x.shape[-1],))
        h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.silu(self.pw1(h)))
        return x + self.ls.to(x.dtype) * h


class ARCondNet(nn.Module):
    """Global chart conditioning.

    When `diff_only=True` (v8): conditions strictly on difficulty ONLY (zero style/quality/year dials!).
    When `diff_only=False` (v7.x compat): conditions on (diff, quality_tier, source_game, year).
    """

    def __init__(self, cfg: CadenceConfig):
        super().__init__()
        self.use_layer_film = bool(getattr(cfg, "use_layer_film", False))
        self.diff_only = bool(getattr(cfg, "diff_only", False))
        self.diff_sin = SinusoidalScalarEmbed(64, max_period=50.0)
        if self.diff_only:
            self.quality_emb = None
            self.source_emb = None
            self.year_proj = None
            cond_in = 64 + (3 if self.use_layer_film else 0)
        else:
            self.quality_emb = nn.Embedding(cfg.num_quality_tiers, 32)
            self.source_emb = nn.Embedding(cfg.num_source_games, 16)
            self.year_proj = nn.Linear(1, 16)
            cond_in = 64 + (3 if self.use_layer_film else 0) + 32 + 16 + 16

        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.null_cond = nn.Parameter(torch.zeros(cfg.d_model))
        self.mid_proj = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.out_film = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_model, 2 * cfg.d_model))
        if self.use_layer_film:
            self.shared_film = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_model, 4 * cfg.d_model))
            nn.init.zeros_(self.shared_film[-1].weight)
            nn.init.zeros_(self.shared_film[-1].bias)
        else:
            self.shared_film = None

        nn.init.normal_(self.null_cond, std=0.02)
        nn.init.zeros_(self.mid_proj[-1].weight)
        nn.init.zeros_(self.mid_proj[-1].bias)
        nn.init.zeros_(self.out_film[-1].weight)
        nn.init.zeros_(self.out_film[-1].bias)

    def forward(
        self,
        diff: torch.Tensor,            # [K]
        quality_tier: torch.Tensor | None = None,
        source_game: torch.Tensor | None = None,
        year_norm: torch.Tensor | None = None,
        cond_drop_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        diff_n = diff.float() / 30.0
        parts = [self.diff_sin(diff_n)]
        if self.use_layer_film:
            diff_mono = torch.stack(
                [diff_n, diff_n * diff_n, torch.log1p(diff.float().clamp(min=0.0)) / 3.5],
                dim=-1,
            )
            parts.append(diff_mono)
        if not self.diff_only:
            assert self.quality_emb is not None and self.source_emb is not None and self.year_proj is not None
            qt = quality_tier if quality_tier is not None else torch.full_like(diff, 3, dtype=torch.long)
            sg = source_game if source_game is not None else torch.zeros_like(diff, dtype=torch.long)
            yn = year_norm if year_norm is not None else torch.full_like(diff, 0.85, dtype=torch.float32)
            parts.extend([
                self.quality_emb(qt.clamp(0, self.quality_emb.num_embeddings - 1)),
                self.source_emb(sg.clamp(0, self.source_emb.num_embeddings - 1)),
                self.year_proj(yn.float().unsqueeze(-1)),
            ])
        c = self.cond_mlp(torch.cat(parts, dim=-1))
        if cond_drop_mask is not None:
            c = torch.where(cond_drop_mask.unsqueeze(-1), self.null_cond.unsqueeze(0), c)
        c_mod = self.shared_film(c) if self.shared_film is not None else None
        return c, self.mid_proj(c), self.out_film(c), c_mod


class AREncoderBlock(nn.Module):
    """Pure-audio Bidirectional Encoder block (Pre-RMSNorm, Half-Split RoPE, QK-Norm, SwiGLU)."""

    def __init__(self, dim: int, n_heads: int, d_ff: int, dropout: float = 0.05):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.w_gate_up = nn.Linear(dim, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, dim, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ls1 = nn.Parameter(torch.full((dim,), 0.1))
        self.ls2 = nn.Parameter(torch.full((dim,), 0.1))

    def forward(
        self,
        x: torch.Tensor,      # [1, N_pack, D]
        cos: torch.Tensor,    # [1, 1, N_pack, hd/2]
        sin: torch.Tensor,    # [1, 1, N_pack, hd/2]
        enc_bm: BlockMask,
    ) -> torch.Tensor:
        B, N, D = x.shape
        h = F.rms_norm(x, (D,))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_fast(F.rms_norm(q, (self.head_dim,), self.q_norm_w.to(q.dtype)), cos, sin)
        k = apply_rope_fast(F.rms_norm(k, (self.head_dim,), self.k_norm_w.to(k.dtype)), cos, sin)
        out = flex_attention(q, k, v, block_mask=enc_bm)
        x = x + self.ls1.to(x.dtype) * self.resid_drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, N, D)))

        h = F.rms_norm(x, (D,))
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        x = x + self.ls2.to(x.dtype) * self.resid_drop(self.w_down(F.silu(g) * u))
        return x

    def forward_padded(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        h = F.rms_norm(x, (D,))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_fast(F.rms_norm(q, (self.head_dim,), self.q_norm_w.to(q.dtype)), cos, sin)
        k = apply_rope_fast(F.rms_norm(k, (self.head_dim,), self.k_norm_w.to(k.dtype)), cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        x = x + self.ls1.to(x.dtype) * self.resid_drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, N, D)))

        h = F.rms_norm(x, (D,))
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        x = x + self.ls2.to(x.dtype) * self.resid_drop(self.w_down(F.silu(g) * u))
        return x


class ARDecoderSelfBlock(nn.Module):
    """Causal Self-Attention + SwiGLU Decoder block (immutable structure -> 0 compile guards)."""

    has_cross: bool = False

    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.05,
        *,
        is_v0_producer: bool = False,
        has_v_res: bool = False,
        has_layer_film: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.is_v0_producer = bool(is_v0_producer)
        self.has_v_res = bool(has_v_res)
        self.has_layer_film = bool(has_layer_film)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))
        if self.has_v_res:
            self.v_res_w = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.1))
        if self.has_layer_film:
            self.film_bias = nn.Parameter(torch.zeros(4 * dim))
        self.w_gate_up = nn.Linear(dim, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, dim, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ls1 = nn.Parameter(torch.full((dim,), 0.1))
        self.ls2 = nn.Parameter(torch.full((dim,), 0.1))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        self_bm: BlockMask,
        v0: torch.Tensor | None = None,
        c_mod: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        if self.has_layer_film and c_mod is not None:
            s1, b1, s2, b2 = (c_mod + self.film_bias.to(x.dtype)).chunk(4, dim=-1)
            h = F.rms_norm(x, (D,)) * (1.0 + s1) + b1
        else:
            h = F.rms_norm(x, (D,))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_fast(F.rms_norm(q, (self.head_dim,), self.q_norm_w.to(q.dtype)), cos, sin)
        k = apply_rope_fast(F.rms_norm(k, (self.head_dim,), self.k_norm_w.to(k.dtype)), cos, sin)
        if self.has_v_res and v0 is not None:
            v = v + self.v_res_w.to(v.dtype) * v0
        sa = flex_attention(q, k, v, block_mask=self_bm)
        x = x + self.ls1.to(x.dtype) * self.resid_drop(self.o_proj(sa.transpose(1, 2).contiguous().view(B, T, D)))

        if self.has_layer_film and c_mod is not None:
            h = F.rms_norm(x, (D,)) * (1.0 + s2) + b2
        else:
            h = F.rms_norm(x, (D,))
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        x = x + self.ls2.to(x.dtype) * self.resid_drop(self.w_down(F.silu(g) * u))
        if self.is_v0_producer:
            return x, v
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        self_kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_pos: int = 0,
        v0: torch.Tensor | None = None,
        c_mod: torch.Tensor | None = None,
        self_mask: torch.Tensor | None = None,
        self_window: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        if self.has_layer_film and c_mod is not None:
            s1, b1, s2, b2 = (c_mod + self.film_bias.to(x.dtype)).chunk(4, dim=-1)
            h = F.rms_norm(x, (D,)) * (1.0 + s1) + b1
        else:
            h = F.rms_norm(x, (D,))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_fast(F.rms_norm(q, (self.head_dim,), self.q_norm_w.to(q.dtype)), cos, sin)
        k = apply_rope_fast(F.rms_norm(k, (self.head_dim,), self.k_norm_w.to(k.dtype)), cos, sin)
        if self.has_v_res and v0 is not None:
            v = v + self.v_res_w.to(v.dtype) * v0

        if self_kv_cache is not None:
            k_buf, v_buf = self_kv_cache
            if self_window > 0 and T == 1:
                slot = cache_pos % self_window
                k_buf[:, :, slot : slot + 1, :] = k
                v_buf[:, :, slot : slot + 1, :] = v
                valid_len = min(cache_pos + 1, self_window)
                sa = F.scaled_dot_product_attention(
                    q, k_buf[:, :, :valid_len, :], v_buf[:, :, :valid_len, :], is_causal=False
                )
            else:
                k_buf[:, :, cache_pos : cache_pos + T, :] = k
                v_buf[:, :, cache_pos : cache_pos + T, :] = v
                sa = F.scaled_dot_product_attention(
                    q, k_buf[:, :, : cache_pos + T, :], v_buf[:, :, : cache_pos + T, :], is_causal=(T > 1)
                )
        elif self_mask is not None:
            sa = F.scaled_dot_product_attention(q, k, v, attn_mask=self_mask, is_causal=False)
        else:
            sa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.ls1.to(x.dtype) * self.resid_drop(self.o_proj(sa.transpose(1, 2).contiguous().view(B, T, D)))

        if self.has_layer_film and c_mod is not None:
            h = F.rms_norm(x, (D,)) * (1.0 + s2) + b2
        else:
            h = F.rms_norm(x, (D,))
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        x = x + self.ls2.to(x.dtype) * self.resid_drop(self.w_down(F.silu(g) * u))
        if self.is_v0_producer:
            return x, v
        return x


class ARDecoderCrossBlock(nn.Module):
    """Causal Self-Attention + Audio Cross-Attention (optional audio-time RoPE) + SwiGLU Decoder block."""

    has_cross: bool = True

    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.05,
        *,
        is_v0_producer: bool = False,
        has_v_res: bool = False,
        has_layer_film: bool = False,
        has_cross_rope: bool = False,
        has_audio_cfg: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.is_v0_producer = bool(is_v0_producer)
        self.has_v_res = bool(has_v_res)
        self.has_layer_film = bool(has_layer_film)
        self.has_cross_rope = bool(has_cross_rope)
        self.has_audio_cfg = bool(has_audio_cfg)

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))
        if self.has_v_res:
            self.v_res_w = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.1))
        if self.has_layer_film:
            self.film_bias = nn.Parameter(torch.zeros(4 * dim))

        self.cq_proj = nn.Linear(dim, dim, bias=False)
        self.ckv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.co_proj = nn.Linear(dim, dim, bias=False)
        self.cq_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.ck_norm_w = nn.Parameter(torch.ones(self.head_dim))
        if self.has_audio_cfg:
            self.null_cross_out = nn.Parameter(torch.zeros(dim))
        else:
            self.null_cross_out = None

        self.w_gate_up = nn.Linear(dim, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, dim, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.ls1 = nn.Parameter(torch.full((dim,), 0.1))
        self.ls_c = nn.Parameter(torch.full((dim,), 0.1))
        self.ls2 = nn.Parameter(torch.full((dim,), 0.1))

    def precompute_cross_kv(
        self,
        enc_out: torch.Tensor,
        enc_cos: torch.Tensor | None = None,
        enc_sin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = enc_out.shape
        k, v = self.ckv_proj(enc_out).chunk(2, dim=-1)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.rms_norm(k, (self.head_dim,), self.ck_norm_w.to(k.dtype))
        if self.has_cross_rope and enc_cos is not None and enc_sin is not None:
            k = apply_rope_fast(k, enc_cos, enc_sin)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        self_bm: BlockMask,
        cross_bm: BlockMask,
        v0: torch.Tensor | None = None,
        c_mod: torch.Tensor | None = None,
        dec_c_cos: torch.Tensor | None = None,
        dec_c_sin: torch.Tensor | None = None,
        enc_cos: torch.Tensor | None = None,
        enc_sin: torch.Tensor | None = None,
        audio_drop_tok: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        if self.has_layer_film and c_mod is not None:
            s1, b1, s2, b2 = (c_mod + self.film_bias.to(x.dtype)).chunk(4, dim=-1)
            h = F.rms_norm(x, (D,)) * (1.0 + s1) + b1
        else:
            h = F.rms_norm(x, (D,))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_fast(F.rms_norm(q, (self.head_dim,), self.q_norm_w.to(q.dtype)), cos, sin)
        k = apply_rope_fast(F.rms_norm(k, (self.head_dim,), self.k_norm_w.to(k.dtype)), cos, sin)
        if self.has_v_res and v0 is not None:
            v = v + self.v_res_w.to(v.dtype) * v0
        sa = flex_attention(q, k, v, block_mask=self_bm)
        x = x + self.ls1.to(x.dtype) * self.resid_drop(self.o_proj(sa.transpose(1, 2).contiguous().view(B, T, D)))

        h = F.rms_norm(x, (D,))
        cq = self.cq_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        cq = F.rms_norm(cq, (self.head_dim,), self.cq_norm_w.to(cq.dtype))
        if self.has_cross_rope and dec_c_cos is not None and dec_c_sin is not None:
            cq = apply_rope_fast(cq, dec_c_cos, dec_c_sin)
        ck, cv = self.precompute_cross_kv(enc_out, enc_cos, enc_sin)
        ca = flex_attention(cq, ck, cv, block_mask=cross_bm)
        ca_proj = self.co_proj(ca.transpose(1, 2).contiguous().view(B, T, D))
        if self.null_cross_out is not None and audio_drop_tok is not None:
            ca_proj = torch.where(audio_drop_tok.unsqueeze(-1), self.null_cross_out.to(ca_proj.dtype), ca_proj)
        x = x + self.ls_c.to(x.dtype) * self.resid_drop(ca_proj)

        if self.has_layer_film and c_mod is not None:
            h = F.rms_norm(x, (D,)) * (1.0 + s2) + b2
        else:
            h = F.rms_norm(x, (D,))
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        x = x + self.ls2.to(x.dtype) * self.resid_drop(self.w_down(F.silu(g) * u))
        if self.is_v0_producer:
            return x, v
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cross_mask: torch.Tensor | None = None,
        self_kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_pos: int = 0,
        precomputed_cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        v0: torch.Tensor | None = None,
        c_mod: torch.Tensor | None = None,
        dec_c_cos: torch.Tensor | None = None,
        dec_c_sin: torch.Tensor | None = None,
        enc_cos: torch.Tensor | None = None,
        enc_sin: torch.Tensor | None = None,
        self_mask: torch.Tensor | None = None,
        self_window: int = 0,
        audio_drop_batch: torch.Tensor | None = None,
        audio_cfg_split_m: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        if self.has_layer_film and c_mod is not None:
            s1, b1, s2, b2 = (c_mod + self.film_bias.to(x.dtype)).chunk(4, dim=-1)
            h = F.rms_norm(x, (D,)) * (1.0 + s1) + b1
        else:
            h = F.rms_norm(x, (D,))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_fast(F.rms_norm(q, (self.head_dim,), self.q_norm_w.to(q.dtype)), cos, sin)
        k = apply_rope_fast(F.rms_norm(k, (self.head_dim,), self.k_norm_w.to(k.dtype)), cos, sin)
        if self.has_v_res and v0 is not None:
            v = v + self.v_res_w.to(v.dtype) * v0

        if self_kv_cache is not None:
            k_buf, v_buf = self_kv_cache
            if self_window > 0 and T == 1:
                slot = cache_pos % self_window
                k_buf[:, :, slot : slot + 1, :] = k
                v_buf[:, :, slot : slot + 1, :] = v
                valid_len = min(cache_pos + 1, self_window)
                sa = F.scaled_dot_product_attention(
                    q, k_buf[:, :, :valid_len, :], v_buf[:, :, :valid_len, :], is_causal=False
                )
            else:
                k_buf[:, :, cache_pos : cache_pos + T, :] = k
                v_buf[:, :, cache_pos : cache_pos + T, :] = v
                sa = F.scaled_dot_product_attention(
                    q, k_buf[:, :, : cache_pos + T, :], v_buf[:, :, : cache_pos + T, :], is_causal=(T > 1)
                )
        elif self_mask is not None:
            sa = F.scaled_dot_product_attention(q, k, v, attn_mask=self_mask, is_causal=False)
        else:
            sa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.ls1.to(x.dtype) * self.resid_drop(self.o_proj(sa.transpose(1, 2).contiguous().view(B, T, D)))

        if audio_cfg_split_m > 0 and self.null_cross_out is not None and precomputed_cross_kv is not None:
            # Audio-CFG fast path: only compute cross-attention on the conditioned half [:M],
            # and apply learned null_cross_out directly to the audio-dropped half [M:].
            M_c = audio_cfg_split_m
            h_c = F.rms_norm(x[:M_c], (D,))
            cq = self.cq_proj(h_c).view(M_c, T, self.n_heads, self.head_dim).transpose(1, 2)
            cq = F.rms_norm(cq, (self.head_dim,), self.cq_norm_w.to(cq.dtype))
            if self.has_cross_rope and dec_c_cos is not None and dec_c_sin is not None:
                cq = apply_rope_fast(cq, dec_c_cos[:M_c], dec_c_sin[:M_c])
            ck, cv = precomputed_cross_kv
            cm_c = cross_mask[:M_c] if cross_mask is not None else None
            ca = F.scaled_dot_product_attention(cq, ck[:M_c], cv[:M_c], attn_mask=cm_c, is_causal=False)
            ca_c = self.co_proj(ca.transpose(1, 2).contiguous().view(M_c, T, D))
            ca_u = self.null_cross_out.to(ca_c.dtype).view(1, 1, D).expand(B - M_c, T, D)
            ca_proj = torch.cat([ca_c, ca_u], dim=0)
        else:
            h = F.rms_norm(x, (D,))
            cq = self.cq_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            cq = F.rms_norm(cq, (self.head_dim,), self.cq_norm_w.to(cq.dtype))
            if self.has_cross_rope and dec_c_cos is not None and dec_c_sin is not None:
                cq = apply_rope_fast(cq, dec_c_cos, dec_c_sin)
            if precomputed_cross_kv is not None:
                ck, cv = precomputed_cross_kv
            else:
                assert enc_out is not None
                ck, cv = self.precompute_cross_kv(enc_out, enc_cos, enc_sin)
            ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=cross_mask, is_causal=False)
            ca_proj = self.co_proj(ca.transpose(1, 2).contiguous().view(B, T, D))
            if self.null_cross_out is not None and audio_drop_batch is not None:
                ca_proj = torch.where(audio_drop_batch.view(B, 1, 1), self.null_cross_out.to(ca_proj.dtype), ca_proj)
        x = x + self.ls_c.to(x.dtype) * self.resid_drop(ca_proj)

        if self.has_layer_film and c_mod is not None:
            h = F.rms_norm(x, (D,)) * (1.0 + s2) + b2
        else:
            h = F.rms_norm(x, (D,))
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        x = x + self.ls2.to(x.dtype) * self.resid_drop(self.w_down(F.silu(g) * u))
        if self.is_v0_producer:
            return x, v
        return x


class CadenceModel(nn.Module):
    """High-Throughput Encoder-Decoder Autoregressive Event Transformer for 4K Rhythm Charts."""

    def __init__(self, cfg: CadenceConfig):
        super().__init__()
        self.cfg = cfg
        self.cond_net = ARCondNet(cfg)

        # Pure-audio Fine Stem (24 slots/beat)
        self.audio_proj = nn.Linear(cfg.audio_dim, cfg.d_fine)
        self.audio_drop = nn.Dropout(cfg.audio_dropout) if cfg.audio_dropout > 0.0 else nn.Identity()
        self.sub_beat_emb = nn.Embedding(cfg.slots_per_beat, cfg.d_fine)
        self.bar_beat_emb = nn.Embedding(4, cfg.d_fine)
        self.bpm_proj = nn.Linear(1, cfg.d_fine)

        self.enc_conv = nn.ModuleList([
            PureConvNeXt1DBlock(cfg.d_fine, kernel_size=7, mult=2)
            for _ in range(max(1, int(cfg.n_conv_layers)))
        ])
        self.downsample = nn.Conv1d(
            cfg.d_fine, cfg.d_model, kernel_size=cfg.patch_size + 2, stride=cfg.patch_size, padding=1
        )

        # Pure-audio Bidirectional Encoder
        self.enc_blocks = nn.ModuleList([
            AREncoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout)
            for _ in range(cfg.n_enc_layers)
        ])

        # Decoder input fusion (token + hold state + exact slot cursor + local & lookahead fine audio + global cond)
        self.use_cross_rope = bool(getattr(cfg, "use_cross_rope", False))
        self.use_lookahead_audio = bool(getattr(cfg, "use_lookahead_audio", False))
        self.use_layer_film = bool(getattr(cfg, "use_layer_film", False))
        self.dec_tok_drop_max = float(getattr(cfg, "dec_tok_drop_max", 0.0))
        self.self_window = int(getattr(cfg, "self_window", 0))
        self.cross_window = int(getattr(cfg, "cross_window", 0))
        self.use_audio_cfg = bool(getattr(cfg, "use_audio_cfg", False))
        self.audio_drop_prob = float(getattr(cfg, "audio_drop_prob", 0.0))
        self.action_corrupt_prob = float(getattr(cfg, "action_corrupt_prob", 0.0))

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if self.dec_tok_drop_max > 0.0:
            self.tok_drop_emb = nn.Parameter(torch.zeros(cfg.d_model))
        else:
            self.tok_drop_emb = None
        if self.use_audio_cfg:
            self.null_audio_emb = nn.Parameter(torch.zeros(cfg.d_model))
        else:
            self.null_audio_emb = None
        self.hold_emb = nn.Embedding(16, cfg.d_model)
        self.step_type_emb = nn.Embedding(2, cfg.d_model)
        self.dec_sub_beat_emb = nn.Embedding(cfg.slots_per_beat, cfg.d_model)
        self.dec_bar_beat_emb = nn.Embedding(4, cfg.d_model)
        self.slot_pos_sin = SinusoidalScalarEmbed(64, max_period=1000.0)
        self.slot_pos_proj = nn.Linear(64 + 1, cfg.d_model)
        self.local_audio_proj = nn.Linear(cfg.d_fine, cfg.d_model)
        if self.use_lookahead_audio:
            self.lookahead_proj = nn.Linear(4 * cfg.d_fine, cfg.d_model)
        else:
            self.lookahead_proj = None
        self.dec_in_drop = nn.Dropout(cfg.dropout * 0.5) if cfg.dropout > 0.0 else nn.Identity()

        # Causal Event Decoder (immutable Self vs Cross classes for 0 compile guards!)
        ce = max(1, int(cfg.cross_every))
        self.use_value_residual = bool(getattr(cfg, "use_value_residual", False))
        self.dec_blocks = nn.ModuleList([
            ARDecoderCrossBlock(
                cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout,
                is_v0_producer=(self.use_value_residual and i == 0),
                has_v_res=(self.use_value_residual and i > 0),
                has_layer_film=self.use_layer_film,
                has_cross_rope=self.use_cross_rope,
                has_audio_cfg=self.use_audio_cfg,
            )
            if ((i % ce) == (ce - 1))
            else ARDecoderSelfBlock(
                cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout,
                is_v0_producer=(self.use_value_residual and i == 0),
                has_v_res=(self.use_value_residual and i > 0),
                has_layer_film=self.use_layer_film,
            )
            for i in range(cfg.n_dec_layers)
        ])
        self.mid_layer_idx = cfg.n_dec_layers // 2
        self.use_unet_skips = bool(getattr(cfg, "use_unet_skips", True))
        if self.use_unet_skips and cfg.n_dec_layers >= 4:
            self.unet_skip_w = nn.Parameter(torch.zeros(cfg.n_dec_layers // 2))
        else:
            self.unet_skip_w = None
        self.out_head = nn.Linear(cfg.d_model, cfg.vocab_size)

        # Precompute half-split RoPE tables [max_len, hd/2]
        hd = cfg.d_model // cfg.n_heads
        ecos, esin = precompute_rope(cfg.max_enc_len, hd)
        dcos, dsin = precompute_rope(cfg.max_dec_len, hd)
        self.register_buffer("enc_rope_cos", ecos, persistent=False)
        self.register_buffer("enc_rope_sin", esin, persistent=False)
        self.register_buffer("dec_rope_cos", dcos, persistent=False)
        self.register_buffer("dec_rope_sin", dsin, persistent=False)
        self.register_buffer("action_grammar", ACTION_GRAMMAR_LUT, persistent=False)
        self.register_buffer("mirror_lut", AR_MIRROR_LUT, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.cond_net.mid_proj[-1].weight)
        nn.init.zeros_(self.cond_net.mid_proj[-1].bias)
        nn.init.zeros_(self.cond_net.out_film[-1].weight)
        nn.init.zeros_(self.cond_net.out_film[-1].bias)
        if self.cond_net.shared_film is not None:
            nn.init.zeros_(self.cond_net.shared_film[-1].weight)
            nn.init.zeros_(self.cond_net.shared_film[-1].bias)
        if self.tok_drop_emb is not None:
            nn.init.normal_(self.tok_drop_emb, std=0.02)
        if self.null_audio_emb is not None:
            nn.init.zeros_(self.null_audio_emb)

    def split_param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Put ONLY hidden Transformer 2D weight matrices in Muon (clean 4-bucket bmm!), rest in AdamW."""
        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_transformer_2d = (
                p.ndim == 2
                and (name.startswith("enc_blocks.") or name.startswith("dec_blocks."))
            )
            if is_transformer_2d:
                muon_params.append(p)
            else:
                adam_params.append(p)
        return muon_params, adam_params

    def count_parameters(self) -> tuple[int, int, int]:
        mp, ap = self.split_param_groups()
        nm = sum(p.numel() for p in mp)
        na = sum(p.numel() for p in ap)
        return nm + na, nm, na

    def compile_for_packed_training(self, dynamic: bool = False) -> None:
        """Compile block forward() + packed fine-stem/embed/head-loss with regional Triton compile (0 recompiles!)."""
        if getattr(self, "_packed_compiled", False):
            return
        torch._dynamo.config.cache_size_limit = max(32, torch._dynamo.config.cache_size_limit)
        for blk in self.enc_blocks:
            blk.compile(dynamic=dynamic)
        for blk in self.dec_blocks:
            blk.compile(dynamic=dynamic)
        self._packed_fine_stem = torch.compile(self._packed_fine_stem, dynamic=dynamic)
        self._packed_dec_embed = torch.compile(self._packed_dec_embed, dynamic=dynamic)
        self._packed_head_loss = torch.compile(self._packed_head_loss, dynamic=dynamic)
        setattr(self, "_packed_compiled", True)

    def _run_fine_stem(
        self,
        audio: torch.Tensor,         # [B, L, 790]
        sub_beat: torch.Tensor,      # [B, L]
        bar_beat: torch.Tensor,      # [B, L]
        log_bpm: torch.Tensor,       # [B, L]
        audio_valid: torch.Tensor,   # [B, L] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = (
            self.audio_drop(self.audio_proj(audio))
            + self.sub_beat_emb(sub_beat)
            + self.bar_beat_emb(bar_beat)
            + self.bpm_proj(log_bpm.unsqueeze(-1).to(audio.dtype))
        )
        vm = audio_valid.unsqueeze(-1).to(h.dtype)
        h = F.rms_norm(h, (h.shape[-1],)) * vm
        for blk in self.enc_conv:
            h = blk(h) * vm
        x = self.downsample(h.transpose(1, 2)).transpose(1, 2)  # [B, N, D]
        return h, x

    def _packed_fine_stem(
        self,
        audio: torch.Tensor,
        sub_beat: torch.Tensor,
        bar_beat: torch.Tensor,
        log_bpm: torch.Tensor,
        audio_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._run_fine_stem(audio, sub_beat, bar_beat, log_bpm, audio_valid)

    def encode_audio(
        self,
        audio: torch.Tensor,         # [B, L, 790]
        sub_beat: torch.Tensor,      # [B, L]
        bar_beat: torch.Tensor,      # [B, L]
        log_bpm: torch.Tensor,       # [B, L]
        audio_valid: torch.Tensor,   # [B, L] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Standard batched audio encoding (used for validation & inference)."""
        B, L, _ = audio.shape
        P = self.cfg.patch_size
        N = L // P
        h_fine, x = self._run_fine_stem(audio, sub_beat, bar_beat, log_bpm, audio_valid)
        patch_valid = audio_valid.view(B, N, P).any(dim=-1)
        enc_mask = None if patch_valid.all() else patch_valid[:, None, None, :]

        if N > self.enc_rope_cos.shape[0]:
            cos, sin = precompute_rope(N, self.cfg.d_model // self.cfg.n_heads)
            cos, sin = cos.to(x.device, dtype=x.dtype), sin.to(x.device, dtype=x.dtype)
        else:
            cos = self.enc_rope_cos[:N].to(x.dtype)
            sin = self.enc_rope_sin[:N].to(x.dtype)
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, N, hd/2]
        sin = sin.unsqueeze(0).unsqueeze(0)

        for blk in self.enc_blocks:
            x = blk.forward_padded(x, cos, sin, enc_mask)
        x = F.rms_norm(x, (x.shape[-1],))
        return h_fine, x, enc_mask

    def _packed_dec_embed(
        self,
        dec_in: torch.Tensor,
        active_holds: torch.Tensor,
        is_action_pos: torch.Tensor,
        global_slot_pos: torch.Tensor,
        local_slot_pos: torch.Tensor,
        chart_audio_lens: torch.Tensor,
        h_fine: torch.Tensor,
        bar_beat: torch.Tensor,
        c_in_tok: torch.Tensor,      # [T_pack, D] FIXED shape -> 0 recompiles across varying num_charts!
        tok_drop_mask: torch.Tensor | None = None,   # [T_pack] bool FIXED shape
        audio_drop_tok: torch.Tensor | None = None,  # [T_pack] bool FIXED shape
    ) -> torch.Tensor:
        dt = h_fine.dtype
        local_h = h_fine[0, global_slot_pos]
        local_bar = bar_beat[0, global_slot_pos]
        local_sub = local_slot_pos % self.cfg.slots_per_beat
        beat_f = local_slot_pos.float() / float(self.cfg.slots_per_beat)
        prog_f = local_slot_pos.float() / chart_audio_lens.clamp(min=1.0)
        pos_emb = self.slot_pos_proj(torch.cat([self.slot_pos_sin(beat_f), prog_f.unsqueeze(-1)], dim=-1))
        t_emb = self.tok_emb(dec_in[0]).to(dt)
        if self.tok_drop_emb is not None and tok_drop_mask is not None:
            t_emb = torch.where(tok_drop_mask.unsqueeze(-1), self.tok_drop_emb.to(dt), t_emb)
        a_emb = self.local_audio_proj(local_h)
        if self.lookahead_proj is not None:
            song_max = global_slot_pos - local_slot_pos + chart_audio_lens.long() - 1
            la_cat = torch.cat([
                h_fine[0, torch.minimum(global_slot_pos + 6, song_max)],
                h_fine[0, torch.minimum(global_slot_pos + 12, song_max)],
                h_fine[0, torch.minimum(global_slot_pos + 24, song_max)],
                h_fine[0, torch.minimum(global_slot_pos + 48, song_max)],
            ], dim=-1)
            a_emb = a_emb + self.lookahead_proj(la_cat)
        if self.null_audio_emb is not None and audio_drop_tok is not None:
            a_emb = torch.where(audio_drop_tok.unsqueeze(-1), self.null_audio_emb.to(dt), a_emb)
        x = (
            t_emb
            + self.hold_emb(active_holds[0]).to(dt)
            + self.step_type_emb(is_action_pos[0].long()).to(dt)
            + self.dec_sub_beat_emb(local_sub).to(dt)
            + self.dec_bar_beat_emb(local_bar).to(dt)
            + pos_emb.to(dt)
            + a_emb
            + c_in_tok.to(dt)
        ).unsqueeze(0)
        return self.dec_in_drop(F.rms_norm(x, (x.shape[-1],)))

    def _packed_head_loss(
        self,
        x: torch.Tensor,
        c_out_tok: torch.Tensor,     # [T_pack, 2*D] FIXED shape -> 0 recompiles across varying num_charts!
        dec_tgt: torch.Tensor,
    ) -> torch.Tensor:
        dt = x.dtype
        out_sc, out_sh = c_out_tok.to(dt).chunk(2, dim=-1)
        h = F.rms_norm(x, (x.shape[-1],)) * (1.0 + out_sc.unsqueeze(0)) + out_sh.unsqueeze(0)
        logits = self.out_head(h)
        return F.cross_entropy(logits.view(-1, logits.shape[-1]), dec_tgt.view(-1), ignore_index=PAD_ID)

    def _forward_packed_body(
        self,
        audio: torch.Tensor,
        sub_beat: torch.Tensor,
        bar_beat: torch.Tensor,
        log_bpm: torch.Tensor,
        audio_valid: torch.Tensor,
        enc_pos_ids: torch.Tensor,
        enc_bm: BlockMask,
        dec_in: torch.Tensor,
        global_slot_pos: torch.Tensor,
        local_slot_pos: torch.Tensor,
        chart_audio_lens: torch.Tensor,
        active_holds: torch.Tensor,
        is_action_pos: torch.Tensor,
        dec_pos_ids: torch.Tensor,
        dec_chart_idx: torch.Tensor,
        self_bm: BlockMask,
        cross_bm: BlockMask,
        diff: torch.Tensor,
        quality_tier: torch.Tensor,
        source_game: torch.Tensor,
        year_norm: torch.Tensor,
        cond_drop_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_in, c_mid, c_out, c_mod = self.cond_net(diff, quality_tier, source_game, year_norm, cond_drop_mask)

        # 1. Pure-audio Fine Stem + Bidirectional Encoder (1x per unique song!)
        h_fine, enc = self._packed_fine_stem(audio, sub_beat, bar_beat, log_bpm, audio_valid)
        dt = enc.dtype
        ecos = self.enc_rope_cos[enc_pos_ids].to(dt)[None, None, :, :]
        esin = self.enc_rope_sin[enc_pos_ids].to(dt)[None, None, :, :]

        ckpt_every = self.cfg.checkpoint_every if self.cfg.use_checkpoint else 0
        for idx, blk in enumerate(self.enc_blocks):
            if self.training and ckpt_every > 0 and (idx % ckpt_every == 0):
                enc = checkpoint(blk, enc, ecos, esin, enc_bm, use_reentrant=False)
            else:
                enc = blk(enc, ecos, esin, enc_bm)
        enc = F.rms_norm(enc, (enc.shape[-1],))

        # 2. Packed Decoder Input Fusion (compiled Triton kernel, FIXED [T_pack, D] cond!)
        c_in_tok = c_in[dec_chart_idx]
        K = diff.shape[0]
        dec_in_eff = dec_in
        if self.training and self.action_corrupt_prob > 0.0:
            # Exposure-bias immunity: corrupt random prefix action inputs (never BOS/TIME/NOOP/PAD)
            # so decoder cannot lazily copy previous pattern loops and must re-read audio every step!
            is_act_tok = (dec_in_eff >= ACTION_BASE) & (dec_in_eff != ACTION_NOOP) & (dec_in_eff < self.cfg.vocab_size)
            corrupt_m = is_act_tok & (torch.rand(dec_in_eff.shape, device=audio.device) < self.action_corrupt_prob)
            mirrored = self.mirror_lut[dec_in_eff.clamp(0, self.cfg.vocab_size - 1)]
            # Mix 50% mirrored action + 50% random single-lane tap (codes 1, 4, 16, 64)
            rand_lanes = torch.randint(0, 4, dec_in_eff.shape, device=audio.device)
            rand_tap = ACTION_BASE + (1 << (2 * rand_lanes))
            use_tap = torch.rand(dec_in_eff.shape, device=audio.device) < 0.5
            alt_tok = torch.where(use_tap, rand_tap, mirrored)
            dec_in_eff = torch.where(corrupt_m, alt_tok, dec_in_eff)

        if self.tok_drop_emb is not None:
            if self.training:
                # 25% charts keep clean 0% prefix, 75% draw p ~ U(0, dec_tok_drop_max) to kill prefix shortcut!
                p_chart = torch.rand(K, device=audio.device) * self.dec_tok_drop_max
                p_chart = torch.where(torch.rand(K, device=audio.device) < 0.25, torch.zeros_like(p_chart), p_chart)
                tok_drop_mask = (torch.rand(dec_in.shape[1], device=audio.device) < p_chart[dec_chart_idx]) & (dec_in[0] != BOS_ID)
            else:
                tok_drop_mask = torch.zeros(dec_in.shape[1], device=audio.device, dtype=torch.bool)
        else:
            tok_drop_mask = None

        if self.use_audio_cfg:
            if self.training and self.audio_drop_prob > 0.0:
                audio_drop_chart = torch.rand(K, device=audio.device) < self.audio_drop_prob
                audio_drop_tok = audio_drop_chart[dec_chart_idx]
            else:
                audio_drop_tok = torch.zeros(dec_in.shape[1], device=audio.device, dtype=torch.bool)
            audio_drop_tok_b = audio_drop_tok.unsqueeze(0)
        else:
            audio_drop_tok = None
            audio_drop_tok_b = None

        x = self._packed_dec_embed(
            dec_in_eff, active_holds, is_action_pos, global_slot_pos, local_slot_pos,
            chart_audio_lens, h_fine, bar_beat, c_in_tok, tok_drop_mask, audio_drop_tok,
        )

        dcos = self.dec_rope_cos[dec_pos_ids].to(dt)[None, None, :, :]
        dsin = self.dec_rope_sin[dec_pos_ids].to(dt)[None, None, :, :]
        c_mod_tok = c_mod[dec_chart_idx].to(dt).unsqueeze(0) if c_mod is not None else None
        if self.use_cross_rope:
            dec_patch = (local_slot_pos // self.cfg.patch_size).clamp(0, self.enc_rope_cos.shape[0] - 1)
            dec_c_cos = self.enc_rope_cos[dec_patch].to(dt)[None, None, :, :]
            dec_c_sin = self.enc_rope_sin[dec_patch].to(dt)[None, None, :, :]
        else:
            dec_c_cos = dec_c_sin = None

        # 3. Packed 1D Causal Decoder Stack (Sliding-Window + U-Net skips + V0-Res + Layer-FiLM + Cross-RoPE + Audio-CFG!)
        skips: list[torch.Tensor] = []
        v0: torch.Tensor | None = None
        n_half = self.mid_layer_idx
        for idx, blk in enumerate(self.dec_blocks):
            if idx == n_half:
                x = x + c_mid[dec_chart_idx].to(dt).unsqueeze(0)
            if self.unet_skip_w is not None and idx >= n_half and skips:
                w_idx = idx - n_half
                x = x + self.unet_skip_w[w_idx].to(dt) * skips.pop()
            if blk.has_cross:
                if self.training and ckpt_every > 0 and (idx % ckpt_every == 0):
                    out = checkpoint(
                        blk, x, enc, dcos, dsin, self_bm, cross_bm, v0, c_mod_tok,
                        dec_c_cos, dec_c_sin, ecos, esin, audio_drop_tok_b, use_reentrant=False,
                    )
                else:
                    out = blk(
                        x, enc, dcos, dsin, self_bm, cross_bm, v0, c_mod_tok,
                        dec_c_cos, dec_c_sin, ecos, esin, audio_drop_tok_b,
                    )
            else:
                if self.training and ckpt_every > 0 and (idx % ckpt_every == 0):
                    out = checkpoint(blk, x, dcos, dsin, self_bm, v0, c_mod_tok, use_reentrant=False)
                else:
                    out = blk(x, dcos, dsin, self_bm, v0, c_mod_tok)
            if blk.is_v0_producer:
                x, v0 = out
            else:
                x = out
            if self.unet_skip_w is not None and idx < n_half:
                skips.append(x)

        return x, c_out

    def forward_packed(self, *args, **kwargs) -> torch.Tensor:
        """Return full packed logits [1, T_pack, 357] (used for metrics / unit tests)."""
        x, c_out = self._forward_packed_body(*args, **kwargs)
        dec_chart_idx = args[14] if len(args) > 14 else kwargs["dec_chart_idx"]
        dt = x.dtype
        out_sc, out_sh = c_out[dec_chart_idx].to(dt).chunk(2, dim=-1)
        x = F.rms_norm(x, (x.shape[-1],)) * (1.0 + out_sc.unsqueeze(0)) + out_sh.unsqueeze(0)
        return self.out_head(x)

    def forward_packed_loss(self, *args, dec_tgt: torch.Tensor, **kwargs) -> torch.Tensor:
        """Fused Triton pre-head FiLM + out_head + cross-entropy loss for max training throughput!"""
        x, c_out = self._forward_packed_body(*args, **kwargs)
        dec_chart_idx = args[14] if len(args) > 14 else kwargs["dec_chart_idx"]
        return self._packed_head_loss(x, c_out[dec_chart_idx], dec_tgt)

    def _build_dec_embed_batched(
        self,
        dec_in: torch.Tensor,        # [B, T]
        slot_pos: torch.Tensor,      # [B, T]
        active_holds: torch.Tensor,  # [B, T]
        is_action_pos: torch.Tensor, # [B, T] bool
        h_fine: torch.Tensor,        # [B, L, d_fine]
        bar_beat: torch.Tensor,      # [B, L]
        audio_lens: torch.Tensor,    # [B] long
        c_in: torch.Tensor,          # [B, D]
        audio_drop_batch: torch.Tensor | None = None,  # [B] bool
    ) -> torch.Tensor:
        B, T = dec_in.shape
        L = h_fine.shape[1]
        s_clamped = slot_pos.clamp(0, L - 1)
        b_idx = torch.arange(B, device=dec_in.device).unsqueeze(1).expand(B, T)

        local_h = h_fine[b_idx, s_clamped]
        local_bar = bar_beat[b_idx, s_clamped]
        local_sub = s_clamped % self.cfg.slots_per_beat
        beat_f = s_clamped.float() / float(self.cfg.slots_per_beat)
        prog_f = s_clamped.float() / audio_lens.clamp(min=1).float().unsqueeze(1)
        pos_sin = self.slot_pos_sin(beat_f.reshape(-1)).view(B, T, 64)
        pos_emb = self.slot_pos_proj(torch.cat([pos_sin, prog_f.unsqueeze(-1)], dim=-1))

        dt = local_h.dtype
        a_emb = self.local_audio_proj(local_h)
        if self.lookahead_proj is not None:
            max_s = (audio_lens.clamp(min=1) - 1).unsqueeze(1).clamp(max=L - 1)
            la_cat = torch.cat([
                h_fine[b_idx, torch.minimum(s_clamped + 6, max_s)],
                h_fine[b_idx, torch.minimum(s_clamped + 12, max_s)],
                h_fine[b_idx, torch.minimum(s_clamped + 24, max_s)],
                h_fine[b_idx, torch.minimum(s_clamped + 48, max_s)],
            ], dim=-1)
            a_emb = a_emb + self.lookahead_proj(la_cat)
        if self.null_audio_emb is not None and audio_drop_batch is not None:
            a_emb = torch.where(audio_drop_batch.view(B, 1, 1), self.null_audio_emb.to(dt), a_emb)
        x = (
            self.tok_emb(dec_in).to(dt)
            + self.hold_emb(active_holds).to(dt)
            + self.step_type_emb(is_action_pos.long()).to(dt)
            + self.dec_sub_beat_emb(local_sub).to(dt)
            + self.dec_bar_beat_emb(local_bar).to(dt)
            + pos_emb.to(dt)
            + a_emb
            + c_in.to(dt).unsqueeze(1)
        )
        return self.dec_in_drop(F.rms_norm(x, (x.shape[-1],)))

    def forward(
        self,
        audio: torch.Tensor,
        sub_beat: torch.Tensor,
        bar_beat: torch.Tensor,
        log_bpm: torch.Tensor,
        audio_valid: torch.Tensor,
        audio_lens: torch.Tensor,
        dec_in: torch.Tensor,
        slot_pos: torch.Tensor,
        active_holds: torch.Tensor,
        is_action_pos: torch.Tensor,
        diff: torch.Tensor,
        quality_tier: torch.Tensor | None = None,
        source_game: torch.Tensor | None = None,
        year_norm: torch.Tensor | None = None,
        cond_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Standard batched padded forward (used for validation, unit tests, and legacy callers)."""
        c_in, c_mid, c_out, c_mod = self.cond_net(diff, quality_tier, source_game, year_norm, cond_drop_mask)
        h_fine, enc_out, cross_mask = self.encode_audio(audio, sub_beat, bar_beat, log_bpm, audio_valid)
        x = self._build_dec_embed_batched(dec_in, slot_pos, active_holds, is_action_pos, h_fine, bar_beat, audio_lens, c_in)

        dt = x.dtype
        B, T = x.shape[0], x.shape[1]
        N = enc_out.shape[1]
        if T > self.dec_rope_cos.shape[0]:
            dcos, dsin = precompute_rope(T, self.cfg.d_model // self.cfg.n_heads)
            dcos, dsin = dcos.to(x.device, dtype=dt), dsin.to(x.device, dtype=dt)
        else:
            dcos = self.dec_rope_cos[:T].to(dt)
            dsin = self.dec_rope_sin[:T].to(dt)
        dcos = dcos.unsqueeze(0).unsqueeze(0)
        dsin = dsin.unsqueeze(0).unsqueeze(0)
        c_mod_u = c_mod.to(dt).unsqueeze(1) if c_mod is not None else None

        self_mask: torch.Tensor | None = None
        if self.self_window > 0:
            idx_t = torch.arange(T, device=x.device)
            dist = idx_t[:, None] - idx_t[None, :]
            self_mask = ((dist >= 0) & (dist < self.self_window)).view(1, 1, T, T)

        dec_patch = (slot_pos.clamp(0, h_fine.shape[1] - 1) // self.cfg.patch_size).clamp(0, N - 1)
        if self.use_cross_rope:
            if N > self.enc_rope_cos.shape[0]:
                ec, es = precompute_rope(N, self.cfg.d_model // self.cfg.n_heads)
                ec, es = ec.to(x.device, dtype=dt), es.to(x.device, dtype=dt)
            else:
                ec, es = self.enc_rope_cos[:N].to(dt), self.enc_rope_sin[:N].to(dt)
            enc_cos = ec.unsqueeze(0).unsqueeze(0)
            enc_sin = es.unsqueeze(0).unsqueeze(0)
            dec_c_cos = ec[dec_patch].unsqueeze(1)  # [B, 1, T, hd/2]
            dec_c_sin = es[dec_patch].unsqueeze(1)
        else:
            enc_cos = enc_sin = dec_c_cos = dec_c_sin = None

        eff_cross_mask = cross_mask
        if self.cross_window > 0:
            kv_idx = torch.arange(N, device=x.device).view(1, 1, 1, N)
            win_m = (dec_patch.view(B, 1, T, 1) - kv_idx).abs() <= self.cross_window
            eff_cross_mask = win_m if eff_cross_mask is None else (win_m & eff_cross_mask)

        skips: list[torch.Tensor] = []
        v0: torch.Tensor | None = None
        n_half = self.mid_layer_idx
        for idx, blk in enumerate(self.dec_blocks):
            if idx == n_half:
                x = x + c_mid.to(dt).unsqueeze(1)
            if self.unet_skip_w is not None and idx >= n_half and skips:
                x = x + self.unet_skip_w[idx - n_half].to(dt) * skips.pop()
            if blk.has_cross:
                out = blk.forward_step(
                    x, enc_out, dcos, dsin, cross_mask=eff_cross_mask, v0=v0, c_mod=c_mod_u,
                    dec_c_cos=dec_c_cos, dec_c_sin=dec_c_sin, enc_cos=enc_cos, enc_sin=enc_sin,
                    self_mask=self_mask,
                )
            else:
                out = blk.forward_step(x, dcos, dsin, v0=v0, c_mod=c_mod_u, self_mask=self_mask)
            if blk.is_v0_producer:
                x, v0 = out
            else:
                x = out
            if self.unet_skip_w is not None and idx < n_half:
                skips.append(x)

        out_sc, out_sh = c_out.to(dt).chunk(2, dim=-1)
        x = F.rms_norm(x, (x.shape[-1],)) * (1.0 + out_sc.unsqueeze(1)) + out_sh.unsqueeze(1)
        return self.out_head(x)

    @torch.inference_mode()
    def generate_ar_batch(
        self,
        songs: list[dict[str, Any]],
        *,
        cfg_scale: float = 1.0,
        audio_cfg_scale: float | None = None,
        temperature: float = 0.92,
        top_p: float = 0.94,
        min_ln_slots: int = 4,
        max_events: int = 4096,
        shared_audio: bool = False,
        anti_loop: bool = True,
        progress_cb: Any = None,
        use_cuda_graph: bool = True,
    ) -> list[list[int]]:
        """Parallel batched KV-cached AR generation with 1x shared-encoder Audio-CFG / Cond-CFG!

        When `self.use_audio_cfg` is True and `audio_cfg_scale > 1.0`, runs Audio-CFG:
          logits = logits_audio + (w - 1) * (logits_audio - logits_no_audio)
        cancelling blind causal pattern-continuation loops while keeping target difficulty exact!
        When `self.self_window > 0`, allocates an O(W) ring KV cache (~12 MB) for constant-time
        infinite-length decoding with zero length-extrapolation drift.
        """
        M = len(songs)
        if M == 0:
            return []
        device = songs[0]["audio"].device
        use_cuda_amp = device.type == "cuda"
        amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if use_cuda_amp else torch.float32
        amp_dev = "cuda" if use_cuda_amp else "cpu"
        P = self.cfg.patch_size

        lens = [int(songs[0]["audio"].shape[0])] * M if shared_audio else [int(s["audio"].shape[0]) for s in songs]
        max_L = max(lens)
        if max_L % P != 0:
            max_L += P - (max_L % P)

        M_enc = 1 if shared_audio else M
        audio_m = torch.zeros((M_enc, max_L, self.cfg.audio_dim), device=device, dtype=amp_dtype)
        sub_m = torch.zeros((M_enc, max_L), device=device, dtype=torch.long)
        bar_m = torch.zeros((M_enc, max_L), device=device, dtype=torch.long)
        bpm_m = torch.zeros((M_enc, max_L), device=device, dtype=torch.float32)
        aval_m = torch.zeros((M_enc, max_L), device=device, dtype=torch.bool)
        for i in range(M_enc):
            s = songs[i]
            Li = lens[i]
            audio_m[i, :Li] = s["audio"].to(device, dtype=amp_dtype)
            sub_m[i, :Li] = s["sub_beat"].to(device)
            bar_m[i, :Li] = s["bar_beat"].to(device)
            bpm_m[i, :Li] = s["log_bpm"].to(device)
            aval_m[i, :Li] = True

        # Precompute per-song positive-only onset flux energy on CPU for anti-dead-gap skip guard
        # (Cols 768:784 are z-scored 48kHz multi-band onset flux: negative in silence, positive on beats/onsets)
        song_e1b: list[list[float]] = []
        for i in range(M_enc):
            if self.cfg.audio_dim >= 784:
                e_vec = audio_m[i, :lens[i], 768:784].float().clamp(min=0.0).mean(dim=-1).cpu().tolist()
            else:
                e_vec = [0.0] * lens[i]
            song_e1b.append(e_vec)

        # 1. Encode ALL unique songs ONCE (pure-audio encoder -> zero redundant CFG/Best-of-K encoder pass!)
        with torch.autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_cuda_amp):
            h_fine_m, enc_out_m, cross_mask_m = self.encode_audio(audio_m, sub_m, bar_m, bpm_m, aval_m)
            N_enc = enc_out_m.shape[1]
            if self.use_cross_rope:
                if N_enc > self.enc_rope_cos.shape[0]:
                    ec_table, es_table = precompute_rope(N_enc, self.cfg.d_model // self.cfg.n_heads)
                    ec_table = ec_table.to(device, dtype=enc_out_m.dtype)
                    es_table = es_table.to(device, dtype=enc_out_m.dtype)
                else:
                    ec_table = self.enc_rope_cos[:N_enc].to(enc_out_m.dtype)
                    es_table = self.enc_rope_sin[:N_enc].to(enc_out_m.dtype)
                enc_cos_m = ec_table.unsqueeze(0).unsqueeze(0)
                enc_sin_m = es_table.unsqueeze(0).unsqueeze(0)
            else:
                ec_table = es_table = enc_cos_m = enc_sin_m = None
            cross_kvs_m = [
                blk.precompute_cross_kv(enc_out_m, enc_cos_m, enc_sin_m) if blk.has_cross else None
                for blk in self.dec_blocks
            ]

        eff_acfg = (1.5 if self.use_audio_cfg else 1.0) if audio_cfg_scale is None else float(audio_cfg_scale)
        use_audio_cfg_run = self.use_audio_cfg and abs(eff_acfg - 1.0) > 1e-4
        use_cond_cfg_run = (not use_audio_cfg_run) and abs(cfg_scale - 1.0) > 1e-4
        use_cfg = use_audio_cfg_run or use_cond_cfg_run
        guide_scale = eff_acfg if use_audio_cfg_run else cfg_scale

        B = 2 * M if use_cfg else M
        if shared_audio:
            h_fine = h_fine_m.expand(B, -1, -1)
            bar_b = bar_m.expand(B, -1)
            base_cross_mask = cross_mask_m.expand(B, -1, -1, -1) if cross_mask_m is not None else None
            cross_kvs = [
                (ck.expand(B, -1, -1, -1), cv.expand(B, -1, -1, -1)) if kv is not None else None
                for kv in cross_kvs_m
                for ck, cv in ([kv] if kv is not None else [(None, None)])
            ]
        elif use_cfg:
            h_fine = torch.cat([h_fine_m, h_fine_m], dim=0)
            bar_b = torch.cat([bar_m, bar_m], dim=0)
            base_cross_mask = torch.cat([cross_mask_m, cross_mask_m], dim=0) if cross_mask_m is not None else None
            cross_kvs = [
                (torch.cat([ck, ck], dim=0), torch.cat([cv, cv], dim=0)) if kv is not None else None
                for kv in cross_kvs_m
                for ck, cv in ([kv] if kv is not None else [(None, None)])
            ]
        else:
            h_fine = h_fine_m
            bar_b = bar_m
            base_cross_mask = cross_mask_m
            cross_kvs = cross_kvs_m

        if use_cfg:
            alen_b = torch.tensor(lens + lens, device=device, dtype=torch.long)
            diffs = [float(s["diff"]) for s in songs] * 2
            quals = [int(s.get("quality_tier", 3)) for s in songs] * 2
            srcs = [int(s.get("source_game", 0)) for s in songs] * 2
            years = [float(s.get("year_norm", 0.85)) for s in songs] * 2
            cdrop = ([False] * (2 * M)) if use_audio_cfg_run else ([False] * M + [True] * M)
            audio_drop_batch = torch.tensor([False] * M + [True] * M, device=device, dtype=torch.bool) if use_audio_cfg_run else None
        else:
            alen_b = torch.tensor(lens, device=device, dtype=torch.long)
            diffs = [float(s["diff"]) for s in songs]
            quals = [int(s.get("quality_tier", 3)) for s in songs]
            srcs = [int(s.get("source_game", 0)) for s in songs]
            years = [float(s.get("year_norm", 0.85)) for s in songs]
            cdrop = [False] * M
            audio_drop_batch = None

        diff_b = torch.tensor(diffs, device=device, dtype=torch.float32)
        qual_b = torch.tensor(quals, device=device, dtype=torch.long)
        src_b = torch.tensor(srcs, device=device, dtype=torch.long)
        year_b = torch.tensor(years, device=device, dtype=torch.float32)
        cdrop_b = torch.tensor(cdrop, device=device, dtype=torch.bool)

        with torch.autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_cuda_amp):
            c_in, c_mid, c_out, c_mod = self.cond_net(diff_b, qual_b, src_b, year_b, cdrop_b)
        kv_dtype = enc_out_m.dtype
        out_sc, out_sh = c_out.to(kv_dtype).chunk(2, dim=-1)
        out_sc = out_sc.unsqueeze(1)
        out_sh = out_sh.unsqueeze(1)
        c_mid_u = c_mid.to(kv_dtype).unsqueeze(1)
        c_mod_u = c_mod.to(kv_dtype).unsqueeze(1) if c_mod is not None else None

        max_steps = max_events * 2 if self.self_window > 0 else min(max(self.cfg.max_dec_len, 8192) - 2, max_events * 2)
        hd = self.cfg.d_model // self.cfg.n_heads
        if max_steps + 2 > self.dec_rope_cos.shape[0]:
            dcos_all, dsin_all = precompute_rope(max_steps + 2, hd)
            dcos_all = dcos_all.to(device, dtype=kv_dtype)
            dsin_all = dsin_all.to(device, dtype=kv_dtype)
        else:
            dcos_all = self.dec_rope_cos.to(kv_dtype)
            dsin_all = self.dec_rope_sin.to(kv_dtype)

        kv_len = self.self_window if self.self_window > 0 else (max_steps + 2)
        self_kvs = [
            (
                torch.zeros((B, self.cfg.n_heads, kv_len, hd), device=device, dtype=kv_dtype),
                torch.zeros((B, self.cfg.n_heads, kv_len, hd), device=device, dtype=kv_dtype),
            )
            for _ in self.dec_blocks
        ]
        enc_kv_idx = torch.arange(N_enc, device=device).view(1, 1, 1, N_enc) if self.cross_window > 0 else None

        cur_toks = [BOS_ID] * M
        cur_slots = [0] * M
        cur_holds = [0] * M
        hold_starts = [[-1, -1, -1, -1] for _ in range(M)]
        consec_skips = [0] * M
        recent_ev: list[list[tuple[int, int]]] = [[] for _ in range(M)]
        finished = [False] * M
        generated: list[list[int]] = [[] for _ in range(M)]
        grammar_cpu = self.action_grammar.detach().cpu()
        codes_idx_cpu = torch.arange(256, dtype=torch.long)
        a_in_false = torch.zeros((B, 1), device=device, dtype=torch.bool)
        a_in_true = torch.ones((B, 1), device=device, dtype=torch.bool)
        acfg_split_m = M if use_audio_cfg_run else 0
        # Pre-slice cross_kvs to M rows when Audio-CFG fast path is active (bottom M rows use null_cross_out)
        if acfg_split_m > 0:
            cross_kvs_active = [
                (ck[:M], cv[:M]) if kv is not None else None
                for kv in cross_kvs
                for ck, cv in ([kv] if kv is not None else [(None, None)])
            ]
            base_cm_active = base_cross_mask[:M] if base_cross_mask is not None else None
        else:
            cross_kvs_active = cross_kvs
            base_cm_active = base_cross_mask
        cm_rows = M if acfg_split_m > 0 else B

        # CUDA Graph fast path for sliding-window ring-KV decoding (v8+): ~7x faster on RTX GPUs!
        cg_graph: torch.cuda.CUDAGraph | None = None
        if use_cuda_graph and device.type == "cuda" and self.self_window > 0:
            D_m = self.cfg.d_model
            H_m = self.cfg.n_heads
            W_s = self.self_window
            d_in_s = torch.zeros((B, 1), device=device, dtype=torch.long)
            s_in_s = torch.zeros((B, 1), device=device, dtype=torch.long)
            h_in_s = torch.zeros((B, 1), device=device, dtype=torch.long)
            a_in_s = torch.zeros((B, 1), device=device, dtype=torch.bool)
            pos_s = torch.zeros((1,), device=device, dtype=torch.long)
            slot_s = torch.zeros((1,), device=device, dtype=torch.long)
            sa_mask_s = torch.zeros((1, 1, 1, W_s), device=device, dtype=torch.bool)
            sa_mask_s[0, 0, 0, 0] = True
            meta_host = torch.zeros((3, B), dtype=torch.long)

            def _graph_step() -> torch.Tensor:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    x = self._build_dec_embed_batched(
                        d_in_s, s_in_s, h_in_s, a_in_s, h_fine, bar_b, alen_b, c_in,
                        audio_drop_batch=audio_drop_batch,
                    ).to(kv_dtype)
                    cos_p = dcos_all[pos_s].view(1, 1, 1, -1)
                    sin_p = dsin_all[pos_s].view(1, 1, 1, -1)
                    dp = (s_in_s // P).clamp(0, N_enc - 1)
                    if self.use_cross_rope and ec_table is not None:
                        dc_p = ec_table[dp].unsqueeze(1)
                        ds_p = es_table[dp].unsqueeze(1)
                    else:
                        dc_p = ds_p = None
                    if self.cross_window > 0 and enc_kv_idx is not None:
                        win_m = (dp[:cm_rows].view(cm_rows, 1, 1, 1) - enc_kv_idx).abs() <= self.cross_window
                        ca_m = win_m if base_cm_active is None else (win_m & base_cm_active)
                    else:
                        ca_m = base_cm_active

                    skips: list[torch.Tensor] = []
                    v0: torch.Tensor | None = None
                    n_half = self.mid_layer_idx
                    for l_idx, blk in enumerate(self.dec_blocks):
                        if l_idx == n_half:
                            x = x + c_mid_u
                        if self.unet_skip_w is not None and l_idx >= n_half and skips:
                            x = x + self.unet_skip_w[l_idx - n_half].to(kv_dtype) * skips.pop()
                        if blk.has_layer_film and c_mod_u is not None:
                            s1, b1, s2, b2 = (c_mod_u + blk.film_bias.to(kv_dtype)).chunk(4, dim=-1)
                            h = F.rms_norm(x, (D_m,)) * (1.0 + s1) + b1
                        else:
                            h = F.rms_norm(x, (D_m,))
                        q, k, v = blk.qkv(h).chunk(3, dim=-1)
                        q = apply_rope_fast(
                            F.rms_norm(q.view(B, 1, H_m, hd).transpose(1, 2), (hd,), blk.q_norm_w.to(kv_dtype)),
                            cos_p, sin_p,
                        )
                        k = apply_rope_fast(
                            F.rms_norm(k.view(B, 1, H_m, hd).transpose(1, 2), (hd,), blk.k_norm_w.to(kv_dtype)),
                            cos_p, sin_p,
                        )
                        v = v.view(B, 1, H_m, hd).transpose(1, 2)
                        if blk.has_v_res and v0 is not None:
                            v = v + blk.v_res_w.to(kv_dtype) * v0
                        kb, vb = self_kvs[l_idx]
                        kb.index_copy_(2, slot_s, k)
                        vb.index_copy_(2, slot_s, v)
                        sa = F.scaled_dot_product_attention(q, kb, vb, attn_mask=sa_mask_s, is_causal=False)
                        x = x + blk.ls1.to(kv_dtype) * blk.o_proj(sa.transpose(1, 2).reshape(B, 1, D_m))

                        if blk.has_cross:
                            ck_l, cv_l = cross_kvs_active[l_idx]  # type: ignore[misc]
                            if acfg_split_m > 0 and blk.null_cross_out is not None:
                                h_c = F.rms_norm(x[:M], (D_m,))
                                cq = blk.cq_proj(h_c).view(M, 1, H_m, hd).transpose(1, 2)
                                cq = F.rms_norm(cq, (hd,), blk.cq_norm_w.to(kv_dtype))
                                if blk.has_cross_rope and dc_p is not None and ds_p is not None:
                                    cq = apply_rope_fast(cq, dc_p[:M], ds_p[:M])
                                ca = F.scaled_dot_product_attention(cq, ck_l, cv_l, attn_mask=ca_m, is_causal=False)
                                ca_c = blk.co_proj(ca.transpose(1, 2).reshape(M, 1, D_m))
                                ca_u = blk.null_cross_out.to(kv_dtype).view(1, 1, D_m).expand(B - M, 1, D_m)
                                ca_proj = torch.cat([ca_c, ca_u], dim=0)
                            else:
                                h_c = F.rms_norm(x, (D_m,))
                                cq = blk.cq_proj(h_c).view(B, 1, H_m, hd).transpose(1, 2)
                                cq = F.rms_norm(cq, (hd,), blk.cq_norm_w.to(kv_dtype))
                                if blk.has_cross_rope and dc_p is not None and ds_p is not None:
                                    cq = apply_rope_fast(cq, dc_p, ds_p)
                                ca = F.scaled_dot_product_attention(cq, ck_l, cv_l, attn_mask=ca_m, is_causal=False)
                                ca_proj = blk.co_proj(ca.transpose(1, 2).reshape(B, 1, D_m))
                                if blk.null_cross_out is not None and audio_drop_batch is not None:
                                    ca_proj = torch.where(
                                        audio_drop_batch.view(B, 1, 1), blk.null_cross_out.to(kv_dtype), ca_proj
                                    )
                            x = x + blk.ls_c.to(kv_dtype) * ca_proj

                        if blk.has_layer_film and c_mod_u is not None:
                            h = F.rms_norm(x, (D_m,)) * (1.0 + s2) + b2
                        else:
                            h = F.rms_norm(x, (D_m,))
                        g, u = blk.w_gate_up(h).chunk(2, dim=-1)
                        x = x + blk.ls2.to(kv_dtype) * blk.w_down(F.silu(g) * u)
                        if blk.is_v0_producer:
                            v0 = v
                        if self.unet_skip_w is not None and l_idx < n_half:
                            skips.append(x)
                    x = F.rms_norm(x, (D_m,)) * (1.0 + out_sc) + out_sh
                    logits = self.out_head(x)[:, 0, :].float()
                if use_cfg:
                    return logits[M:] + guide_scale * (logits[:M] - logits[M:])
                return logits

            try:
                cap_stream = torch.cuda.Stream(device=device)
                cap_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(cap_stream):
                    for _ in range(2):
                        _ = _graph_step()
                torch.cuda.current_stream(device).wait_stream(cap_stream)
                cg_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_graph):
                    logits_out_s = _graph_step()
                # Reset ring KV & mask to pristine state after warmup/capture
                for kb, vb in self_kvs:
                    kb.zero_()
                    vb.zero_()
                sa_mask_s.zero_()
            except Exception:
                cg_graph = None

        def step_decoder_batch(toks_m: list[int], slots_m: list[int], holds_m: list[int], is_act: bool, pos: int) -> torch.Tensor:
            slots_clamped = [min(lens[i] - 1, slots_m[i]) for i in range(M)]
            if use_cfg:
                toks_b = toks_m + toks_m
                slots_b = slots_clamped + slots_clamped
                holds_b = holds_m + holds_m
            else:
                toks_b = toks_m
                slots_b = slots_clamped
                holds_b = holds_m

            if cg_graph is not None:
                meta_host[0] = torch.tensor(toks_b, dtype=torch.long)
                meta_host[1] = torch.tensor(slots_b, dtype=torch.long)
                meta_host[2] = torch.tensor(holds_b, dtype=torch.long)
                d_in_s[:, 0].copy_(meta_host[0], non_blocking=True)
                s_in_s[:, 0].copy_(meta_host[1], non_blocking=True)
                h_in_s[:, 0].copy_(meta_host[2], non_blocking=True)
                a_in_s.fill_(is_act)
                pos_s.fill_(pos)
                slot_s.fill_(pos % self.self_window)
                if pos < self.self_window:
                    sa_mask_s[0, 0, 0, pos] = True
                cg_graph.replay()
                return logits_out_s.cpu()

            meta = torch.tensor([toks_b, slots_b, holds_b], dtype=torch.long).to(device, non_blocking=True)
            d_in = meta[0].unsqueeze(1)
            s_in = meta[1].unsqueeze(1)
            h_in = meta[2].unsqueeze(1)
            a_in = a_in_true if is_act else a_in_false
            cos_p = dcos_all[pos : pos + 1].unsqueeze(0).unsqueeze(0)
            sin_p = dsin_all[pos : pos + 1].unsqueeze(0).unsqueeze(0)

            with torch.autocast(device_type=amp_dev, dtype=amp_dtype, enabled=use_cuda_amp):
                x = self._build_dec_embed_batched(
                    d_in, s_in, h_in, a_in, h_fine, bar_b, alen_b, c_in, audio_drop_batch=audio_drop_batch
                )
                dp = (s_in // P).clamp(0, N_enc - 1)
                if self.use_cross_rope and ec_table is not None:
                    dec_c_cos = ec_table[dp].unsqueeze(1)
                    dec_c_sin = es_table[dp].unsqueeze(1)
                else:
                    dec_c_cos = dec_c_sin = None

                # Slice cross-KV strictly to active local window [lo, hi) in pure Python (0 GPU sync!)
                if self.cross_window > 0 and enc_kv_idx is not None:
                    dp_m = [min(N_enc - 1, s // P) for s in slots_clamped]
                    min_p = min(dp_m)
                    max_p = max(dp_m)
                    lo = max(0, min_p - self.cross_window)
                    hi = min(N_enc, max_p + self.cross_window + 1)
                    base_sl = base_cm_active[:, :, :, lo:hi] if base_cm_active is not None else None
                    if (max_p - lo) <= self.cross_window and ((hi - 1) - min_p) <= self.cross_window:
                        step_cross_mask = base_sl
                    else:
                        win_m = (dp[:cm_rows].view(cm_rows, 1, 1, 1) - enc_kv_idx[:, :, :, lo:hi]).abs() <= self.cross_window
                        step_cross_mask = win_m if base_sl is None else (win_m & base_sl)
                else:
                    lo, hi = 0, N_enc
                    step_cross_mask = base_cm_active

                skips: list[torch.Tensor] = []
                v0: torch.Tensor | None = None
                n_half = self.mid_layer_idx
                for l_idx, blk in enumerate(self.dec_blocks):
                    if l_idx == n_half:
                        x = x + c_mid_u
                    if self.unet_skip_w is not None and l_idx >= n_half and skips:
                        x = x + self.unet_skip_w[l_idx - n_half].to(x.dtype) * skips.pop()
                    if blk.has_cross:
                        ck_full, cv_full = cross_kvs_active[l_idx]  # type: ignore[misc]
                        kv_sl = (ck_full[:, :, lo:hi, :], cv_full[:, :, lo:hi, :]) if (lo > 0 or hi < N_enc) else (ck_full, cv_full)
                        out = blk.forward_step(
                            x, None, cos_p, sin_p, cross_mask=step_cross_mask,
                            self_kv_cache=self_kvs[l_idx], cache_pos=pos,
                            precomputed_cross_kv=kv_sl, v0=v0, c_mod=c_mod_u,
                            dec_c_cos=dec_c_cos, dec_c_sin=dec_c_sin,
                            self_window=self.self_window, audio_drop_batch=audio_drop_batch,
                            audio_cfg_split_m=acfg_split_m,
                        )
                    else:
                        out = blk.forward_step(
                            x, cos_p, sin_p,
                            self_kv_cache=self_kvs[l_idx], cache_pos=pos, v0=v0, c_mod=c_mod_u,
                            self_window=self.self_window,
                        )
                    if blk.is_v0_producer:
                        x, v0 = out
                    else:
                        x = out
                    if self.unet_skip_w is not None and l_idx < n_half:
                        skips.append(x)
                x = F.rms_norm(x, (x.shape[-1],)) * (1.0 + out_sc) + out_sh
                logits = self.out_head(x)[:, 0, :].float()
            if use_cfg:
                logits = logits[M:] + guide_scale * (logits[:M] - logits[M:])
            return logits.cpu()  # [M, V] single sync per step; CPU masking/sampling avoids 20+ tiny CUDA launches!

        def sample_batch_cpu(logits_m: torch.Tensor) -> list[int]:
            if temperature <= 1e-4:
                return logits_m.argmax(dim=-1).tolist()
            scaled = logits_m / max(1e-4, temperature)
            if 0.0 < top_p < 1.0:
                sorted_l, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                probs = F.softmax(sorted_l, dim=-1)
                cdf = torch.cumsum(probs, dim=-1)
                remove = cdf > top_p
                remove[:, 0] = False
                sorted_l = sorted_l.masked_fill(remove, -1e9)
                probs = F.softmax(sorted_l, dim=-1)
                picks = torch.multinomial(probs, num_samples=1)  # [M, 1]
                return sorted_idx.gather(-1, picks).squeeze(-1).tolist()
            probs = F.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()

        pos = 0
        if progress_cb is not None:
            progress_cb(0.0, 0, 0)
        for ev_idx in range(max_events):
            if pos + 2 >= max_steps or all(finished):
                break

            # Step A: TIME token (or EOS)
            logits_t = step_decoder_batch(cur_toks, cur_slots, cur_holds, False, pos)
            pos += 1
            mask_t = torch.full_like(logits_t, -1e9)
            for i in range(M):
                if finished[i]:
                    mask_t[i, EOS_ID] = 0.0
                    continue
                has_valid = False
                Li = lens[i]
                rem = (Li - 1) - cur_slots[i]
                # Block premature EOS until final 8% of song (or end reached) so it never gives up mid-song!
                if (cur_slots[i] >= int(0.92 * Li) or rem <= 0) and cur_holds[i] == 0:
                    mask_t[i, EOS_ID] = 0.0
                    has_valid = True
                if rem >= 0:
                    min_d = 0 if ev_idx == 0 else 1
                    max_d = min(MAX_DELTA, rem)
                    if max_d >= min_d:
                        mask_t[i, TIME_BASE + min_d : TIME_BASE + max_d + 1] = 0.0
                        has_valid = True
                    if rem > MAX_DELTA:
                        # Prevent runaway TIME_SKIP_96 dead gaps during active music!
                        allow_skip = True
                        if consec_skips[i] >= 1:
                            e_arr = song_e1b[0 if shared_audio else i]
                            s0 = cur_slots[i]
                            s1 = min(len(e_arr), s0 + 96)
                            if s1 > s0:
                                mean_e = sum(e_arr[s0:s1]) / (s1 - s0)
                                if mean_e > 0.08:
                                    allow_skip = False
                        if allow_skip:
                            mask_t[i, TIME_SKIP_96] = 0.0
                            has_valid = True
                if not has_valid:
                    mask_t[i, EOS_ID] = 0.0

                # Gentle anti-loop time-delta damping if locked on identical delta + repeating pattern
                if anti_loop and len(recent_ev[i]) >= 12:
                    rec = recent_ev[i]
                    d_last = rec[-1][0]
                    if d_last != TIME_SKIP_96 and all(e[0] == d_last for e in rec[-12:]):
                        # Only damp delta slightly if patterns are ALSO repeating (cycle length 2,3,4,6,8)
                        for cyc in (2, 3, 4, 6, 8):
                            if len(rec) >= 2 * cyc and rec[-cyc:] == rec[-2 * cyc : -cyc]:
                                logits_t[i, d_last] -= 1.0
                                break

            t_toks = sample_batch_cpu(logits_t + mask_t)
            for i in range(M):
                if finished[i]:
                    continue
                tt = t_toks[i]
                if tt == EOS_ID:
                    generated[i].append(EOS_ID)
                    finished[i] = True
                else:
                    delta = MAX_DELTA if tt == TIME_SKIP_96 else (tt - TIME_BASE)
                    cur_slots[i] = min(lens[i] - 1, cur_slots[i] + delta)
                    consec_skips[i] = (consec_skips[i] + 1) if tt == TIME_SKIP_96 else 0
                    generated[i].append(tt)

            if all(finished):
                break

            # Step B: ACTION token at exact new cur_slots
            step_t_in = [EOS_ID if finished[i] else t_toks[i] for i in range(M)]
            logits_a = step_decoder_batch(step_t_in, cur_slots, cur_holds, True, pos)
            pos += 1
            mask_a = torch.full_like(logits_a, -1e9)
            for i in range(M):
                if finished[i] or t_toks[i] == TIME_SKIP_96:
                    mask_a[i, ACTION_NOOP] = 0.0
                    continue
                h_i = cur_holds[i]
                valid_codes = grammar_cpu[h_i].clone()
                if min_ln_slots > 1 and h_i != 0:
                    too_short = [
                        k for k in range(4)
                        if ((h_i >> k) & 1) and hold_starts[i][k] >= 0 and (cur_slots[i] - hold_starts[i][k]) < min_ln_slots
                    ]
                    if too_short:
                        for k in too_short:
                            valid_codes &= (((codes_idx_cpu >> (2 * k)) & 3) != 3)
                        if not valid_codes.any():
                            valid_codes = grammar_cpu[h_i]
                mask_a[i, ACTION_BASE : ACTION_BASE + 256] = torch.where(valid_codes, 0.0, -1e9)

                # Consecutive verbatim cycle anti-loop guard (allows 2 full musical repeats, damps 3rd+!)
                if anti_loop and len(recent_ev[i]) >= 4:
                    rec = recent_ev[i]
                    tt_i = t_toks[i]
                    for cyc in (2, 3, 4, 6, 8):
                        if len(rec) >= 2 * cyc and rec[-cyc:] == rec[-2 * cyc : -cyc]:
                            exp_t, exp_a = rec[-cyc]
                            if tt_i == exp_t:
                                rep_cnt = 2
                                if len(rec) >= 3 * cyc and rec[-2 * cyc : -cyc] == rec[-3 * cyc : -2 * cyc]:
                                    rep_cnt = 3
                                logits_a[i, exp_a] -= (2.2 if rep_cnt == 2 else 4.5)

            a_toks = sample_batch_cpu(logits_a + mask_a)
            for i in range(M):
                if finished[i]:
                    continue
                at = ACTION_NOOP if t_toks[i] == TIME_SKIP_96 else a_toks[i]
                generated[i].append(at)
                if at != ACTION_NOOP:
                    code = at - ACTION_BASE
                    for k in range(4):
                        ak = (code >> (2 * k)) & 3
                        if ak == 2:
                            hold_starts[i][k] = cur_slots[i]
                        elif ak == 3 or ak == 1:
                            hold_starts[i][k] = -1
                    cur_holds[i] = next_hold_mask(cur_holds[i], code)
                    recent_ev[i].append((t_toks[i], at))
                    if len(recent_ev[i]) > 32:
                        recent_ev[i].pop(0)
                cur_toks[i] = at

            if progress_cb is not None and ((ev_idx + 1) % 16 == 0 or all(finished)):
                frac = sum(
                    1.0 if finished[i] else min(0.99, cur_slots[i] / max(1, lens[i] - 1))
                    for i in range(M)
                ) / max(1, M)
                progress_cb(frac, ev_idx + 1, sum(finished))

        if progress_cb is not None:
            progress_cb(1.0, len(generated[0]) // 2 if generated else 0, M)
        return generated

    @torch.inference_mode()
    def generate_ar_candidates(
        self,
        audio: torch.Tensor,        # [1, L, 790]
        sub_beat: torch.Tensor,     # [1, L]
        bar_beat: torch.Tensor,     # [1, L]
        log_bpm: torch.Tensor,      # [1, L]
        *,
        diffs: list[float],
        quality_tier: int = 3,
        source_game: int = 0,
        year_norm: float = 0.85,
        cfg_scale: float = 1.0,
        audio_cfg_scale: float | None = None,
        temperature: float = 0.92,
        top_p: float = 0.94,
        min_ln_slots: int = 4,
        max_events: int = 4096,
        anti_loop: bool = True,
        progress_cb: Any = None,
    ) -> list[list[int]]:
        """Encode 1 song ONCE and decode len(diffs) candidates in parallel (fast Best-of-K!)."""
        songs = [
            {
                "audio": audio[0],
                "sub_beat": sub_beat[0],
                "bar_beat": bar_beat[0],
                "log_bpm": log_bpm[0],
                "diff": float(d),
                "quality_tier": quality_tier,
                "source_game": source_game,
                "year_norm": year_norm,
            }
            for d in diffs
        ]
        return self.generate_ar_batch(
            songs,
            cfg_scale=cfg_scale,
            audio_cfg_scale=audio_cfg_scale,
            temperature=temperature,
            top_p=top_p,
            min_ln_slots=min_ln_slots,
            max_events=max_events,
            shared_audio=True,
            anti_loop=anti_loop,
            progress_cb=progress_cb,
        )

    @torch.inference_mode()
    def generate_ar(
        self,
        audio: torch.Tensor,        # [1, L, 790]
        sub_beat: torch.Tensor,     # [1, L]
        bar_beat: torch.Tensor,     # [1, L]
        log_bpm: torch.Tensor,      # [1, L]
        *,
        diff: float,
        quality_tier: int = 3,
        source_game: int = 0,
        year_norm: float = 0.85,
        cfg_scale: float = 1.0,
        audio_cfg_scale: float | None = None,
        temperature: float = 0.92,
        top_p: float = 0.94,
        min_ln_slots: int = 4,
        max_events: int = 4096,
        anti_loop: bool = True,
        progress_cb: Any = None,
    ) -> list[int]:
        """Single-song convenience wrapper over `generate_ar_batch`."""
        return self.generate_ar_batch(
            [{
                "audio": audio[0],
                "sub_beat": sub_beat[0],
                "bar_beat": bar_beat[0],
                "log_bpm": log_bpm[0],
                "diff": diff,
                "quality_tier": quality_tier,
                "source_game": source_game,
                "year_norm": year_norm,
            }],
            cfg_scale=cfg_scale,
            audio_cfg_scale=audio_cfg_scale,
            temperature=temperature,
            top_p=top_p,
            min_ln_slots=min_ln_slots,
            max_events=max_events,
            anti_loop=anti_loop,
            progress_cb=progress_cb,
        )[0]


# Backward-compatible aliases for legacy imports
QuaverARConfig = CadenceConfig
QuaverAR = CadenceModel
