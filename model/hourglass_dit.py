"""~50M Full-Song Patched Hourglass DiT (Option 4) for 4K Quaver Map Generation.

Architecture:
  - Fine Stem (24 slots/beat): fuses frozen muscriptor-small (768) + 48kHz onset flux (16),
    masked 4K chord token (vocab=257), SubBeatEmb(24), BarBeatEmb(4), and per-slot log(BPM).
  - Packer (Zip): 2x ConvNeXt1D blocks (d=256, k=7, AdaLN) -> saves h_skip ("Shortcut Wire")
    -> overlapping strided Conv1d (stride=6) compressing 24 slots/beat -> 4 tokens/beat.
  - Global Full-Song DiT: 13 layers (d=512, 8 heads, RoPE, QK-Norm, SwiGLU 1536, Flash/MemEff SDPA,
    PixArt-style Shared AdaLN-Single + per-layer offsets, optional gradient checkpointing).
  - Unpacker (Unzip): Linear unpatch (512 -> 6*256, zero checkerboard artifacts) -> fuse h_skip
    -> 2x ConvNeXt1D blocks (d=256, k=7, AdaLN) -> RMSNorm -> Linear(256 -> 257).
  - Includes built-in MDLM training loss helper and ReMDM iterative remasking sampler with CFG
    and adjacent-slot collision guard.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

MASK_TOKEN = 256
VOCAB_SIZE = 257
NUM_STYLE_FEATS = 8


@dataclass
class HourglassDiTConfig:
    audio_dim: int = 784         # 768 (muscriptor-small) + 16 (48kHz onset/energy)
    vocab_size: int = VOCAB_SIZE
    d_fine: int = 256
    d_model: int = 512
    n_layers: int = 13           # ~50.7M total trainable params
    n_heads: int = 8
    d_ff: int = 1536
    patch_size: int = 6          # 24 slots/beat -> 4 tokens/beat
    slots_per_beat: int = 24
    dropout: float = 0.10
    audio_dropout: float = 0.10
    drop_path: float = 0.0       # Stochastic depth across DiT blocks (0.0 = legacy/off, train-only)
    num_creators: int = 201      # 0 = <NULL/OTHER>, 1..200 = top ranked mappers
    num_source_games: int = 0    # 0 = legacy Quaver-only ckpts; 2 = combined (0=Quaver, 1=osu!mania)
    use_ln_cond: bool = True     # False (v6+): model infers LN ratio purely from audio + diff + game
    use_style_cond: bool = True  # False (v6+): model infers chart style purely from audio + diff + game
    use_creator_cond: bool = True  # False (v6+): no mapper ID input (zero train/inference mismatch)
    aux_style_head: bool = False   # True (v6+): train-only song-level LN + style prediction head on DiT pool
    max_dit_len: int = 4096      # up to 1,024 beats (~6+ min)
    use_checkpoint: bool = True
    checkpoint_every: int = 3    # 0 = none, 1 = every block, N = every Nth block


class SinusoidalScalarEmbed(nn.Module):
    """Fourier sinusoidal embedding for continuous scalars (t, diff, ln_ratio, year)."""

    def __init__(self, dim: int = 64, max_period: float = 1000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half, device=x.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = x.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class CondNet(nn.Module):
    """Encodes diffusion mask ratio t + global song conditioning -> c [B, d_model]."""

    def __init__(self, cfg: HourglassDiTConfig):
        super().__init__()
        self.t_sin = SinusoidalScalarEmbed(128, max_period=100.0)
        self.t_mlp = nn.Sequential(
            nn.Linear(128, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        self.use_ln_cond = bool(getattr(cfg, "use_ln_cond", True))
        self.use_style_cond = bool(getattr(cfg, "use_style_cond", True))
        self.use_creator_cond = bool(getattr(cfg, "use_creator_cond", True))
        self.num_source_games = int(getattr(cfg, "num_source_games", 0))

        self.diff_sin = SinusoidalScalarEmbed(64, max_period=50.0)
        cond_in = 64

        if self.use_ln_cond:
            self.ln_sin = SinusoidalScalarEmbed(32, max_period=20.0)
            cond_in += 32
        else:
            self.ln_sin = None

        self.year_proj = nn.Linear(1, 16)
        cond_in += 16

        if self.use_style_cond:
            self.style_proj = nn.Linear(NUM_STYLE_FEATS, 64)
            self.null_style = nn.Parameter(torch.zeros(64))
            cond_in += 64
        else:
            self.style_proj = None
            self.null_style = None

        if self.use_creator_cond:
            self.creator_emb = nn.Embedding(cfg.num_creators, 64)
            cond_in += 64
        else:
            self.creator_emb = None

        if self.num_source_games > 0:
            self.source_emb = nn.Embedding(self.num_source_games, 16)
            cond_in += 16
        else:
            self.source_emb = None

        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.null_cond = nn.Parameter(torch.zeros(cfg.d_model))

        # PixArt-style Shared AdaLN-Single for the global DiT blocks (6 modulations: shift/scale/gate x 2)
        self.shared_adaln_dit = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.d_model, 6 * cfg.d_model),
        )
        # Shared AdaLN for the fine ConvNeXt blocks (3 modulations: shift, scale, gate)
        self.shared_adaln_fine = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.d_model, 3 * cfg.d_fine),
        )

        if self.null_style is not None:
            nn.init.normal_(self.null_style, std=0.02)
        nn.init.normal_(self.null_cond, std=0.02)
        nn.init.zeros_(self.shared_adaln_dit[-1].weight)
        nn.init.zeros_(self.shared_adaln_dit[-1].bias)
        nn.init.zeros_(self.shared_adaln_fine[-1].weight)
        nn.init.zeros_(self.shared_adaln_fine[-1].bias)

    def forward(
        self,
        t: torch.Tensor,                      # [B] in (0, 1]
        diff: torch.Tensor,                   # [B] Quaver diff (0..30)
        ln_ratio: torch.Tensor | None,        # [B] 0..1 (ignored when use_ln_cond=False)
        style_vec: torch.Tensor | None,       # [B, 8] (ignored when use_style_cond=False)
        style_drop_mask: torch.Tensor | None, # [B] bool (ignored when use_style_cond=False)
        year_norm: torch.Tensor,              # [B]
        creator_idx: torch.Tensor | None,     # [B] long (ignored when use_creator_cond=False)
        cond_drop_mask: torch.Tensor,         # [B] bool (True = full CFG drop)
        source_game: torch.Tensor | None = None,  # [B] long (0 = Quaver, 1 = osu!mania)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_emb = self.t_mlp(self.t_sin(t))

        parts = [self.diff_sin(diff / 30.0)]
        if self.ln_sin is not None:
            ln_in = ln_ratio if ln_ratio is not None else torch.full_like(diff, 0.15)
            parts.append(self.ln_sin(ln_in))
        parts.append(self.year_proj(year_norm.float().unsqueeze(-1)))
        if self.style_proj is not None and self.null_style is not None:
            if style_vec is None or style_drop_mask is None:
                s_emb = self.null_style.unsqueeze(0).expand(diff.shape[0], -1)
            else:
                s_emb = self.style_proj(style_vec.float())
                s_emb = torch.where(style_drop_mask.unsqueeze(-1), self.null_style.unsqueeze(0), s_emb)
            parts.append(s_emb)
        if self.creator_emb is not None:
            c_idx = creator_idx if creator_idx is not None else torch.zeros(diff.shape[0], device=diff.device, dtype=torch.long)
            parts.append(self.creator_emb(c_idx))
        if self.source_emb is not None:
            if source_game is None:
                sg = torch.zeros(diff.shape[0], device=diff.device, dtype=torch.long)
            else:
                sg = source_game.to(device=diff.device, dtype=torch.long)
            parts.append(self.source_emb(sg))

        song_emb = self.cond_mlp(torch.cat(parts, dim=-1))
        song_emb = torch.where(cond_drop_mask.unsqueeze(-1), self.null_cond.unsqueeze(0), song_emb)

        c = t_emb + song_emb
        dit_mod = self.shared_adaln_dit(c)    # [B, 6 * d_model]
        fine_mod = self.shared_adaln_fine(c)  # [B, 3 * d_fine]
        return c, dit_mod, fine_mod


class ConvNeXt1DBlock(nn.Module):
    """Local 1/24-beat overlapping ConvNeXt block modulated by Shared AdaLN + per-block offset."""

    def __init__(self, dim: int, kernel_size: int = 7, mult: int = 2, dropout: float = 0.05):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.drop = nn.Dropout(dropout)
        # Per-block AdaLN bias offset: (shift, scale, gate)
        self.adaln_offset = nn.Parameter(torch.zeros(1, 3 * dim))

    def forward(self, x: torch.Tensor, fine_mod: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], fine_mod: [B, 3*D]
        mod = fine_mod + self.adaln_offset
        shift, scale, gate = mod.chunk(3, dim=-1)

        h = F.rms_norm(x, (x.shape[-1],))
        h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(self.drop(F.silu(self.pw1(h))))
        return x + gate.unsqueeze(1) * h


def precompute_rope(max_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [max_len, half]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, N, D], cos/sin: [N, D/2]
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def _drop_path(x: torch.Tensor, keep_prob: torch.Tensor, training: bool) -> torch.Tensor:
    if not training:
        return x
    mask = (torch.rand((x.shape[0], 1, 1), dtype=torch.float32, device=x.device) < keep_prob).to(x.dtype)
    return x * (mask / keep_prob.to(x.dtype))


class DiTBlock(nn.Module):
    """Full-song bidirectional DiT block with RoPE, QK-Norm, SwiGLU, and Shared AdaLN-Single."""

    def __init__(self, dim: int, n_heads: int, d_ff: int, dropout: float = 0.10, drop_path: float = 0.0, use_drop_path: bool = False):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout
        self.use_drop_path = bool(use_drop_path or drop_path > 0.0)
        self.register_buffer("dp_keep_prob", torch.tensor(max(1e-4, 1.0 - float(drop_path)), dtype=torch.float32), persistent=False)

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))

        # SwiGLU FFN
        self.w_gate_up = nn.Linear(dim, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, dim, bias=False)

        self.resid_drop = nn.Dropout(dropout)
        # Per-layer AdaLN-Single bias offsets: [shift_a, scale_a, gate_a, shift_f, scale_f, gate_f]
        self.adaln_offset = nn.Parameter(torch.zeros(1, 6 * dim))

    def forward(
        self,
        x: torch.Tensor,
        dit_mod: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        mod = dit_mod + self.adaln_offset
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)

        # --- Self-Attention ---
        h = F.rms_norm(x, (D,))
        h = h * (1.0 + scale_a.unsqueeze(1)) + shift_a.unsqueeze(1)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        q = F.rms_norm(q, (self.head_dim,), self.q_norm_w.to(q.dtype))
        k = F.rms_norm(k, (self.head_dim,), self.k_norm_w.to(k.dtype))
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, D)
        delta_a = gate_a.unsqueeze(1) * self.resid_drop(self.o_proj(attn_out))
        x = x + (_drop_path(delta_a, self.dp_keep_prob, self.training) if self.use_drop_path else delta_a)

        # --- SwiGLU FFN ---
        h = F.rms_norm(x, (D,))
        h = h * (1.0 + scale_f.unsqueeze(1)) + shift_f.unsqueeze(1)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        ffn_out = self.w_down(self.resid_drop(F.silu(gate) * up))
        delta_f = gate_f.unsqueeze(1) * self.resid_drop(ffn_out)
        x = x + (_drop_path(delta_f, self.dp_keep_prob, self.training) if self.use_drop_path else delta_f)
        return x


class HourglassQuaverDiT(nn.Module):
    """~50M Full-Song Patched Hourglass DiT for 4K Quaver chart generation."""

    def __init__(self, cfg: HourglassDiTConfig):
        super().__init__()
        self.cfg = cfg

        # Conditioning
        self.cond_net = CondNet(cfg)

        # Fine-resolution stem (24 slots/beat)
        self.audio_proj = nn.Linear(cfg.audio_dim, cfg.d_fine)
        self.audio_drop = nn.Dropout(cfg.audio_dropout)
        self.chart_emb = nn.Embedding(cfg.vocab_size, cfg.d_fine)
        self.sub_beat_emb = nn.Embedding(cfg.slots_per_beat, cfg.d_fine)
        self.bar_beat_emb = nn.Embedding(4, cfg.d_fine)
        self.bpm_proj = nn.Linear(1, cfg.d_fine)

        # Packer (Zip: 24 slots/beat -> 4 tokens/beat)
        self.enc_conv = nn.ModuleList([
            ConvNeXt1DBlock(cfg.d_fine, kernel_size=7, mult=2, dropout=cfg.dropout * 0.5)
            for _ in range(2)
        ])
        self.downsample = nn.Conv1d(
            cfg.d_fine, cfg.d_model, kernel_size=cfg.patch_size + 2, stride=cfg.patch_size, padding=1
        )

        # Global Full-Song DiT Backbone (linearly ramped stochastic depth if drop_path > 0)
        dp_max = float(getattr(cfg, "drop_path", 0.0))
        self.blocks = nn.ModuleList([
            DiTBlock(
                cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout,
                drop_path=(dp_max * idx / max(1, cfg.n_layers - 1)) if dp_max > 0.0 else 0.0,
                use_drop_path=(dp_max > 0.0),
            )
            for idx in range(cfg.n_layers)
        ])

        # Unpacker (Unzip: 4 tokens/beat -> 24 slots/beat) + Shortcut Wire skip fusion
        self.unpatch = nn.Linear(cfg.d_model, cfg.patch_size * cfg.d_fine)
        self.skip_fuse = nn.Linear(2 * cfg.d_fine, cfg.d_fine)
        self.dec_conv = nn.ModuleList([
            ConvNeXt1DBlock(cfg.d_fine, kernel_size=7, mult=2, dropout=cfg.dropout * 0.5)
            for _ in range(2)
        ])
        self.out_head = nn.Linear(cfg.d_fine, cfg.vocab_size)
        if bool(getattr(cfg, "aux_style_head", False)):
            # Train-only song-level LN ratio + 8-dim style predictor from global DiT pooled features
            self.aux_style_mlp = nn.Sequential(
                nn.Linear(cfg.d_model, 128),
                nn.SiLU(),
                nn.Linear(128, 1 + NUM_STYLE_FEATS),
            )
        else:
            self.aux_style_mlp = None

        cos, sin = precompute_rope(cfg.max_dit_len, cfg.d_model // cfg.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Conv1d):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Re-zero Shared AdaLN projections, but give per-block gate offsets small LayerScale (0.1)
        # and keep out_head at std=0.02 so 100% of layers get live gradients immediately on step 0!
        nn.init.zeros_(self.cond_net.shared_adaln_dit[-1].weight)
        nn.init.zeros_(self.cond_net.shared_adaln_dit[-1].bias)
        nn.init.zeros_(self.cond_net.shared_adaln_fine[-1].weight)
        nn.init.zeros_(self.cond_net.shared_adaln_fine[-1].bias)
        for blk in self.blocks:
            with torch.no_grad():
                d = self.cfg.d_model
                blk.adaln_offset[:, 2 * d : 3 * d].fill_(0.1)
                blk.adaln_offset[:, 5 * d : 6 * d].fill_(0.1)
        for blk in list(self.enc_conv) + list(self.dec_conv):
            with torch.no_grad():
                df = self.cfg.d_fine
                blk.adaln_offset[:, 2 * df : 3 * df].fill_(0.1)

    def count_parameters(self) -> tuple[int, int, int]:
        muon_p, adam_p = self.split_param_groups()
        n_muon = sum(p.numel() for p in muon_p)
        n_adam = sum(p.numel() for p in adam_p)
        return n_muon + n_adam, n_muon, n_adam

    def split_param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Partition parameters: 2D hidden Transformer/MLP matrices -> Muon; rest -> AdamW."""
        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_2d_hidden = (
                p.ndim == 2
                and not name.startswith("cond_net.")
                and not name.startswith("out_head.")
                and not name.startswith("aux_style_mlp.")
                and "emb" not in name
                and "adaln" not in name
            )
            if is_2d_hidden:
                muon_params.append(p)
            else:
                adam_params.append(p)
        return muon_params, adam_params

    def forward(
        self,
        audio: torch.Tensor,            # [B, L, 784]
        z_t: torch.Tensor,              # [B, L] long (0..256)
        sub_beat: torch.Tensor,         # [B, L] long (0..23)
        bar_beat: torch.Tensor,         # [B, L] long (0..3)
        log_bpm: torch.Tensor,          # [B, L] float (normalized log(bpm/140))
        valid_mask: torch.Tensor,       # [B, L] bool (True = real slot, False = pad)
        t: torch.Tensor,                # [B] float
        diff: torch.Tensor,             # [B] float
        ln_ratio: torch.Tensor,         # [B] float
        style_vec: torch.Tensor,        # [B, 8] float
        style_drop_mask: torch.Tensor,  # [B] bool
        year_norm: torch.Tensor,        # [B] float
        creator_idx: torch.Tensor,      # [B] long
        cond_drop_mask: torch.Tensor,   # [B] bool
        mask_for_head: torch.Tensor | None = None,  # optional [B, L] bool: run out_head ONLY on masked slots!
        source_game: torch.Tensor | None = None,    # optional [B] long (0=Quaver, 1=osu!mania)
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        B, L, _ = audio.shape
        P = self.cfg.patch_size
        assert L % P == 0, f"Sequence length {L} must be divisible by patch_size {P}"
        N = L // P

        _, dit_mod, fine_mod = self.cond_net(
            t, diff, ln_ratio, style_vec, style_drop_mask, year_norm, creator_idx, cond_drop_mask,
            source_game=source_game,
        )

        # 1. Fine Stem (with light audio feature dropout for regularization)
        h = (
            self.audio_drop(self.audio_proj(audio))
            + self.chart_emb(z_t)
            + self.sub_beat_emb(sub_beat)
            + self.bar_beat_emb(bar_beat)
            + self.bpm_proj(log_bpm.unsqueeze(-1))
        )
        h = F.rms_norm(h, (h.shape[-1],))
        h = h * valid_mask.unsqueeze(-1).to(h.dtype)

        # 2. Packer (Local ConvNeXt + Save Shortcut Wire h_skip + Strided Downsample)
        for blk in self.enc_conv:
            h = blk(h, fine_mod)
        h_skip = h  # [B, L, d_fine]
        x = self.downsample(h.transpose(1, 2)).transpose(1, 2)  # [B, N, d_model]

        # Build patch-level padding mask only when padding exists (keeps FlashAttention-2 fast path!)
        patch_valid = valid_mask.view(B, N, P).any(dim=-1)  # [B, N]
        if patch_valid.all():
            attn_mask = None
        else:
            # Bool mask [B, 1, 1, N]: True = attend, False = masked out
            attn_mask = patch_valid[:, None, None, :]

        if N > self.rope_cos.shape[0]:
            cos, sin = precompute_rope(N, self.cfg.d_model // self.cfg.n_heads)
            cos, sin = cos.to(x.device), sin.to(x.device)
        else:
            cos, sin = self.rope_cos[:N], self.rope_sin[:N]

        # 3. Global Full-Song DiT Backbone (with selective gradient checkpointing)
        ckpt_every = self.cfg.checkpoint_every if self.cfg.use_checkpoint else 0
        for layer_idx, blk in enumerate(self.blocks):
            if self.training and ckpt_every > 0 and (layer_idx % ckpt_every == 0):
                x = checkpoint(blk, x, dit_mod, cos, sin, attn_mask, use_reentrant=False)
            else:
                x = blk(x, dit_mod, cos, sin, attn_mask)

        # 4. Unpacker (Linear Unpatch + Shortcut Wire Skip Fusion + Local ConvNeXt + Head)
        x = F.rms_norm(x, (x.shape[-1],))
        aux_pred: torch.Tensor | None = None
        if return_aux and self.aux_style_mlp is not None:
            pw = patch_valid.unsqueeze(-1).to(x.dtype)
            x_pool = (x * pw).sum(dim=1) / pw.sum(dim=1).clamp(min=1.0)
            aux_pred = self.aux_style_mlp(x_pool)  # [B, 9]: [ln_logit, style_vec(8)]
        h_up = self.unpatch(x).view(B, L, self.cfg.d_fine)
        h = self.skip_fuse(torch.cat([h_up, h_skip], dim=-1))
        for blk in self.dec_conv:
            h = blk(h, fine_mod)
        h = F.rms_norm(h, (h.shape[-1],))
        logits = self.out_head(h[mask_for_head]) if mask_for_head is not None else self.out_head(h)
        if return_aux:
            return logits, aux_pred
        return logits

    @torch.inference_mode()
    def sample_remdm(
        self,
        audio: torch.Tensor,            # [1, L, 784]
        sub_beat: torch.Tensor,         # [1, L]
        bar_beat: torch.Tensor,         # [1, L]
        log_bpm: torch.Tensor,          # [1, L]
        diff: float,
        ln_ratio: float | None = 0.15,
        style_vec: torch.Tensor | None = None,
        year_norm: float = 0.85,        # ~2025 modern Quaver meta
        creator_idx: int = 0,
        source_game: int = 0,           # 0 = Quaver style (default), 1 = osu!mania style
        steps: int = 32,
        cfg_scale: float = 1.5,
        temperature: float = 0.80,
        remask_prob: float = 0.08,
        collision_guard: bool = True,
        fixed_tokens: torch.Tensor | None = None,  # optional inpainting/outpainting [1, L] (-1 = generate)
    ) -> torch.Tensor:
        """
        Exact MDLM + uniform-random ReMDM sampler with CFG.
        Uses uniform-random unmasking/remasking (matching the MDLM training mask distribution)
        so high-confidence LN_body neighbors never snowball into runaway LN artifacts.
        """
        device = audio.device
        B, L, _ = audio.shape
        assert B == 1

        z = torch.full((1, L), MASK_TOKEN, device=device, dtype=torch.long)
        locked = torch.zeros((1, L), device=device, dtype=torch.bool)
        if fixed_tokens is not None:
            is_fixed = fixed_tokens >= 0
            z = torch.where(is_fixed, fixed_tokens, z)
            locked = is_fixed

        valid_mask = torch.ones((1, L), device=device, dtype=torch.bool)
        diff_t = torch.tensor([diff], device=device, dtype=torch.float32)
        ln_t = torch.tensor([0.15 if ln_ratio is None else ln_ratio], device=device, dtype=torch.float32)
        year_t = torch.tensor([year_norm], device=device, dtype=torch.float32)
        creator_t = torch.tensor([creator_idx], device=device, dtype=torch.long)
        source_t = torch.tensor([source_game], device=device, dtype=torch.long)

        if style_vec is None:
            style_t = torch.zeros((1, NUM_STYLE_FEATS), device=device, dtype=torch.float32)
            style_drop = torch.tensor([True], device=device, dtype=torch.bool)
        else:
            style_t = style_vec.to(device=device, dtype=torch.float32).view(1, NUM_STYLE_FEATS)
            style_drop = torch.tensor([False], device=device, dtype=torch.bool)

        # Prepare batched CFG inputs (cond + uncond) if cfg_scale != 1.0
        use_cfg = abs(cfg_scale - 1.0) > 1e-4
        if use_cfg:
            audio_in = audio.repeat(2, 1, 1)
            sub_in = sub_beat.repeat(2, 1)
            bar_in = bar_beat.repeat(2, 1)
            bpm_in = log_bpm.repeat(2, 1)
            val_in = valid_mask.repeat(2, 1)
            diff_in = diff_t.repeat(2)
            ln_in = ln_t.repeat(2)
            style_in = style_t.repeat(2, 1)
            sdrop_in = torch.cat([style_drop, torch.tensor([True], device=device)])
            year_in = year_t.repeat(2)
            cre_in = creator_t.repeat(2)
            src_in = source_t.repeat(2)
            cdrop_in = torch.tensor([False, True], device=device, dtype=torch.bool)
        else:
            cdrop_in = torch.tensor([False], device=device, dtype=torch.bool)

        # Precompute lookup: does token have a tap (1) or LN_head (2) onset in each lane? (for onset collision guard)
        onset_lane_mask = None
        if collision_guard:
            # 4-bit mask per token: bit k is 1 iff lane k has state 1 (tap) or 2 (LN_head)
            lut = [0] * VOCAB_SIZE
            for tok in range(256):
                bm = 0
                for k in range(4):
                    st = (tok >> (2 * k)) & 0x3
                    if st == 1 or st == 2:
                        bm |= (1 << k)
                lut[tok] = bm
            onset_lane_mask = torch.tensor(lut, device=device, dtype=torch.long)

        unlocked = ~locked[0]
        gen_total = max(1, int(unlocked.sum().item()))

        for step in range(steps):
            frac = step / steps
            next_frac = (step + 1) / steps
            is_masked = (z[0] == MASK_TOKEN) & unlocked
            cur_mask_ratio = float(is_masked.sum().item()) / gen_total
            t_in = max(0.05, cur_mask_ratio)
            target_mask_ratio = 0.0 if step == steps - 1 else (1.0 - next_frac)

            t_val = torch.tensor([t_in], device=device, dtype=torch.float32)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if use_cfg:
                    logits_2 = self(
                        audio_in, z.repeat(2, 1), sub_in, bar_in, bpm_in, val_in,
                        t_val.repeat(2), diff_in, ln_in, style_in, sdrop_in, year_in, cre_in, cdrop_in,
                        source_game=src_in,
                    )
                    logits = logits_2[1:2] + cfg_scale * (logits_2[0:1] - logits_2[1:2])
                else:
                    logits = self(
                        audio, z, sub_beat, bar_beat, log_bpm, valid_mask,
                        t_val, diff_t, ln_t, style_t, style_drop, year_t, creator_t, cdrop_in,
                        source_game=source_t,
                    )

            logits = logits.float()
            logits[..., MASK_TOKEN] = -1e9  # never predict [MASK]

            # Gently anneal temperature over steps (exploratory early, crisp late)
            step_temp = max(0.08, temperature * (1.0 - 0.35 * frac))
            probs = F.softmax(logits[0] / step_temp, dim=-1)  # [L, 257]
            sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)  # [L]

            if step == steps - 1:
                z[0] = torch.where(is_masked, sampled, z[0])
                break

            # Exact MDLM uniform-random unmasking + optional uniform-random ReMDM polishing!
            remask_active = remask_prob > 0.0 and (0.15 <= frac <= 0.80)
            if remask_active:
                unmasked_unlocked = (~is_masked) & unlocked
                cur_unmasked_ratio = float(unmasked_unlocked.sum().item()) / gen_total
                remask_draw = unmasked_unlocked & (torch.rand(L, device=device) < remask_prob)
                p_unmask = min(
                    1.0,
                    max(0.0, (cur_mask_ratio - target_mask_ratio + remask_prob * cur_unmasked_ratio) / max(1e-5, cur_mask_ratio)),
                )
            else:
                remask_draw = torch.zeros(L, device=device, dtype=torch.bool)
                p_unmask = min(1.0, max(0.0, (cur_mask_ratio - target_mask_ratio) / max(1e-5, cur_mask_ratio)))

            unmask_draw = is_masked & (torch.rand(L, device=device) < p_unmask)

            # Onset collision guard: if two adjacent 1/24 slots unmask a same-lane tap/LN_head simultaneously,
            # keep the second masked for the next step (never interferes with contiguous LN_body runs!)
            if onset_lane_mask is not None and unmask_draw.any():
                onsets = onset_lane_mask[sampled]
                adj_conflict = (
                    unmask_draw[1:]
                    & unmask_draw[:-1]
                    & ((onsets[1:] & onsets[:-1]) != 0)
                )
                if adj_conflict.any():
                    unmask_draw[1:] = unmask_draw[1:] & (~adj_conflict)

            z_next = torch.where(unmask_draw, sampled, z[0])
            z[0] = torch.where(remask_draw, torch.full_like(z_next, MASK_TOKEN), z_next)

        return z
