"""High-throughput shape-batched Muon optimizer & foreach EMA for QuaverAR.

Groups equal-shape (and transpose-equivalent) 2D Transformer weight matrices into single
contiguous 3D stacks so Newton-Schulz orthogonalization executes via batched `torch.bmm`
Tensor Core kernels instead of 60+ tiny sequential Python GEMMs.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import torch
import torch.nn as nn

# Standard Keller Jordan 5-step quintic coefficients
_KJ_COEFFS_5 = [(3.4445, -4.7750, 2.0315)] * 5

# Polar Express optimal per-iteration quintic coefficients (3-step and 4-step variants)
# Achieves tight [0.7, 1.3] singular-value spectral clamping in fewer bmm iterations.
_PE_COEFFS_3 = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
]
_PE_COEFFS_4 = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
]


@torch.no_grad()
def batched_newton_schulz(G: torch.Tensor, ns_steps: int = 4) -> torch.Tensor:
    """Orthogonalize a [K, M, N] batch of 2D matrices (with M <= N) in BF16 via `torch.bmm`."""
    X = G.to(torch.bfloat16)
    norms = X.flatten(1).norm(dim=1).clamp_min(1e-7).view(-1, 1, 1)
    X = X / norms
    if ns_steps == 3:
        coeffs = _PE_COEFFS_3
        X = X * (1.0 / 1.01)
    elif ns_steps == 4:
        coeffs = _PE_COEFFS_4
        X = X * (1.0 / 1.01)
    else:
        coeffs = _KJ_COEFFS_5[:ns_steps]
    for a, b, c in coeffs:
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    return X


class FastBatchedMuon(torch.optim.Optimizer):
    """Drop-in shape-batched Muon optimizer (match_rms_adamw scaling, full state_dict support)."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1.5e-3,
        weight_decay: float = 0.05,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 4,
        compile_ns: bool = False,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)
        self._buckets_built = False
        self._buckets: list[dict[str, Any]] = []
        self._ns_fn = torch.compile(batched_newton_schulz, dynamic=True) if compile_ns else batched_newton_schulz

    def _build_buckets(self) -> None:
        self._buckets.clear()
        for gi, group in enumerate(self.param_groups):
            # Canonicalize (R, C) -> (min(R, C), max(R, C)) so (1536, 512) & (512, 1536) share 1 bmm!
            by_canon: dict[tuple[int, int], list[tuple[nn.Parameter, bool]]] = defaultdict(list)
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"FastBatchedMuon expects 2D params, got shape {tuple(p.shape)}")
                r, c = p.shape
                if r > c:
                    by_canon[(c, r)].append((p, True))
                else:
                    by_canon[(r, c)].append((p, False))

            for (m_dim, n_dim), items in by_canon.items():
                plist = [p for p, _ in items]
                trans_flags = [t for _, t in items]
                # Initialize momentum buffers in canonical [K, m_dim, n_dim] layout
                dev = plist[0].device
                dt = plist[0].dtype
                buf = torch.zeros((len(plist), m_dim, n_dim), device=dev, dtype=dt)
                # Populate from per-param state if loaded via load_state_dict
                for idx, (p, tr) in enumerate(items):
                    st = self.state.get(p)
                    if st and "momentum_buffer" in st:
                        mb = st["momentum_buffer"].to(device=dev, dtype=dt)
                        buf[idx].copy_(mb.transpose(0, 1) if tr else mb)
                self._buckets.append({
                    "group_idx": gi,
                    "m": m_dim,
                    "n": n_dim,
                    "params": plist,
                    "trans": trans_flags,
                    "buf": buf,
                    "adj_scale": 0.2 * (max(m_dim, n_dim) ** 0.5),
                })
        self._buckets_built = True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not self._buckets_built:
            self._build_buckets()

        for b in self._buckets:
            group = self.param_groups[b["group_idx"]]
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])

            plist: list[nn.Parameter] = b["params"]
            trans_flags: list[bool] = b["trans"]
            if plist[0].grad is None:
                continue

            # Stack canonicalized grads [K, m, n] where m <= n
            g_list = [
                (p.grad.transpose(0, 1) if tr else p.grad)
                for p, tr in zip(plist, trans_flags)
            ]
            g_stack = torch.stack(g_list, dim=0)
            buf: torch.Tensor = b["buf"]
            buf.lerp_(g_stack, 1.0 - beta)
            upd = g_stack.lerp(buf, beta) if nesterov else buf
            orth = self._ns_fn(upd, ns_steps=ns_steps).to(plist[0].dtype)

            adj_lr = lr * b["adj_scale"]
            if wd != 0.0:
                torch._foreach_mul_(plist, 1.0 - lr * wd)
            orth_list = [
                (orth[i].transpose(0, 1) if tr else orth[i])
                for i, tr in enumerate(trans_flags)
            ]
            torch._foreach_add_(plist, orth_list, alpha=-adj_lr)
        return loss

    def state_dict(self) -> dict[str, Any]:
        # Sync canonical bucket buffers back into standard per-parameter state before serializing
        if self._buckets_built:
            for b in self._buckets:
                buf = b["buf"]
                for i, (p, tr) in enumerate(zip(b["params"], b["trans"])):
                    self.state[p]["momentum_buffer"] = (buf[i].transpose(0, 1) if tr else buf[i]).contiguous()
        return super().state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._buckets_built = False


class FastEMA:
    """Zero-overhead foreach EMA updater with optional stride (`update_every`) exact decay adjustment."""

    def __init__(self, ema_model: nn.Module, model: nn.Module, update_every: int = 4):
        self.ema_params = [p for p in ema_model.parameters()]
        self.mod_params = [p for p in model.parameters()]
        self.ema_bufs = [b for b in ema_model.buffers()]
        self.mod_bufs = [b for b in model.buffers()]
        self.update_every = max(1, int(update_every))

    @torch.no_grad()
    def update(self, step: int, decay: float, force: bool = False) -> None:
        if not force and (step % self.update_every != 0):
            return
        eff_decay = decay if force else (decay ** self.update_every)
        torch._foreach_lerp_(self.ema_params, self.mod_params, 1.0 - eff_decay)
        for eb, mb in zip(self.ema_bufs, self.mod_bufs):
            if eb.shape == mb.shape and eb.dtype == mb.dtype:
                eb.copy_(mb)
