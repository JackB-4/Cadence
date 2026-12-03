"""Self-contained multi-device audio feature extractor (NVIDIA CUDA, AMD ROCm/DirectML, & CPU).

Extracts the exact 784-dim 100 Hz representation expected by QuaverAR v8:
  - [0:768]   frozen `muscriptor-small` causal audio Transformer (5.0s windows, 2.5s stride)
  - [768:784] 48 kHz 8-band log-energy + 8-band positive spectral-flux onsets
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

SR_HI = 48_000
HOP_HI = 480          # exact 100.000 Hz (10.0 ms)
N_FFT_HI = 2048

SR_MS = 16_000
HOP_MS = 160          # exact 100.000 Hz (10.0 ms)
SEG_S = 5.0
STRIDE_S = 2.5
SEG_SAMPLES = int(SEG_S * SR_MS)          # 80,000
STRIDE_SAMPLES = int(STRIDE_S * SR_MS)    # 40,000
SEG_FRAMES = int(SEG_S * 100)             # 500
STRIDE_FRAMES = int(STRIDE_S * 100)       # 250


def detect_compute_device(preferred: str = "auto") -> tuple[torch.device, dict[str, Any]]:
    """Detect best available accelerator across NVIDIA CUDA, AMD ROCm, AMD DirectML, and CPU."""
    pref = (preferred or "auto").strip().lower()

    if pref in ("auto", "cuda", "rocm", "gpu") and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        is_rocm = bool(getattr(torch.version, "hip", None))
        kind = "rocm" if is_rocm else "cuda"
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        return torch.device("cuda"), {
            "kind": kind,
            "name": name,
            "vram_gb": vram_gb,
            "dtype": "bfloat16" if bf16_ok else "float16",
            "fast_candidates": 4,
            "label": f"{'AMD ROCm' if is_rocm else 'NVIDIA CUDA'} · {name} ({vram_gb} GB)",
        }

    if pref in ("auto", "dml", "directml", "amd", "gpu"):
        try:
            import torch_directml  # type: ignore[import-not-found]
            dml_dev = torch_directml.device()
            dml_name = torch_directml.device_name(0) if hasattr(torch_directml, "device_name") else "AMD / DirectML GPU"
            return dml_dev, {
                "kind": "directml",
                "name": dml_name,
                "vram_gb": None,
                "dtype": "float32",
                "fast_candidates": 2,
                "label": f"DirectML GPU · {dml_name}",
            }
        except Exception:
            pass

    # Optimized CPU fallback
    phys = max(1, (os.cpu_count() or 4) // 2)
    try:
        torch.set_num_threads(phys)
    except Exception:
        pass
    return torch.device("cpu"), {
        "kind": "cpu",
        "name": f"CPU ({phys} threads)",
        "vram_gb": None,
        "dtype": "float32",
        "fast_candidates": 2,
        "label": f"Optimized CPU ({phys} threads)",
    }


def build_log_band_matrix(device: torch.device) -> torch.Tensor:
    """8 log-spaced frequency bands from 30 Hz to 20,000 Hz -> [n_freqs, 8] weights."""
    n_freqs = N_FFT_HI // 2 + 1
    freqs = torch.linspace(0.0, SR_HI / 2.0, n_freqs, device=device)
    edges = torch.logspace(math.log10(30.0), math.log10(20_000.0), 9, device=device)
    mat = torch.zeros((n_freqs, 8), device=device, dtype=torch.float32)
    for b in range(8):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        cnt = mask.sum().clamp(min=1)
        mat[mask, b] = 1.0 / cnt
    return mat


@torch.inference_mode()
def compute_48k_onset_features(
    wav_48k: torch.Tensor,
    window: torch.Tensor,
    band_mat: torch.Tensor,
) -> torch.Tensor:
    """Compute 16-dim 100 Hz features from 48 kHz mono waveform (safe on CUDA, DirectML, and CPU)."""
    # DirectML does not support complex STFT; run STFT on CPU when needed (takes ~80ms for a full song).
    orig_dev = wav_48k.device
    work_dev = orig_dev if orig_dev.type in ("cuda", "cpu") else torch.device("cpu")
    w_in = wav_48k.to(work_dev, dtype=torch.float32)
    win_in = window.to(work_dev, dtype=torch.float32)
    bm_in = band_mat.to(work_dev, dtype=torch.float32)

    spec = torch.stft(
        w_in,
        n_fft=N_FFT_HI,
        hop_length=HOP_HI,
        win_length=N_FFT_HI,
        window=win_in,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    ).abs()
    log_spec = torch.log1p(spec * 10.0)
    band_energy = torch.matmul(log_spec.transpose(0, 1), bm_in)
    diff = torch.zeros_like(log_spec)
    diff[:, 1:] = torch.clamp(log_spec[:, 1:] - log_spec[:, :-1], min=0.0)
    band_flux = torch.matmul(diff.transpose(0, 1), bm_in)
    feats = torch.cat([band_energy, band_flux], dim=-1)
    mean = feats.mean(dim=0, keepdim=True)
    std = feats.std(dim=0, keepdim=True).clamp(min=1e-4)
    feats = ((feats - mean) / std).clamp(-10.0, 10.0)
    out_dt = torch.float16 if orig_dev.type == "cuda" else torch.float32
    return feats.to(device=orig_dev, dtype=out_dt)


@torch.inference_mode()
def extract_muscriptor_song(
    wav_16k_np: np.ndarray,
    lm_model: Any,
    chunk_batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Run frozen muscriptor-small audio-prefix Transformer on overlapping 5.0s chunks (stride 2.5s)."""
    n_samples = len(wav_16k_np)
    n_frames_total = int(math.ceil(n_samples / HOP_MS))
    use_cuda_bf16 = (device.type == "cuda") and bool(torch.cuda.is_bf16_supported())
    use_cuda_fp16 = (device.type == "cuda") and (not use_cuda_bf16)
    amp_dt = torch.bfloat16 if use_cuda_bf16 else (torch.float16 if use_cuda_fp16 else torch.float32)

    if n_frames_total <= 0:
        return torch.zeros((1, lm_model.dim), device=device, dtype=amp_dt)

    starts: list[int] = [0]
    pos = STRIDE_SAMPLES
    while pos + STRIDE_SAMPLES < n_samples:
        starts.append(pos)
        pos += STRIDE_SAMPLES

    n_chunks = len(starts)
    chunks_np = np.zeros((n_chunks, 1, SEG_SAMPLES), dtype=np.float32)
    for idx, st in enumerate(starts):
        seg = wav_16k_np[st : st + SEG_SAMPLES]
        chunks_np[idx, 0, : len(seg)] = seg

    mel_cond = lm_model.condition_provider.conditioners["self_wav"]
    out_chunks: list[torch.Tensor] = []

    for b0 in range(0, n_chunks, chunk_batch_size):
        b_wav_cpu = torch.from_numpy(chunks_np[b0 : b0 + chunk_batch_size])
        # Mel spectrogram uses complex STFT internally; keep on CPU for DirectML, then move to device
        if device.type in ("cuda", "cpu"):
            b_wav = b_wav_cpu.to(device, non_blocking=(device.type == "cuda"))
            mel = mel_cond.mel_spec_transform(b_wav)
        else:
            mel_cond.mel_spec_transform.to("cpu")
            mel = mel_cond.mel_spec_transform(b_wav_cpu).to(device)
        mel = mel.squeeze(1).transpose(1, 2)
        if mel_cond.log_scale:
            mel = torch.log(mel + mel_cond.eps)
        emb = mel_cond.output_proj(mel)

        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dt):
                h = lm_model.transformer(emb.to(amp_dt), model_state=None)
                h = lm_model.out_norm(h)
        else:
            h = lm_model.transformer(emb.float(), model_state=None)
            h = lm_model.out_norm(h)
        out_chunks.append(h[:, :SEG_FRAMES, :])

    all_h = torch.cat(out_chunks, dim=0)
    parts = [all_h[0]]
    if n_chunks > 1:
        parts.append(all_h[1:, STRIDE_FRAMES:, :].reshape(-1, all_h.shape[-1]))
    stitched = torch.cat(parts, dim=0)
    return stitched[:n_frames_total]
