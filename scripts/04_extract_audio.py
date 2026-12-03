"""Step 4: High-throughput offline audio feature extraction on RTX 3070 (8 GB) + 16 CPU cores.

For each unique audio file referenced by kept 4K Ranked charts:
  1. Multi-threaded CPU prefetch pool decodes .opus at native 48 kHz (soundfile) and
     decimates 3:1 -> 16 kHz mono (soxr).
  2. GPU computes 16-dim 48 kHz multi-band log-energy + positive spectral-flux onsets
     at exact 100 Hz (hop=480 samples = 10.000 ms).
  3. GPU runs batched bf16 Flash-SDPA forward passes through frozen `muscriptor-small`
     (103M, 14-layer causal Transformer) over overlapping 5.0s windows (2.5s stride,
     keeping the rich-context second half [2.5s..5.0s] for chunks >= 1).
  4. Crops to active mapset span [min_first_beat - 2.5s, max_last_beat + 2.5s], applies
     per-channel INT8 quantization (scale: fp16[768], emb_i8: int8[T, 768]) + onset
     (fp16[T, 16]), and saves atomically to data/embeddings/{audio_key}.pt.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from common import CATALOG_DB, DATA_DIR, open_db

EMBED_DIR = DATA_DIR / "embeddings"
PROCESSED_PT = DATA_DIR / "processed" / "charts_4k.pt"

SR_HI = 48_000
HOP_HI = 480        # exact 100.000 Hz (10.0 ms)
N_FFT_HI = 2048

SR_MS = 16_000
HOP_MS = 160        # exact 100.000 Hz (10.0 ms)
SEG_S = 5.0
STRIDE_S = 2.5
SEG_SAMPLES = int(SEG_S * SR_MS)          # 80,000
STRIDE_SAMPLES = int(STRIDE_S * SR_MS)    # 40,000
SEG_FRAMES = int(SEG_S * 100)             # 500
STRIDE_FRAMES = int(STRIDE_S * 100)       # 250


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
    """
    Compute 16-dim 100 Hz features on GPU from 48 kHz mono waveform:
      [0:8]  = log1p band magnitude energies (8 log bands, 30 Hz .. 20 kHz)
      [8:16] = half-wave-rectified positive spectral flux (onset strength per band)
    Returns float16 [T_100hz, 16] on GPU.
    """
    spec = torch.stft(
        wav_48k,
        n_fft=N_FFT_HI,
        hop_length=HOP_HI,
        win_length=N_FFT_HI,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    ).abs()  # [F, T]
    log_spec = torch.log1p(spec * 10.0)
    # 8-band log energy: [T, 8]
    band_energy = torch.matmul(log_spec.transpose(0, 1), band_mat)
    # Positive spectral flux per bin -> pooled into 8 bands: [T, 8]
    diff = torch.zeros_like(log_spec)
    diff[:, 1:] = torch.clamp(log_spec[:, 1:] - log_spec[:, :-1], min=0.0)
    band_flux = torch.matmul(diff.transpose(0, 1), band_mat)
    feats = torch.cat([band_energy, band_flux], dim=-1)  # [T, 16]
    # Standardize gently per song so energy/flux stay well-scaled across quiet/loud masters
    mean = feats.mean(dim=0, keepdim=True)
    std = feats.std(dim=0, keepdim=True).clamp(min=1e-4)
    feats = ((feats - mean) / std).clamp(-10.0, 10.0)
    return feats.to(torch.float16)


def decode_and_resample_cpu(item: dict[str, Any]) -> dict[str, Any]:
    """CPU worker: decode .opus -> 48 kHz mono float32 + 16 kHz mono float32."""
    apath: Path = item["audio_path"]
    wav, sr = sf.read(str(apath), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)  # [T]
    if sr != SR_HI:
        mono_48k = soxr.resample(mono, sr, SR_HI, quality="HQ").astype(np.float32, copy=False)
    else:
        mono_48k = mono
    mono_16k = soxr.resample(mono_48k, SR_HI, SR_MS, quality="HQ").astype(np.float32, copy=False)
    return {
        **item,
        "wav_48k": mono_48k,
        "wav_16k": mono_16k,
    }


@torch.inference_mode()
def extract_muscriptor_song(
    wav_16k_np: np.ndarray,
    lm_model,
    chunk_batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Run frozen muscriptor-small audio-prefix Transformer on overlapping 5.0s chunks
    (stride 2.5s). Returns float32/bf16 [T_100hz, 768] on GPU.
    """
    n_samples = len(wav_16k_np)
    n_frames_total = int(math.ceil(n_samples / HOP_MS))
    if n_frames_total <= 0:
        return torch.zeros((1, lm_model.dim), device=device, dtype=torch.bfloat16)

    # Build overlapping 5.0s chunks:
    # Chunk 0 covers [0.0s .. 5.0s] -> keep frames [0 .. 499]
    # Chunk k>=1 starts at k * 2.5s (covering [k*2.5s .. (k+2)*2.5s]) -> keep second half [250 .. 499]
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
        b_wav = torch.from_numpy(chunks_np[b0 : b0 + chunk_batch_size]).to(device, non_blocking=True)
        # Mel spectrogram runs in fp32 (exact match to muscriptor numerics)
        mel = mel_cond.mel_spec_transform(b_wav)  # [B, 1, 512, 501]
        mel = mel.squeeze(1).transpose(1, 2)      # [B, 501, 512]
        if mel_cond.log_scale:
            mel = torch.log(mel + mel_cond.eps)
        emb = mel_cond.output_proj(mel)           # [B, 501, 768]

        # Single-pass causal Transformer over audio prefix ONLY (no autoregressive decoding!)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h = lm_model.transformer(emb.to(torch.bfloat16), model_state=None)
            h = lm_model.out_norm(h)              # [B, 501, 768]
        out_chunks.append(h[:, :SEG_FRAMES, :])   # exact 500 frames (100 Hz)

    all_h = torch.cat(out_chunks, dim=0)  # [n_chunks, 500, 768]

    # Stitch: full Chunk 0 (500 frames) + second half (250 frames) of Chunks 1..end
    parts = [all_h[0]]
    if n_chunks > 1:
        parts.append(all_h[1:, STRIDE_FRAMES:, :].reshape(-1, all_h.shape[-1]))
    stitched = torch.cat(parts, dim=0)
    return stitched[:n_frames_total]


def quantize_per_channel_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel INT8 quantization: x [T, D] -> (int8 [T, D], fp16 scale [D])."""
    xf = x.float()
    max_abs = xf.abs().amax(dim=0).clamp(min=1e-6)  # [D]
    scale = max_abs / 127.0
    q = torch.round(xf / scale.unsqueeze(0)).clamp(-127, 127).to(torch.int8)
    return q.cpu(), scale.to(torch.float16).cpu()


def collect_audio_jobs() -> list[dict[str, Any]]:
    """Collect unique kept audio files and their active [start_s, end_s] spans across all charts."""
    spans: dict[str, list[float]] = {}  # audio_key -> [min_start_s, max_end_s]
    relpaths: dict[str, str] = {}

    if PROCESSED_PT.exists():
        blob = torch.load(PROCESSED_PT, map_location="cpu", weights_only=False)
        for c in blob["charts"].values():
            akey = c["audio_key"]
            relpaths[akey] = c["audio_relpath"]
            bt = c["beat_times_s"]
            t0 = max(0.0, float(bt[0].item()) - 2.5)
            t1 = float(bt[-1].item()) + 2.5
            if akey not in spans:
                spans[akey] = [t0, t1]
            else:
                spans[akey][0] = min(spans[akey][0], t0)
                spans[akey][1] = max(spans[akey][1], t1)
    else:
        conn = open_db(CATALOG_DB)
        for r in conn.execute(
            "SELECT DISTINCT audio_relpath, audio_duration_s FROM maps WHERE filter_status='kept'"
        ):
            akey = Path(r["audio_relpath"]).stem
            relpaths[akey] = r["audio_relpath"]
            spans[akey] = [0.0, float(r["audio_duration_s"] or 240.0)]
        conn.close()

    jobs = []
    for akey in sorted(relpaths):
        out_path = EMBED_DIR / f"{akey}.pt"
        if out_path.exists() and out_path.stat().st_size > 1024:
            continue
        jobs.append(
            {
                "audio_key": akey,
                "audio_path": DATA_DIR / relpaths[akey],
                "out_path": out_path,
                "start_s": spans[akey][0],
                "end_s": spans[akey][1],
            }
        )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="small", choices=["small", "medium", "large"])
    parser.add_argument("--chunk-batch", type=int, default=48, help="5s audio chunks per GPU forward pass")
    parser.add_argument("--cpu-workers", type=int, default=min(12, os.cpu_count() or 8))
    parser.add_argument("--prefetch", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick benchmarking")
    args = parser.parse_args()

    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    jobs = collect_audio_jobs()
    if args.limit > 0:
        jobs = jobs[: args.limit]
    print(f"Found {len(jobs)} unique audio files to encode with muscriptor-{args.variant}.")
    if not jobs:
        print("All embeddings already cached!")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"Loading muscriptor-{args.variant} on {device} ({torch.cuda.get_device_name(0)})...")
    from muscriptor.transcription_model import TranscriptionModel

    tm = TranscriptionModel.load_model(args.variant, device=device, dtype=torch.bfloat16)
    lm = tm._model
    lm.eval()
    # Conditioners stay fp32 for exact log-mel numerics
    lm.condition_provider.float()

    win_hi = torch.hann_window(N_FFT_HI, device=device)
    band_mat = build_log_band_matrix(device)

    # Async CPU prefetch queue + async disk saver thread so GPU stays pinned at ~100%!
    decoded_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=args.prefetch)
    save_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    save_futs: list[concurrent.futures.Future] = []
    decode_errors: list[str] = []

    def producer() -> None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.cpu_workers) as pool:
            futs = [pool.submit(decode_and_resample_cpu, j) for j in jobs]
            for fut in futs:
                try:
                    decoded_q.put(fut.result())
                except Exception as exc:
                    decode_errors.append(str(exc))
        decoded_q.put(None)

    def save_atomic(payload: dict[str, Any], out_path: Path) -> int:
        tmp = out_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, out_path)
        return out_path.stat().st_size

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    t_start = time.perf_counter()
    total_audio_s = 0.0
    total_saved_bytes = 0
    done = 0

    pbar = tqdm(total=len(jobs), desc=f"Encode muscriptor-{args.variant}", unit="song")
    while True:
        item = decoded_q.get()
        if item is None:
            break

        wav_48k = torch.from_numpy(item["wav_48k"]).to(device, non_blocking=True)
        onset_fp16 = compute_48k_onset_features(wav_48k, win_hi, band_mat)  # [T_hi, 16]
        del wav_48k

        ms_emb = extract_muscriptor_song(
            item["wav_16k"], lm, chunk_batch_size=args.chunk_batch, device=device
        )  # [T_ms, 768]

        T = min(ms_emb.shape[0], onset_fp16.shape[0])
        ms_emb = ms_emb[:T]
        onset_fp16 = onset_fp16[:T]

        # Crop to active song span (+2.5s padding on each side)
        f0 = max(0, min(T - 1, int(math.floor(item["start_s"] * 100.0))))
        f1 = max(f0 + 1, min(T, int(math.ceil(item["end_s"] * 100.0))))

        emb_i8, scale_fp16 = quantize_per_channel_int8(ms_emb[f0:f1])
        onset_crop = onset_fp16[f0:f1].cpu()

        payload = {
            "start_frame": f0,        # 100 Hz frame index corresponding to t = f0 * 0.01s
            "frame_rate": 100,
            "emb_i8": emb_i8,         # int8   [T_crop, 768]
            "emb_scale": scale_fp16,  # fp16   [768]  (dequant: emb_i8.float() * emb_scale)
            "onset_fp16": onset_crop, # fp16   [T_crop, 16]
        }

        # Backpressure saver pool slightly so RAM doesn't balloon
        while len(save_futs) >= 16:
            done_f, not_done = concurrent.futures.wait(
                save_futs, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for df in done_f:
                total_saved_bytes += df.result()
            save_futs = list(not_done)

        save_futs.append(save_pool.submit(save_atomic, payload, item["out_path"]))
        total_audio_s += len(item["wav_16k"]) / SR_MS
        done += 1

        elapsed = max(1e-3, time.perf_counter() - t_start)
        pbar.update(1)
        pbar.set_postfix(
            rt=f"{total_audio_s / elapsed:.0f}x",
            gb=f"{total_saved_bytes / 1e9:.2f}",
            vram=f"{torch.cuda.max_memory_allocated() / 1e9:.1f}G",
        )

    pbar.close()
    prod_thread.join()
    for df in concurrent.futures.as_completed(save_futs):
        total_saved_bytes += df.result()
    save_pool.shutdown(wait=True)

    elapsed = time.perf_counter() - t_start
    all_bytes = sum(p.stat().st_size for p in EMBED_DIR.glob("*.pt"))
    print("\n=== Audio Encoding Complete ===")
    print(f"Encoded {done} songs ({total_audio_s / 3600:.2f} hrs audio) in {elapsed / 60:.1f} min ({total_audio_s / max(1e-3, elapsed):.1f}x realtime!)")
    print(f"Peak GPU VRAM:   {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"Embeddings disk: {all_bytes / 1e9:.2f} GB ({len(list(EMBED_DIR.glob('*.pt')))} files)")
    if decode_errors:
        print(f"Decode errors ({len(decode_errors)}):", decode_errors[:5])


if __name__ == "__main__":
    main()
