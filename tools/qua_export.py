"""Export quantized 24-slot 4K token grids back into valid, playable Quaver (.qua) files."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.quaver_diff import HitObject

DEFAULT_BACKGROUND = PROJECT_ROOT / "assets" / "default_background.jpg"
DEFAULT_BANNER = PROJECT_ROOT / "assets" / "default_banner.jpg"


def decode_tokens_to_hit_objects(
    tokens: np.ndarray,
    slot_times_ms: np.ndarray,
    *,
    cleanup_ln_splits: bool = True,
    ln_merge_gap_ms: int = 55,
    post_ln_tap_guard_ms: int = 40,
) -> list[HitObject]:
    """Decode [L] uint8 tokens (0..255) with deterministic LN cleanup -> sorted HitObjects.

    When `cleanup_ln_splits=True` (default for generation/export), merges accidental 1-2 slot
    (<55ms) gaps between consecutive same-lane LNs back into a single seamless hold and clears
    impossible <40ms same-lane taps right on top of an LN tail.
    """
    L = len(tokens)
    objs: list[HitObject] = []

    for k in range(4):
        states = (tokens >> (2 * k)) & 0x3
        lane_objs: list[HitObject] = []
        i = 0
        while i < L:
            st = int(states[i])
            if st == 0:
                i += 1
            elif st == 1:
                lane_objs.append(HitObject(start_time=int(round(slot_times_ms[i])), lane=k + 1, end_time=0))
                i += 1
            else:
                # 2 = LN_head; 3 = orphaned LN_body (keep only if multi-slot hold, drop isolated 1-slot stray 3)
                s0 = i
                j = i + 1
                while j < L and int(states[j]) == 3:
                    j += 1
                s1 = j - 1
                if s1 > s0:
                    lane_objs.append(
                        HitObject(
                            start_time=int(round(slot_times_ms[s0])),
                            lane=k + 1,
                            end_time=int(round(slot_times_ms[s1])),
                        )
                    )
                elif st == 2:
                    lane_objs.append(HitObject(start_time=int(round(slot_times_ms[s0])), lane=k + 1, end_time=0))
                i = j

        if cleanup_ln_splits and len(lane_objs) >= 2:
            merged: list[HitObject] = []
            idx = 0
            while idx < len(lane_objs):
                cur = lane_objs[idx]
                if not merged:
                    merged.append(cur)
                    idx += 1
                    continue
                prev = merged[-1]
                prev_is_ln = prev.end_time > prev.start_time
                cur_is_ln = cur.end_time > cur.start_time

                if prev_is_ln:
                    gap = cur.start_time - prev.end_time
                    # Case 1: LN + tiny gap (<55ms) + LN -> merge into one continuous LN
                    if cur_is_ln and gap < ln_merge_gap_ms:
                        merged[-1] = HitObject(
                            start_time=prev.start_time,
                            lane=prev.lane,
                            end_time=max(prev.end_time, cur.end_time),
                        )
                        idx += 1
                        continue
                    # Case 2: LN + stray tap (<40ms) + LN (<55ms) -> swallow stray tap and merge LNs
                    if (
                        not cur_is_ln
                        and gap < post_ln_tap_guard_ms
                        and idx + 1 < len(lane_objs)
                        and lane_objs[idx + 1].end_time > lane_objs[idx + 1].start_time
                        and (lane_objs[idx + 1].start_time - cur.start_time) < ln_merge_gap_ms
                    ):
                        nxt = lane_objs[idx + 1]
                        merged[-1] = HitObject(
                            start_time=prev.start_time,
                            lane=prev.lane,
                            end_time=max(prev.end_time, nxt.end_time),
                        )
                        idx += 2
                        continue
                    # Case 3: LN + stray tap within <40ms of tail -> drop impossible release-tap collision
                    if not cur_is_ln and gap < post_ln_tap_guard_ms:
                        idx += 1
                        continue

                merged.append(cur)
                idx += 1
            lane_objs = merged

        objs.extend(lane_objs)

    objs.sort(key=lambda h: (h.start_time, h.lane))
    return objs


def beat_times_s_to_slot_times_ms(beat_times_s: np.ndarray, slots_per_beat: int = 24) -> np.ndarray:
    bt_ms = beat_times_s.astype(np.float64) * 1000.0
    starts = bt_ms[:-1, None]
    ends = bt_ms[1:, None]
    fracs = np.arange(slots_per_beat, dtype=np.float64)[None, :] / slots_per_beat
    return (starts + fracs * (ends - starts)).reshape(-1)


def extract_timing_points(beat_times_s: np.ndarray, beat_bpms: np.ndarray) -> list[tuple[float, float]]:
    """Compress per-beat BPMs into clean Quaver TimingPoints (emitting only on BPM changes > 0.25)."""
    tps: list[tuple[float, float]] = []
    for i, bpm in enumerate(beat_bpms):
        b = float(bpm)
        t_ms = float(beat_times_s[i]) * 1000.0
        if not tps or abs(b - tps[-1][1]) > 0.25:
            tps.append((t_ms, b))
    return tps or [(0.0, 120.0)]


def write_qua_file(
    out_path: Path,
    tokens: np.ndarray,
    beat_times_s: np.ndarray,
    beat_bpms: np.ndarray,
    *,
    audio_file: str = "audio.mp3",
    title: str = "Generated Map",
    artist: str = "Unknown",
    creator: str = "Cadence",
    difficulty_name: str = "AI Generated",
    slots_per_beat: int = 24,
    background_file: str | None = None,
    banner_file: str | None = None,
) -> list[HitObject]:
    """Serialize 4K tokens + beat grid into a clean Quaver .qua file."""
    slot_times_ms = beat_times_s_to_slot_times_ms(beat_times_s, slots_per_beat)
    objs = decode_tokens_to_hit_objects(tokens, slot_times_ms)
    tps = extract_timing_points(beat_times_s, beat_bpms)
    preview_ms = int(min(30000.0, max(0.0, float(beat_times_s[-1]) * 1000.0 * 0.35))) if len(beat_times_s) else 0

    if background_file is None:
        background_file = "background.jpg" if DEFAULT_BACKGROUND.exists() else ""
    if banner_file is None:
        banner_file = "banner.jpg" if DEFAULT_BANNER.exists() else ""

    def q(s: str) -> str:
        return "'" + s.replace("'", "''") + "'"

    lines = [
        f"AudioFile: {q(audio_file)}",
        f"SongPreviewTime: {preview_ms}",
        f"BackgroundFile: {q(background_file)}",
        f"BannerFile: {q(banner_file)}",
        "MapId: -1",
        "MapSetId: -1",
        "Mode: Keys4",
        f"Title: {q(title)}",
        f"Artist: {q(artist)}",
        "Source: ''",
        "Tags: ai-generated cadence",
        f"Creator: {q(creator)}",
        f"DifficultyName: {q(difficulty_name)}",
        "Description: Generated by Cadence (70M)",
        "BPMDoesNotAffectScrollVelocity: true",
        "InitialScrollVelocity: 1",
        "EditorLayers: []",
        "CustomAudioSamples: []",
        "SoundEffects: []",
        "TimingPoints:",
    ]
    for st_ms, bpm in tps:
        lines.append(f"- StartTime: {st_ms:.2f}")
        lines.append(f"  Bpm: {bpm:.3f}")
    lines.append("SliderVelocities: []")
    lines.append("HitObjects:")
    for h in objs:
        lines.append(f"- StartTime: {h.start_time}")
        lines.append(f"  Lane: {h.lane}")
        if h.end_time > h.start_time:
            lines.append(f"  EndTime: {h.end_time}")
        lines.append("  KeySounds: []")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return objs


def write_qp_archive(
    out_qp: Path,
    qua_paths: list[Path],
    audio_path: Path | None = None,
    *,
    audio_arcname: str | None = None,
    background_path: Path | None = DEFAULT_BACKGROUND,
    banner_path: Path | None = DEFAULT_BANNER,
) -> Path:
    """Package one or more .qua difficulty files + shared audio, background & banner into a Quaver .qp mapset."""
    out_qp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_qp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for qp in qua_paths:
            if qp.exists():
                zf.write(qp, arcname=qp.name)
        if audio_path is not None and audio_path.exists():
            zf.write(audio_path, arcname=audio_arcname or audio_path.name)
        if background_path is not None and background_path.exists():
            zf.write(background_path, arcname="background.jpg")
        if banner_path is not None and banner_path.exists():
            zf.write(banner_path, arcname="banner.jpg")
    return out_qp
