"""Export 4K rhythm charts & multi-difficulty mapsets into spec-compliant osu!mania (.osu / .osz) files."""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.qua_export import (
    beat_times_s_to_slot_times_ms,
    decode_tokens_to_hit_objects,
    extract_timing_points,
)
from tools.quaver_diff import HitObject, parse_qua

# osu!mania 4K column center x-coordinates: floor((lane_idx + 0.5) * 512 / 4)
MANIA_4K_X = {1: 64, 2: 192, 3: 320, 4: 448}
DEFAULT_BACKGROUND = PROJECT_ROOT / "assets" / "default_background.jpg"


def _clean_meta(s: str, fallback: str = "Unknown") -> str:
    txt = re.sub(r"[\r\n]+", " ", str(s or "")).strip()
    return txt or fallback


def _safe_filename(s: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", str(s or "")).strip(" .")
    return cleaned[:96] or "chart"


def _od_for_quaver_diff(diff: float | None) -> float:
    """Choose comfortable osu!mania OverallDifficulty (OD 6.5..8.5) based on chart intensity."""
    if diff is None:
        return 8.0
    if diff < 6.0:
        return 6.5
    if diff < 12.0:
        return 7.5
    if diff < 20.0:
        return 8.0
    return 8.5


def write_osu_file_from_objects(
    out_path: Path,
    objs: list[HitObject],
    timing_points: list[tuple[float, float]],
    *,
    audio_file: str = "audio.mp3",
    title: str = "Generated Map",
    artist: str = "Unknown",
    creator: str = "Cadence",
    version: str = "4K AI",
    quaver_diff: float | None = None,
    preview_time_ms: int | None = None,
    background_file: str | None = None,
) -> list[HitObject]:
    """Serialize 4K HitObjects + timing points into a valid osu!mania v14 .osu file."""
    objs_sorted = sorted(objs, key=lambda h: (h.start_time, h.lane))
    tps = timing_points or [(0.0, 120.0)]
    if preview_time_ms is None:
        last_ms = max((max(h.start_time, h.end_time) for h in objs_sorted), default=30000)
        preview_time_ms = int(min(30000, max(0, int(last_ms * 0.35))))
    if background_file is None:
        background_file = "background.jpg" if DEFAULT_BACKGROUND.exists() else ""

    od = _od_for_quaver_diff(quaver_diff)
    hp = 8.0
    title_c = _clean_meta(title, "Generated Map")
    artist_c = _clean_meta(artist, "Unknown")
    creator_c = _clean_meta(creator, "Cadence")
    version_c = _clean_meta(version, "4K AI")

    lines = [
        "osu file format v14",
        "",
        "[General]",
        f"AudioFilename: {audio_file}",
        "AudioLeadIn: 0",
        f"PreviewTime: {int(preview_time_ms)}",
        "Countdown: 0",
        "SampleSet: Soft",
        "StackLeniency: 0.7",
        "Mode: 3",
        "LetterboxInBreaks: 0",
        "SpecialStyle: 0",
        "WidescreenStoryboard: 1",
        "",
        "[Editor]",
        "DistanceSpacing: 1",
        "BeatDivisor: 4",
        "GridSize: 4",
        "TimelineZoom: 1",
        "",
        "[Metadata]",
        f"Title:{title_c}",
        f"TitleUnicode:{title_c}",
        f"Artist:{artist_c}",
        f"ArtistUnicode:{artist_c}",
        f"Creator:{creator_c}",
        f"Version:{version_c}",
        "Source:",
        "Tags:ai-generated cadence 4k mania",
        "BeatmapID:0",
        "BeatmapSetID:-1",
        "",
        "[Difficulty]",
        f"HPDrainRate:{hp:.1f}",
        "CircleSize:4",
        f"OverallDifficulty:{od:.1f}",
        "ApproachRate:5",
        "SliderMultiplier:1.4",
        "SliderTickRate:1",
        "",
        "[Events]",
        "//Background and Video events",
        *([f'0,0,"{background_file}",0,0'] if background_file else []),
        "//Break Periods",
        "//Storyboard Layer 0 (Background)",
        "//Storyboard Layer 1 (Fail)",
        "//Storyboard Layer 2 (Pass)",
        "//Storyboard Layer 3 (Foreground)",
        "//Storyboard Layer 4 (Overlay)",
        "//Storyboard Sound Samples",
        "",
        "[TimingPoints]",
    ]

    for st_ms, bpm in tps:
        safe_bpm = max(20.0, min(600.0, float(bpm)))
        beat_len_ms = 60000.0 / safe_bpm
        lines.append(f"{int(round(st_ms))},{beat_len_ms:.6f},4,2,0,100,1,0")

    lines.append("")
    lines.append("[HitObjects]")
    for h in objs_sorted:
        lane = max(1, min(4, int(h.lane)))
        x = MANIA_4K_X[lane]
        t0 = max(0, int(h.start_time))
        t1 = int(h.end_time)
        if t1 > t0:
            # osu!mania hold note (type=128)
            lines.append(f"{x},192,{t0},128,0,{t1}:0:0:0:0:")
        else:
            # osu!mania tap note (type=1)
            lines.append(f"{x},192,{t0},1,0,0:0:0:0:")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return objs_sorted


def write_osu_file(
    out_path: Path,
    tokens: np.ndarray,
    beat_times_s: np.ndarray,
    beat_bpms: np.ndarray,
    *,
    audio_file: str = "audio.mp3",
    title: str = "Generated Map",
    artist: str = "Unknown",
    creator: str = "Cadence",
    version: str = "4K AI",
    quaver_diff: float | None = None,
    slots_per_beat: int = 24,
    background_file: str | None = None,
) -> list[HitObject]:
    """Decode quantized 4K token grid + beat grid directly into a valid osu!mania .osu file."""
    slot_times_ms = beat_times_s_to_slot_times_ms(beat_times_s, slots_per_beat)
    objs = decode_tokens_to_hit_objects(tokens, slot_times_ms)
    tps = extract_timing_points(beat_times_s, beat_bpms)
    preview_ms = int(min(30000.0, max(0.0, float(beat_times_s[-1]) * 1000.0 * 0.35))) if len(beat_times_s) else 0
    return write_osu_file_from_objects(
        out_path,
        objs,
        tps,
        audio_file=audio_file,
        title=title,
        artist=artist,
        creator=creator,
        version=version,
        quaver_diff=quaver_diff,
        preview_time_ms=preview_ms,
        background_file=background_file,
    )


def qua_to_osu_file(
    qua_path: Path,
    out_osu_path: Path,
    *,
    audio_file: str | None = None,
    version_override: str | None = None,
    quaver_diff: float | None = None,
) -> Path:
    """Convert an existing Quaver .qua file into an equivalent osu!mania 4K .osu file."""
    qm = parse_qua(qua_path)
    tps = [(tp.start_time, tp.bpm) for tp in qm.timing_points] or [(0.0, 120.0)]
    meta = {}
    for raw in qua_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("TimingPoints:") or raw.startswith("HitObjects:"):
            break
        if ":" in raw and not raw.startswith(" "):
            k, v = raw.split(":", 1)
            meta[k.strip()] = v.strip().strip("'\"")
    write_osu_file_from_objects(
        out_osu_path,
        qm.hit_objects,
        tps,
        audio_file=audio_file or meta.get("AudioFile") or "audio.mp3",
        title=meta.get("Title") or qua_path.stem,
        artist=meta.get("Artist") or "Unknown",
        creator=meta.get("Creator") or "Cadence",
        version=version_override or meta.get("DifficultyName") or "4K AI",
        quaver_diff=quaver_diff,
    )
    return out_osu_path


def write_osz_archive(
    out_osz: Path,
    osu_paths: list[Path],
    audio_path: Path | None = None,
    *,
    audio_arcname: str | None = None,
    background_path: Path | None = DEFAULT_BACKGROUND,
) -> Path:
    """Package one or more .osu difficulty files + shared playable audio & background into a valid osu! .osz mapset."""
    out_osz.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_osz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for op in osu_paths:
            if op.exists():
                zf.write(op, arcname=op.name)
        if audio_path is not None and audio_path.exists():
            zf.write(audio_path, arcname=audio_arcname or audio_path.name)
        if background_path is not None and background_path.exists():
            zf.write(background_path, arcname="background.jpg")
    return out_osz


def osu_filename(artist: str, title: str, creator: str, version: str) -> str:
    return f"{_safe_filename(artist)} - {_safe_filename(title)} ({_safe_filename(creator)}) [{_safe_filename(version)}].osu"
