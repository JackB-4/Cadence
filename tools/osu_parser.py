"""Pure-Python osu!mania 4K (.osu) -> Quaver QuaMap lossless converter.

Converts Mode: 3 (osu!mania), CircleSize: 4 (4K) beatmaps directly into
`tools.quaver_diff.QuaMap` objects so they can be scored with our exact
pure-Python Quaver DifficultyProcessorKeys, SV-filtered with identical rules,
and tokenized onto our exact 24-slot/beat grid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from tools.quaver_diff import HitObject, QuaMap, SliderVelocity, TimingPoint


@dataclass
class OsuBeatmapMeta:
    audio_filename: str = ""
    mode: int = -1
    circle_size: float = 0.0
    title: str = ""
    artist: str = ""
    creator: str = ""
    version: str = ""
    beatmap_id: int = 0
    beatmap_set_id: int = 0


def parse_osu_mania_4k_text(text: str) -> tuple[QuaMap | None, OsuBeatmapMeta, str | None]:
    """Parse an .osu file string -> (QuaMap, OsuBeatmapMeta, error_reason).

    Returns (None, meta, reason) if the beatmap is not osu!mania 4K or malformed.
    """
    meta = OsuBeatmapMeta()
    timing_points: list[TimingPoint] = []
    slider_velocities: list[SliderVelocity] = []
    hit_objects: list[HitObject] = []

    section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue

        if section in ("General", "Metadata", "Difficulty"):
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if section == "General":
                if k == "AudioFilename":
                    meta.audio_filename = v
                elif k == "Mode":
                    try:
                        meta.mode = int(v)
                    except ValueError:
                        pass
            elif section == "Metadata":
                if k == "Title":
                    meta.title = v
                elif k == "Artist":
                    meta.artist = v
                elif k == "Creator":
                    meta.creator = v
                elif k == "Version":
                    meta.version = v
                elif k == "BeatmapID":
                    try:
                        meta.beatmap_id = int(v)
                    except ValueError:
                        pass
                elif k == "BeatmapSetID":
                    try:
                        meta.beatmap_set_id = int(v)
                    except ValueError:
                        pass
            elif section == "Difficulty":
                if k == "CircleSize":
                    try:
                        meta.circle_size = float(v)
                    except ValueError:
                        pass

        elif section == "TimingPoints":
            # time,beatLength,meter,sampleSet,sampleIndex,volume,uninherited,effects
            parts = line.split(",")
            if len(parts) < 2:
                continue
            try:
                t_ms = float(parts[0])
                beat_len = float(parts[1])
                meter = int(float(parts[2])) if len(parts) >= 3 and parts[2].strip() else 4
                # In older .osu formats without column 6, positive beatLength = uninherited
                if len(parts) >= 7 and parts[6].strip() != "":
                    uninherited = int(float(parts[6])) == 1
                else:
                    uninherited = beat_len > 0
            except ValueError:
                continue

            if not math.isfinite(t_ms) or not math.isfinite(beat_len):
                continue

            if uninherited:
                if beat_len > 0:
                    bpm = 60000.0 / beat_len
                    if math.isfinite(bpm) and bpm > 0:
                        timing_points.append(
                            TimingPoint(start_time=t_ms, bpm=bpm, signature=max(1, meter))
                        )
            else:
                if beat_len < 0:
                    # Inherited SV: multiplier = -100 / beatLength (clamped by osu! to [0.1, 10.0])
                    mult = max(0.1, min(10.0, -100.0 / beat_len))
                    slider_velocities.append(SliderVelocity(start_time=t_ms, multiplier=mult))

        elif section == "HitObjects":
            # x,y,time,type,hitSound,[endTime:hitSample]
            parts = line.split(",")
            if len(parts) < 5:
                continue
            try:
                x = float(parts[0])
                start_ms = int(round(float(parts[2])))
                obj_type = int(parts[3])
            except ValueError:
                continue

            lane = int(math.floor(x * 4.0 / 512.0)) + 1
            lane = max(1, min(4, lane))

            end_ms = 0
            if (obj_type & 128) != 0 and len(parts) >= 6:
                # osu!mania hold note: endTime is before first ':' in field 5
                end_str = parts[5].split(":", 1)[0].strip()
                try:
                    parsed_end = int(round(float(end_str)))
                    if parsed_end > start_ms:
                        end_ms = parsed_end
                except ValueError:
                    end_ms = 0

            hit_objects.append(HitObject(start_time=start_ms, lane=lane, end_time=end_ms))

    if meta.mode != 3:
        return None, meta, f"not_mania_mode_{meta.mode}"
    if abs(meta.circle_size - 4.0) > 0.01:
        return None, meta, f"not_4k_cs_{meta.circle_size}"
    if not timing_points:
        return None, meta, "no_timing_points"
    if not hit_objects:
        return None, meta, "no_hit_objects"

    timing_points.sort(key=lambda t: t.start_time)
    slider_velocities.sort(key=lambda s: s.start_time)
    hit_objects.sort(key=lambda h: (h.start_time, h.lane))

    # Deduplicate exact same-timestamp same-lane notes (rare osu! editor artifact)
    dedup_objs: list[HitObject] = []
    seen_tl: set[tuple[int, int]] = set()
    for h in hit_objects:
        key = (h.start_time, h.lane)
        if key in seen_tl:
            continue
        seen_tl.add(key)
        dedup_objs.append(h)

    qua = QuaMap(
        mode="Keys4",
        audio_file=meta.audio_filename,
        timing_points=timing_points,
        slider_velocities=slider_velocities,
        hit_objects=dedup_objs,
    )
    return qua, meta, None


def parse_osu_mania_4k(path: Path) -> tuple[QuaMap | None, OsuBeatmapMeta, str | None]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_osu_mania_4k_text(text)
