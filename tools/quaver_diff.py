"""
Exact pure-Python port of Quaver.API's DifficultyProcessorKeys (4K/nK QSS v0.0.5)
plus fast .qua parsing, SV gimmick metrics, snap-alignment, and 4K style descriptors.

Faithfully mirrors Quaver/Quaver.API:
  Quaver.API/Maps/Processors/Difficulty/Rulesets/Keys/DifficultyProcessorKeys.cs
  Quaver.API/Maps/Processors/Difficulty/Rulesets/Keys/StrainConstantsKeys.cs
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- Enums (matching Quaver.API) ---
HAND_LEFT = 0
HAND_RIGHT = 1
HAND_AMBIGUOUS = 2

FINGER_NONE = 0
FINGER_INDEX = 1 << 0
FINGER_MIDDLE = 1 << 1
FINGER_RING = 1 << 2
FINGER_PINKIE = 1 << 3
FINGER_THUMB = 1 << 4

ACTION_NONE = 0
ACTION_SIMPLE_JACK = 1
ACTION_TECH_JACK = 2
ACTION_ROLL = 3
ACTION_BRACKET = 4

# --- Default StrainConstantsKeys ---
LN_END_THRESHOLD_MS = 42.0
CHORD_CLUMP_TOLERANCE_MS = 8.0

SJACK_LOWER = 40.0
SJACK_UPPER = 320.0
SJACK_MAX = 68.0
SJACK_EXP = 1.17

TJACK_LOWER = 40.0
TJACK_UPPER = 330.0
TJACK_MAX = 70.0
TJACK_EXP = 1.14

ROLL_LOWER = 30.0
ROLL_UPPER = 230.0
ROLL_MAX = 55.0
ROLL_EXP = 1.13

BRACKET_LOWER = 30.0
BRACKET_UPPER = 230.0
BRACKET_MAX = 56.0
BRACKET_EXP = 1.13

LN_BASE_MULT = 0.6
LN_LAYER_TOL_MS = 60.0
LN_LAYER_THRESH_MS = 93.7
LN_RELEASE_AFTER_MULT = 1.0
LN_RELEASE_BEFORE_MULT = 1.3
LN_TAP_MULT = 1.05

VIBRO_DUR_MS = 88.2
VIBRO_TOL_MS = 88.2
VIBRO_MULT = 0.75
VIBRO_LEN_MULT = 0.3
VIBRO_MAX_LEN = 6.0

ROLL_RATIO_TOL = 2.0
ROLL_RATIO_MULT = 0.25
ROLL_LEN_MULT = 0.6
ROLL_MAX_LEN = 14.0


@dataclass(slots=True)
class HitObject:
    start_time: int
    lane: int
    end_time: int = 0
    is_mine: bool = False


@dataclass(slots=True)
class TimingPoint:
    start_time: float
    bpm: float
    signature: int = 4
    hidden: bool = False


@dataclass(slots=True)
class SliderVelocity:
    start_time: float
    multiplier: float


@dataclass
class QuaMap:
    mode: str = "Key4"
    audio_file: str = ""
    map_id: int = -1
    mapset_id: int = -1
    has_scratch_key: bool = False
    bpm_does_not_affect_scroll_velocity: bool = False
    initial_scroll_velocity: float = 1.0
    timing_points: list[TimingPoint] = field(default_factory=list)
    slider_velocities: list[SliderVelocity] = field(default_factory=list)
    hit_objects: list[HitObject] = field(default_factory=list)

    @property
    def key_count(self) -> int:
        m = self.mode.strip().lower()
        if m.startswith("keys"):
            return int(m[4:])
        if m.startswith("key"):
            return int(m[3:])
        return 4


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and ((val[0] == "'" and val[-1] == "'") or (val[0] == '"' and val[-1] == '"')):
        return val[1:-1]
    return val


def parse_qua(text_or_path: str | Path) -> QuaMap:
    """
    Fast, lenient parser for Quaver .qua YAML files.
    Handles unquoted colons in metadata and parses TimingPoints, SliderVelocities,
    TimingGroups (ScrollVelocities), and HitObjects cleanly.
    """
    if isinstance(text_or_path, Path):
        text = text_or_path.read_text(encoding="utf-8", errors="replace")
    else:
        text = text_or_path

    qua = QuaMap()
    section: str | None = None
    cur_obj: dict[str, Any] | None = None
    in_timing_group_svs = False
    sv_list_indent = -1
    section_item_indent = -1

    def parse_sig(val: Any) -> int:
        s = str(val or "4").strip().lower()
        if s == "triple":
            return 3
        if s == "quadruple":
            return 4
        try:
            return int(float(s))
        except ValueError:
            return 4

    def parse_float(val: Any, default: float = 0.0) -> float:
        if val is None or val == "":
            return default
        s = str(val).strip().lower()
        if s in (".nan", "nan", ".inf", "-.inf", "inf", "-inf"):
            return default
        try:
            v = float(s)
            return v if math.isfinite(v) else default
        except ValueError:
            return default

    def flush_obj() -> None:
        nonlocal cur_obj
        if cur_obj is None:
            return
        if section == "TimingPoints":
            bpm = parse_float(cur_obj.get("Bpm"), 0.0)
            st = parse_float(cur_obj.get("StartTime", cur_obj.get("Offset")), 0.0)
            sig = parse_sig(cur_obj.get("Signature", 4))
            hid = str(cur_obj.get("Hidden", "false")).lower() == "true"
            qua.timing_points.append(TimingPoint(st, bpm, sig, hid))
        elif section == "SliderVelocities" or in_timing_group_svs:
            st = parse_float(cur_obj.get("StartTime"), 0.0)
            mult = parse_float(cur_obj.get("Multiplier"), 1.0)
            qua.slider_velocities.append(SliderVelocity(st, mult))
        elif section == "HitObjects":
            st = int(round(parse_float(cur_obj.get("StartTime"), 0.0)))
            lane = int(parse_float(cur_obj.get("Lane"), 1.0))
            et = int(round(parse_float(cur_obj.get("EndTime"), 0.0)))
            is_mine = str(cur_obj.get("Type", "")).strip().lower() == "mine"
            qua.hit_objects.append(HitObject(st, lane, et, is_mine))
        cur_obj = None

    for raw_line in text.splitlines():
        if not raw_line or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()

        if indent == 0 and not line.startswith("-"):
            flush_obj()
            in_timing_group_svs = False
            sv_list_indent = -1
            section_item_indent = -1
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k in ("TimingPoints", "SliderVelocities", "HitObjects", "TimingGroups"):
                section = k if v != "[]" and v != "{}" else None
            else:
                section = None
                if k == "Mode":
                    qua.mode = _strip_quotes(v)
                elif k == "AudioFile":
                    qua.audio_file = _strip_quotes(v)
                elif k == "MapId" and v.lstrip("-").isdigit():
                    qua.map_id = int(v)
                elif k == "MapSetId" and v.lstrip("-").isdigit():
                    qua.mapset_id = int(v)
                elif k == "HasScratchKey":
                    qua.has_scratch_key = v.lower() == "true"
                elif k == "BPMDoesNotAffectScrollVelocity":
                    qua.bpm_does_not_affect_scroll_velocity = v.lower() == "true"
                elif k == "InitialScrollVelocity":
                    try:
                        qua.initial_scroll_velocity = float(v)
                    except ValueError:
                        pass
            continue

        if section == "TimingGroups":
            if line.startswith("ScrollVelocities:"):
                flush_obj()
                in_timing_group_svs = not line.endswith("[]")
                sv_list_indent = indent
                continue
            if not in_timing_group_svs:
                continue
            if indent <= sv_list_indent and not line.startswith("-"):
                flush_obj()
                in_timing_group_svs = False
                sv_list_indent = -1
                continue

        if section in ("TimingPoints", "SliderVelocities", "HitObjects") or in_timing_group_svs:
            if not in_timing_group_svs and section_item_indent == -1 and (line.startswith("- ") or line == "-"):
                section_item_indent = indent
            is_item_start = (
                (in_timing_group_svs and indent in (sv_list_indent, sv_list_indent + 2))
                or (not in_timing_group_svs and indent == section_item_indent)
            )
            if is_item_start and (line.startswith("- ") or line == "-"):
                flush_obj()
                cur_obj = {}
                rest = line[2:].strip() if line.startswith("- ") else ""
                if ":" in rest:
                    k, v = rest.split(":", 1)
                    cur_obj[k.strip()] = _strip_quotes(v)
            elif cur_obj is not None and not line.startswith("-") and ":" in line:
                # Only read direct properties of the current item (ignore deeper nested KeySounds properties)
                prop_indent = (sv_list_indent + 2) if in_timing_group_svs else (section_item_indent + 2)
                if indent > prop_indent + 2:
                    continue
                k, v = line.split(":", 1)
                k = k.strip()
                if k in (
                    "StartTime", "EndTime", "Lane", "Type",
                    "Bpm", "Offset", "Signature", "Hidden", "Multiplier",
                ):
                    cur_obj[k] = _strip_quotes(v)

    flush_obj()
    qua.hit_objects.sort(key=lambda h: h.start_time)
    qua.timing_points.sort(key=lambda tp: tp.start_time)
    qua.slider_velocities.sort(key=lambda sv: sv.start_time)
    return qua


# --- Exact DifficultyProcessorKeys Implementation ---

def _lane_to_hand(lane: int, key_count: int) -> int:
    half = key_count // 2
    if key_count % 2 == 0:
        return HAND_LEFT if lane <= half else HAND_RIGHT
    if lane <= half:
        return HAND_LEFT
    if lane == half + 1:
        return HAND_AMBIGUOUS
    return HAND_RIGHT


def _lane_to_finger(lane: int, key_count: int) -> int:
    half = key_count // 2
    if key_count <= 9:
        if key_count % 2 == 0:
            if lane <= half:
                return 1 << (half - lane)
            return 1 << (lane - (half + 1))
        if lane <= half:
            return 1 << (half - lane)
        if lane == half + 1:
            return FINGER_THUMB
        return 1 << (lane - (half + 2))
    if key_count == 10:
        if lane <= half - 1:
            return 1 << (half - 1 - lane)
        if lane == half or lane == half + 1:
            return FINGER_THUMB
        return 1 << (lane - (half + 2))
    raise ValueError(f"Unsupported key_count {key_count}")


@dataclass(slots=True)
class _SolverHitObject:
    hit: HitObject
    finger_state: int = FINGER_NONE
    ln_strain_mult: float = 1.0
    strain_value: float = 0.0


@dataclass(slots=True)
class _SolverData:
    start_time: float
    end_time: float
    hit_objects: list[_SolverHitObject]
    hand: int = HAND_LEFT
    next_on_hand: _SolverData | None = None
    action_strain_coeff: float = 1.0
    pattern_strain_mult: float = 1.0
    roll_manip_mult: float = 1.0
    jack_manip_mult: float = 1.0
    total_strain: float = 0.0
    finger_action: int = ACTION_NONE
    finger_action_dur_ms: float = 0.0
    finger_state: int = FINGER_NONE

    @property
    def hand_chord(self) -> bool:
        return len(self.hit_objects) > 1


def _get_coeff(
    duration: float,
    x_min: float,
    x_max: float,
    strain_max: float,
    exp: float,
    avg_note_density: float,
) -> float:
    ratio = max(0.0, 1.0 - (duration - x_min) / (x_max - x_min))
    if ratio == 0.0 and avg_note_density < 4.0:
        if avg_note_density < 1.0:
            return 0.4
        return avg_note_density * 0.266 + 0.134
    return 1.0 + (strain_max - 1.0) * (ratio ** exp)


def _compute_for_overall_difficulty(
    hit_objects: list[HitObject],
    key_count: int,
    has_scratch_key: bool,
    rate: float,
    assume_hand: int = HAND_RIGHT,
) -> float:
    # Map.Length = MaxObjectTime() across all HitObjects
    if not hit_objects:
        return 0.0
    # Count non-mine objects (DifficultyContributingHitObjects)
    diff_obj_count = sum(1 for h in hit_objects if not h.is_mine)
    if diff_obj_count < 2:
        return 0.0

    map_length = hit_objects[-1].start_time
    for h in hit_objects:
        if h.end_time > map_length:
            map_length = h.end_time
    if map_length <= 0:
        return 0.0

    avg_note_density = 1000.0 * diff_obj_count / (map_length * (-0.5 * rate + 1.5))

    # 1. ComputeBaseStrainStates
    solver_data: list[_SolverData] = []
    for h in hit_objects:
        if has_scratch_key and h.lane == key_count:
            continue
        if h.is_mine:
            continue
        if h.lane < 1 or h.lane > key_count:
            continue
        sho = _SolverHitObject(h, finger_state=_lane_to_finger(h.lane, key_count))
        hand = _lane_to_hand(h.lane, key_count)
        if hand == HAND_AMBIGUOUS:
            hand = assume_hand
        solver_data.append(
            _SolverData(
                start_time=h.start_time / rate,
                end_time=h.end_time / rate,
                hit_objects=[sho],
                hand=hand,
            )
        )

    if not solver_data:
        return 0.0

    # 2. ComputeForChords (faithfully matching C# loop index semantics)
    i = 0
    while i < len(solver_data) - 1:
        j = i + 1
        while j < len(solver_data):
            ms_diff = solver_data[j].start_time - solver_data[i].start_time
            if ms_diff > CHORD_CLUMP_TOLERANCE_MS:
                break
            if abs(ms_diff) <= CHORD_CLUMP_TOLERANCE_MS:
                if solver_data[i].hand == solver_data[j].hand:
                    for k in solver_data[j].hit_objects:
                        if not any(l.finger_state == k.finger_state for l in solver_data[i].hit_objects):
                            solver_data[i].hit_objects.append(k)
                    solver_data.pop(j)
            j += 1
        i += 1

    for d in solver_data:
        fs = FINGER_NONE
        for sho in d.hit_objects:
            fs |= sho.finger_state
        d.finger_state = fs

    # 3. ComputeForFingerActions
    n = len(solver_data)
    for i in range(n - 1):
        cur = solver_data[i]
        for j in range(i + 1, n):
            nxt = solver_data[j]
            if cur.hand == nxt.hand and nxt.start_time > cur.start_time:
                action_jack = (cur.finger_state & nxt.finger_state) != 0
                action_chord = cur.hand_chord or nxt.hand_chord
                action_same = cur.finger_state == nxt.finger_state
                dur = nxt.start_time - cur.start_time

                cur.next_on_hand = nxt
                cur.finger_action_dur_ms = dur

                if not action_chord and not action_same:
                    cur.finger_action = ACTION_ROLL
                    cur.action_strain_coeff = _get_coeff(
                        dur, ROLL_LOWER, ROLL_UPPER, ROLL_MAX, ROLL_EXP, avg_note_density
                    )
                elif action_same:
                    cur.finger_action = ACTION_SIMPLE_JACK
                    cur.action_strain_coeff = _get_coeff(
                        dur, SJACK_LOWER, SJACK_UPPER, SJACK_MAX, SJACK_EXP, avg_note_density
                    )
                elif action_jack:
                    cur.finger_action = ACTION_TECH_JACK
                    cur.action_strain_coeff = _get_coeff(
                        dur, TJACK_LOWER, TJACK_UPPER, TJACK_MAX, TJACK_EXP, avg_note_density
                    )
                else:
                    cur.finger_action = ACTION_BRACKET
                    cur.action_strain_coeff = _get_coeff(
                        dur, BRACKET_LOWER, BRACKET_UPPER, BRACKET_MAX, BRACKET_EXP, avg_note_density
                    )
                break

    # 4. ComputeForRollManipulation
    manip_idx = 0
    for d in solver_data:
        found = False
        mid = d.next_on_hand
        if mid is not None and mid.next_on_hand is not None:
            last = mid.next_on_hand
            if d.finger_action == ACTION_ROLL and mid.finger_action == ACTION_ROLL:
                if d.finger_state == last.finger_state:
                    if d.finger_action_dur_ms > 0 and mid.finger_action_dur_ms > 0:
                        dur_ratio = max(
                            d.finger_action_dur_ms / mid.finger_action_dur_ms,
                            mid.finger_action_dur_ms / d.finger_action_dur_ms,
                        )
                        if dur_ratio >= ROLL_RATIO_TOL:
                            dur_mult = 1.0 / (1.0 + (dur_ratio - 1.0) * ROLL_RATIO_MULT)
                            manip_ratio = 1.0 - (manip_idx / ROLL_MAX_LEN) * (1.0 - ROLL_LEN_MULT)
                            d.roll_manip_mult = dur_mult * manip_ratio
                            found = True
                            if manip_idx < ROLL_MAX_LEN:
                                manip_idx += 1
        if not found and manip_idx > 0:
            manip_idx -= 1

    # 5. ComputeForJackManipulation (faithfully writes roll_manip_mult just like C# line 454!)
    long_jack_size = 0
    for d in solver_data:
        found = False
        nxt = d.next_on_hand
        if nxt is not None:
            if d.finger_action == ACTION_SIMPLE_JACK and nxt.finger_action == ACTION_SIMPLE_JACK:
                dur_val = min(
                    1.0,
                    max(0.0, (VIBRO_DUR_MS + VIBRO_TOL_MS - d.finger_action_dur_ms) / VIBRO_TOL_MS),
                )
                dur_mult = 1.0 - dur_val * (1.0 - VIBRO_MULT)
                manip_ratio = 1.0 - (long_jack_size / VIBRO_MAX_LEN) * (1.0 - VIBRO_LEN_MULT)
                d.roll_manip_mult = dur_mult * manip_ratio
                found = True
                if long_jack_size < VIBRO_MAX_LEN:
                    long_jack_size += 1
        if not found:
            long_jack_size = 0

    # 6. ComputeForLnMultiplier
    for d in solver_data:
        if d.end_time > d.start_time:
            dur_val = 1.0 - min(
                1.0,
                max(0.0, (LN_LAYER_THRESH_MS + LN_LAYER_TOL_MS - (d.end_time - d.start_time)) / LN_LAYER_TOL_MS),
            )
            base_mult = 1.0 + dur_val * LN_BASE_MULT
            for sho in d.hit_objects:
                sho.ln_strain_mult = base_mult

            nxt = d.next_on_hand
            if nxt is not None:
                if nxt.start_time < d.end_time - LN_END_THRESHOLD_MS:
                    if nxt.start_time >= d.start_time + LN_END_THRESHOLD_MS:
                        if nxt.end_time > d.end_time + LN_END_THRESHOLD_MS:
                            for sho in d.hit_objects:
                                sho.ln_strain_mult *= LN_RELEASE_AFTER_MULT
                        elif nxt.end_time > 0.0:
                            for sho in d.hit_objects:
                                sho.ln_strain_mult *= LN_RELEASE_BEFORE_MULT
                        else:
                            for sho in d.hit_objects:
                                sho.ln_strain_mult *= LN_TAP_MULT

    # 7. CalculateOverallDifficulty
    total_sum = 0.0
    valid_count = 0
    for d in solver_data:
        s_sum = 0.0
        for sho in d.hit_objects:
            sv = (
                d.action_strain_coeff
                * d.pattern_strain_mult
                * d.roll_manip_mult
                * d.jack_manip_mult
                * sho.ln_strain_mult
            )
            sho.strain_value = sv
            s_sum += sv
        d.total_strain = s_sum / len(d.hit_objects)
        if d.hand in (HAND_LEFT, HAND_RIGHT):
            total_sum += d.total_strain
            valid_count += 1

    if valid_count == 0:
        return 0.0
    calc_diff = total_sum / valid_count

    bin_size = 1000.0
    map_start = min(d.start_time for d in solver_data)
    map_end = max(max(d.start_time, d.end_time) for d in solver_data)

    bins: list[float] = []
    use_fallback = (key_count % 2 == 1)
    left_idx = 0
    right_idx = 0
    while left_idx < n and solver_data[left_idx].start_time < map_start:
        left_idx += 1

    t = map_start
    while t < map_end:
        if use_fallback:
            vals = [d.total_strain for d in solver_data if t <= d.start_time < t + bin_size]
        else:
            while right_idx < n - 1 and solver_data[right_idx + 1].start_time < t + bin_size:
                right_idx += 1
            if left_idx >= n:
                bins.append(0.0)
                t += bin_size
                continue
            vals = [solver_data[k].total_strain for k in range(left_idx, right_idx + 1)]
            left_idx = right_idx + 1

        bins.append(sum(vals) / len(vals) if vals else 0.0)
        t += bin_size

    pos_bins = [b for b in bins if b > 0.0]
    if not pos_bins:
        return 0.0

    cutoff_pos = int(math.floor(len(bins) * 0.4))
    if cutoff_pos <= 0:
        return calc_diff
    top40 = sorted(bins, reverse=True)[:cutoff_pos]
    easy_cutoff = sum(top40) / len(top40)
    if easy_cutoff <= 0.0:
        return calc_diff

    continuity = sum(math.sqrt(b / easy_cutoff) for b in pos_bins) / len(pos_bins)

    max_c, avg_c, min_c = 1.00, 0.85, 0.60
    max_adj, avg_adj, min_adj = 1.05, 1.00, 0.90

    if continuity > avg_c:
        cf = 1.0 - (continuity - avg_c) / (max_c - avg_c)
        cont_adj = min(avg_adj, max(min_adj, cf * (avg_adj - min_adj) + min_adj))
    else:
        cf = 1.0 - (continuity - min_c) / (avg_c - min_c)
        cont_adj = min(max_adj, max(avg_adj, cf * (max_adj - avg_adj) + avg_adj))

    calc_diff *= cont_adj

    true_drain_ms = len(bins) * continuity * bin_size
    short_adj = min(1.0, max(0.75, 0.25 * math.sqrt(true_drain_ms / 60000.0) + 0.75))
    calc_diff *= short_adj

    return float(calc_diff)


def calculate_difficulty(
    qua: QuaMap,
    rate: float = 1.0,
    crop_ms: tuple[float, float] | None = None,
) -> float:
    """
    Calculate Quaver QSS difficulty rating (exact match to Quaver.API DifficultyProcessorKeys).
    Optionally pass crop_ms=(start_ms, end_ms) to compute local difficulty for a sub-window.
    """
    objs = qua.hit_objects
    if crop_ms is not None:
        c0, c1 = crop_ms
        # Shift timestamps relative to crop start so Map.Length reflects crop span
        objs = [
            HitObject(
                start_time=int(round(h.start_time - c0)),
                lane=h.lane,
                end_time=int(round(min(h.end_time, c1) - c0)) if h.end_time > h.start_time else 0,
                is_mine=h.is_mine,
            )
            for h in objs
            if c0 <= h.start_time <= c1
        ]
        objs.sort(key=lambda h: h.start_time)

    kc = qua.key_count
    if kc % 2 == 0:
        return _compute_for_overall_difficulty(objs, kc, qua.has_scratch_key, rate)
    d_l = _compute_for_overall_difficulty(objs, kc, qua.has_scratch_key, rate, HAND_LEFT)
    d_r = _compute_for_overall_difficulty(objs, kc, qua.has_scratch_key, rate, HAND_RIGHT)
    return 0.5 * (d_l + d_r)


def compute_chart_metrics(qua: QuaMap) -> dict[str, Any]:
    """Compute SV gimmick stats, 24-slot beat snap rate, and 4K style descriptors."""
    objs = [h for h in qua.hit_objects if not h.is_mine and 1 <= h.lane <= 4]
    if len(objs) < 2:
        return {"valid": False, "reason": "too_few_objects"}

    first_ms = objs[0].start_time
    last_ms = max(max(h.start_time, h.end_time) for h in objs)
    active_ms = max(1, last_ms - first_ms)
    active_min = active_ms / 60000.0

    # --- SV stats ---
    svs = qua.slider_velocities
    num_svs = len(svs)
    svs_per_min = num_svs / max(active_min, 0.1)
    if svs:
        mults = [sv.multiplier for sv in svs]
        min_sv = min(mults)
        max_sv = max(mults)
    else:
        min_sv = 1.0
        max_sv = 1.0

    # --- TimingPoints & 24-slot beat snap alignment ---
    tps = [tp for tp in qua.timing_points if tp.bpm and tp.bpm > 0]
    if not tps:
        return {"valid": False, "reason": "no_timing_points"}

    bpms = [tp.bpm for tp in tps]
    min_bpm, max_bpm = min(bpms), max(bpms)

    # Check how cleanly note start times snap to the 1/24-beat grid defined by TimingPoints
    snapped = 0
    tp_idx = 0
    n_tp = len(tps)
    for h in objs:
        t = float(h.start_time)
        while tp_idx + 1 < n_tp and t >= tps[tp_idx + 1].start_time - 1.0:
            tp_idx += 1
        tp = tps[tp_idx]
        beat_ms = 60000.0 / tp.bpm
        slot_ms = beat_ms / 24.0
        pos = (t - tp.start_time) / slot_ms
        err_ms = abs(pos - round(pos)) * slot_ms
        if err_ms <= 12.0:
            snapped += 1
    snap_rate = snapped / len(objs)

    # Estimate total beats across active chart span
    total_beats = 0.0
    cur_t = float(first_ms)
    tp_idx = 0
    while tp_idx + 1 < n_tp and cur_t >= tps[tp_idx + 1].start_time:
        tp_idx += 1
    while cur_t < last_ms:
        nxt_tp_t = tps[tp_idx + 1].start_time if tp_idx + 1 < n_tp else float(last_ms)
        seg_end = min(float(last_ms), max(cur_t, nxt_tp_t))
        total_beats += (seg_end - cur_t) * tps[tp_idx].bpm / 60000.0
        cur_t = seg_end
        if tp_idx + 1 < n_tp and cur_t >= tps[tp_idx + 1].start_time:
            tp_idx += 1
        else:
            break

    # --- 4K Style Descriptors ---
    n_total = len(objs)
    lns = [h for h in objs if h.end_time > h.start_time]
    ln_ratio = len(lns) / n_total

    # Mean LN duration in beats (using first TP BPM as reference or local TP)
    ref_bpm = tps[0].bpm
    mean_ln_beats = (
        sum((h.end_time - h.start_time) * ref_bpm / 60000.0 for h in lns) / len(lns)
        if lns
        else 0.0
    )

    # Group into simultaneous chords (within 8 ms)
    chords: list[tuple[int, list[HitObject]]] = []
    for h in objs:
        if chords and abs(h.start_time - chords[-1][0]) <= 8:
            chords[-1][1].append(h)
        else:
            chords.append((h.start_time, [h]))

    n_chords = max(1, len(chords))
    c_sizes = [min(4, len({o.lane for o in grp})) for _, grp in chords]
    single_ratio = sum(1 for c in c_sizes if c == 1) / n_chords
    jump_ratio = sum(1 for c in c_sizes if c == 2) / n_chords
    hand_ratio = sum(1 for c in c_sizes if c == 3) / n_chords
    quad_ratio = sum(1 for c in c_sizes if c == 4) / n_chords

    # Minijacks & anchors (same-lane consecutive hits < 200 ms)
    last_lane_t: dict[int, int] = {}
    minijacks = 0
    for h in objs:
        prev = last_lane_t.get(h.lane)
        if prev is not None and 10 <= (h.start_time - prev) <= 200:
            minijacks += 1
        last_lane_t[h.lane] = h.start_time
    minijack_ratio = minijacks / n_total

    # LN overlap rate (fraction of notes falling while another lane holds an LN)
    active_lns: list[tuple[int, int]] = []  # (end_time, lane)
    ln_overlaps = 0
    for h in objs:
        active_lns = [(et, ln) for (et, ln) in active_lns if et > h.start_time + 20]
        if any(ln != h.lane for _, ln in active_lns):
            ln_overlaps += 1
        if h.end_time > h.start_time + 20:
            active_lns.append((h.end_time, h.lane))
    ln_overlap_rate = ln_overlaps / n_total

    # Hand balance (L1+L2 vs L3+L4)
    left_count = sum(1 for h in objs if h.lane <= 2)
    hand_balance = left_count / n_total

    # 1-second NPS density std (steady stamina vs spiky tech)
    n_secs = max(1, int(math.ceil(active_ms / 1000.0)))
    sec_counts = [0] * n_secs
    for h in objs:
        idx = min(n_secs - 1, max(0, (h.start_time - first_ms) // 1000))
        sec_counts[idx] += 1
    mean_nps = sum(sec_counts) / n_secs
    density_std = math.sqrt(sum((c - mean_nps) ** 2 for c in sec_counts) / n_secs)

    return {
        "valid": True,
        "active_length_ms": active_ms,
        "num_beats": int(round(total_beats)),
        "min_bpm": min_bpm,
        "max_bpm": max_bpm,
        "num_svs": num_svs,
        "svs_per_min": round(svs_per_min, 2),
        "min_sv": round(min_sv, 4),
        "max_sv": round(max_sv, 4),
        "snap_rate": round(snap_rate, 4),
        "style": {
            "ln_ratio": round(ln_ratio, 4),
            "mean_ln_beats": round(mean_ln_beats, 3),
            "ln_overlap_rate": round(ln_overlap_rate, 4),
            "single_ratio": round(single_ratio, 4),
            "jump_ratio": round(jump_ratio, 4),
            "hand_ratio": round(hand_ratio, 4),
            "quad_ratio": round(quad_ratio, 4),
            "minijack_ratio": round(minijack_ratio, 4),
            "hand_balance": round(hand_balance, 4),
            "mean_nps": round(mean_nps, 3),
            "density_std": round(density_std, 3),
        },
    }
