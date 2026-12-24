"""Broadcast-grade metering proof sheet (PNG) & live playhead animation (GIF) renderer."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from duckmix.demo import generate_demo_tracks
from duckmix.dsp import MixResult, mix_and_master
from duckmix.io import AudioBuffer
from duckmix.presets import list_presets

# Dark broadcast console palette
BG_OUTER = (11, 14, 20)
BG_PANEL = (17, 22, 31)
BG_CARD = (22, 28, 40)
BORDER = (38, 48, 66)
GRID_LINE = (31, 40, 56)
TEXT_MAIN = (236, 241, 249)
TEXT_MUTED = (146, 160, 184)
TEXT_DIM = (96, 110, 134)

CYAN = (56, 211, 232)
CYAN_FILL = (28, 108, 128)
GOLD = (245, 180, 65)
GOLD_DIM = (94, 78, 52)
CORAL = (248, 108, 94)
CORAL_FILL = (108, 40, 42)
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
WHITE = (255, 255, 255)


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if mono:
        if bold:
            candidates += [
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            ]
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
    else:
        if bold:
            candidates += [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _waveform_bins(audio: AudioBuffer, num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-column (peak, rms) amplitude envelopes in [0, 1]."""
    mono = audio.to_mono()
    n = mono.shape[0]
    if n == 0 or num_bins <= 0:
        return np.zeros(max(1, num_bins)), np.zeros(max(1, num_bins))
    edges = np.linspace(0, n, num_bins + 1, dtype=np.int64)
    peaks = np.zeros(num_bins, dtype=np.float64)
    rms = np.zeros(num_bins, dtype=np.float64)
    for i in range(num_bins):
        s, e = int(edges[i]), int(edges[i + 1])
        if e > s:
            seg = mono[s:e]
            peaks[i] = float(np.max(np.abs(seg)))
            rms[i] = float(np.sqrt(np.mean(seg * seg)))
    return peaks, rms


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _draw_waveform_lane(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    peaks: np.ndarray,
    rms: np.ndarray,
    peak_color: tuple[int, int, int],
    rms_color: tuple[int, int, int],
    *,
    scale_max: float | None = None,
    ghost_peaks: np.ndarray | None = None,
    ghost_color: tuple[int, int, int] | None = None,
) -> None:
    x0, y0, x1, y1 = box
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    mid = (y0 + y1) * 0.5
    half_h = h * 0.44

    # Subtle horizontal reference grid
    draw.line([(x0, int(mid)), (x1, int(mid))], fill=GRID_LINE, width=1)
    for frac in (-0.5, 0.5):
        gy = int(mid + frac * half_h)
        draw.line([(x0, gy), (x1, gy)], fill=(23, 30, 43), width=1)

    norm = scale_max if scale_max is not None else max(float(np.max(peaks)) if peaks.size else 1.0, 1e-6)
    norm = max(norm, 1e-6)

    if ghost_peaks is not None and ghost_color is not None:
        g_bins = ghost_peaks
        for i in range(min(w, g_bins.size)):
            amp = min(1.0, float(g_bins[i]) / norm) * half_h
            if amp >= 0.8:
                px = x0 + i
                draw.line([(px, int(mid - amp)), (px, int(mid + amp))], fill=ghost_color, width=1)

    for i in range(min(w, peaks.size)):
        px = x0 + i
        p_amp = min(1.0, float(peaks[i]) / norm) * half_h
        r_amp = min(1.0, float(rms[i]) / norm) * half_h
        if p_amp >= 0.8:
            draw.line([(px, int(mid - p_amp)), (px, int(mid + p_amp))], fill=rms_color, width=1)
        if r_amp >= 0.8:
            draw.line([(px, int(mid - r_amp)), (px, int(mid + r_amp))], fill=peak_color, width=1)


def _draw_gr_lane(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    times_s: np.ndarray,
    gr_db: np.ndarray,
    duration_s: float,
    min_db: float = -18.0,
    font_mono: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> None:
    x0, y0, x1, y1 = box
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)

    def db_to_y(db: float) -> int:
        clamped = max(min_db, min(0.0, db))
        frac = (0.0 - clamped) / abs(min_db)
        return int(round(y0 + 8 + frac * (h - 16)))

    for db_tick in (0.0, -6.0, -12.0, -18.0):
        gy = db_to_y(db_tick)
        draw.line([(x0, gy), (x1, gy)], fill=GRID_LINE, width=1)
        if font_mono is not None:
            draw.text((x0 + 6, gy - 12 if db_tick < 0 else gy + 2), f"{int(db_tick)} dB", fill=TEXT_DIM, font=font_mono)

    if times_s.size < 2 or duration_s <= 0:
        return

    xs = np.linspace(0.0, duration_s, w)
    interp_gr = np.interp(xs, times_s, gr_db)
    y_zero = db_to_y(0.0)

    poly: list[tuple[int, int]] = [(x0, y_zero)]
    line_pts: list[tuple[int, int]] = []
    for i in range(w):
        px = x0 + i
        py = db_to_y(float(interp_gr[i]))
        poly.append((px, py))
        line_pts.append((px, py))
    poly.append((x0 + w - 1, y_zero))

    draw.polygon(poly, fill=CORAL_FILL)
    draw.line(line_pts, fill=CORAL, width=2)


def _draw_lufs_lane(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    result: MixResult,
    font_mono: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> None:
    x0, y0, x1, y1 = box
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    rep = result.loudness_after
    duration_s = max(result.master.duration_s, 1e-6)

    top_lufs = -6.0
    bot_lufs = -30.0

    def lufs_to_y(val: float) -> int:
        clamped = max(bot_lufs, min(top_lufs, val))
        frac = (top_lufs - clamped) / (top_lufs - bot_lufs)
        return int(round(y0 + 8 + frac * (h - 16)))

    for tick in (-6.0, -14.0, -23.0, -30.0):
        gy = lufs_to_y(tick)
        draw.line([(x0, gy), (x1, gy)], fill=GRID_LINE, width=1)
        if font_mono is not None:
            draw.text((x0 + 6, gy - 12 if tick < -6 else gy + 2), f"{int(tick)} LUFS", fill=TEXT_DIM, font=font_mono)

    # Dashed target LUFS line
    ty = lufs_to_y(result.target_lufs)
    for dx in range(x0, x1, 14):
        draw.line([(dx, ty), (min(dx + 8, x1), ty)], fill=GOLD, width=2)
    if font_mono is not None:
        draw.text((x1 - 165, ty - 16), f"TARGET {result.target_lufs:.1f} LUFS", fill=GOLD, font=font_mono)

    if rep.times_s.size >= 2:
        xs = np.linspace(0.0, duration_s, w)
        m_vals = np.interp(xs, rep.times_s, rep.momentary_lufs)
        s_vals = np.interp(xs, rep.times_s, rep.short_term_lufs)

        m_pts = [(x0 + i, lufs_to_y(float(m_vals[i]))) for i in range(w)]
        s_pts = [(x0 + i, lufs_to_y(float(s_vals[i]))) for i in range(w)]
        draw.line(m_pts, fill=VIOLET, width=2)
        draw.line(s_pts, fill=EMERALD, width=3)


def _draw_led_meter(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    value_db: float,
    min_db: float,
    max_db: float,
    invert: bool = False,
) -> None:
    """Draw segmented broadcast LED meter bar."""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=4, fill=(10, 14, 21), outline=BORDER, width=1)
    segs = 18
    pad = 4
    inner_h = max(1, (y1 - y0) - 2 * pad)
    seg_h = max(2, int(inner_h / segs) - 2)
    frac = (value_db - min_db) / max(max_db - min_db, 1e-6)
    frac = max(0.0, min(1.0, frac))
    lit = int(round(frac * segs))

    for i in range(segs):
        idx = (segs - 1 - i) if not invert else i
        sy0 = y0 + pad + int(i * inner_h / segs)
        sy1 = min(y1 - pad, sy0 + seg_h)
        is_on = idx < lit
        if invert:
            col = CORAL if is_on else (36, 22, 26)
        else:
            ratio = idx / float(segs)
            if ratio > 0.84:
                col = CORAL if is_on else (42, 24, 28)
            elif ratio > 0.65:
                col = GOLD if is_on else (42, 36, 24)
            else:
                col = EMERALD if is_on else (20, 40, 35)
        draw.rectangle([(x0 + 4, sy0), (x1 - 4, sy1)], fill=col)


def render_proof_sheet(
    output_path: str | Path,
    *,
    voice: AudioBuffer | None = None,
    bgm: AudioBuffer | None = None,
    primary_preset: str = "youtube-doc",
    width: int = 1920,
    height: int = 1200,
) -> Path:
    """Render high-resolution broadcast metering proof sheet across all built-in presets."""
    if voice is None or bgm is None:
        voice, bgm = generate_demo_tracks(duration_s=12.0, sample_rate=48000, seed=42)

    presets = list_presets()
    results: dict[str, MixResult] = {}
    for p in presets:
        results[p.name] = mix_and_master(voice, bgm, preset=p.name)

    primary = results.get(primary_preset) or results[presets[0].name]

    img = Image.new("RGB", (width, height), BG_OUTER)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(15, bold=False)
    f_sec = _load_font(15, bold=True)
    f_mono_lg = _load_font(20, bold=True, mono=True)
    f_mono = _load_font(13, bold=False, mono=True)
    f_mono_b = _load_font(13, bold=True, mono=True)

    # Header bar
    _draw_rounded_rect(draw, (24, 20, width - 24, 108), 12, BG_PANEL, BORDER, 1)
    draw.text((46, 34), "DUCKMIX  v1.0.0", fill=TEXT_MAIN, font=f_title)
    draw.text(
        (46, 70),
        "Broadcast Narration Mastering  •  ITU-R BS.1770-4 / EBU R128  •  Lookahead Sidechain BGM Ducking",
        fill=TEXT_MUTED,
        font=f_sub,
    )

    # Header readout pills
    rep = primary.loudness_after
    pills = [
        ("PRESET", primary.preset_name.upper(), CYAN),
        ("INTEGRATED", f"{rep.integrated_lufs:+.1f} LUFS", EMERALD),
        ("TRUE PEAK", f"{rep.true_peak_dbtp:+.2f} dBTP", GOLD),
        ("MAX DUCK GR", f"{primary.max_duck_gr_db:.1f} dB", CORAL),
        ("LRA", f"{rep.lra_lu:.1f} LU", VIOLET),
    ]
    px = width - 46
    for label, val, accent in reversed(pills):
        pw = 186
        px -= pw
        _draw_rounded_rect(draw, (px, 32, px + pw, 96), 8, BG_CARD, BORDER, 1)
        draw.rectangle([(px + 1, 33), (px + 5, 95)], fill=accent)
        draw.text((px + 16, 40), label, fill=TEXT_MUTED, font=f_mono)
        draw.text((px + 16, 60), val, fill=TEXT_MAIN, font=f_mono_lg)
        px -= 12

    # 4 Main Waveform & Metering Lanes
    lane_x0 = 24
    lane_x1 = width - 24
    inner_x0 = 44
    inner_x1 = width - 44
    lane_w = inner_x1 - inner_x0

    v_pk, v_rms = _waveform_bins(primary.voice_processed, lane_w)
    b_pre_pk, _ = _waveform_bins(primary.bgm_before, lane_w)
    b_post_pk, b_post_rms = _waveform_bins(primary.bgm_ducked, lane_w)
    bgm_scale = max(float(np.max(b_pre_pk)), float(np.max(b_post_pk)), 1e-6)

    lanes = [
        ("01  VOICE NARRATION  (CLEANED SIDECHAIN KEY — HPF + PRESENCE EQ + SOFT-KNEE COMP)", 124, 286),
        ("02  BGM STEREO BED  (BEFORE vs. AFTER LOOKAHEAD SIDECHAIN DUCKING)", 300, 476),
        ("03  SIDECHAIN GAIN REDUCTION ENVELOPE  (LOOKAHEAD 30 ms • ATTACK 35 ms • HOLD 140 ms • RELEASE 420 ms)", 490, 666),
        ("04  EBU R128 LOUDNESS TIMELINE  (400 ms MOMENTARY  /  3 s SHORT-TERM  /  TARGET LINE)", 680, 864),
    ]

    for idx, (title, ly0, ly1) in enumerate(lanes):
        _draw_rounded_rect(draw, (lane_x0, ly0, lane_x1, ly1), 10, BG_PANEL, BORDER, 1)
        draw.text((inner_x0, ly0 + 10), title, fill=TEXT_MAIN, font=f_sec)
        plot_box = (inner_x0, ly0 + 36, inner_x1, ly1 - 14)
        draw.rectangle(plot_box, fill=(12, 16, 23), outline=GRID_LINE, width=1)

        if idx == 0:
            _draw_waveform_lane(draw, plot_box, v_pk, v_rms, CYAN, CYAN_FILL)
            draw.text((inner_x1 - 210, ly0 + 12), "PEAK + RMS ENVELOPE", fill=CYAN, font=f_mono_b)
        elif idx == 1:
            _draw_waveform_lane(
                draw,
                plot_box,
                b_post_pk,
                b_post_rms,
                GOLD,
                (176, 126, 40),
                scale_max=bgm_scale,
                ghost_peaks=b_pre_pk,
                ghost_color=GOLD_DIM,
            )
            draw.text((inner_x1 - 310, ly0 + 12), "DIM: ORIGINAL BGM   |   GOLD: DUCKED BGM", fill=GOLD, font=f_mono_b)
        elif idx == 2:
            _draw_gr_lane(draw, plot_box, primary.gr_times_s, primary.gain_reduction_db, primary.master.duration_s, -18.0, f_mono)
            draw.text((inner_x1 - 230, ly0 + 12), f"MAX REDUCTION: {primary.max_duck_gr_db:.1f} dB", fill=CORAL, font=f_mono_b)
        elif idx == 3:
            _draw_lufs_lane(draw, plot_box, primary, f_mono)
            draw.text((inner_x1 - 340, ly0 + 12), "VIOLET: MOMENTARY   |   GREEN: SHORT-TERM", fill=EMERALD, font=f_mono_b)

    # Time axis ticks along bottom of Lane 4
    dur = primary.master.duration_s
    for sec in range(0, int(math.floor(dur)) + 1, 2):
        tx = inner_x0 + int((sec / max(dur, 1e-6)) * lane_w)
        draw.line([(tx, 850), (tx, 860)], fill=TEXT_DIM, width=1)
        draw.text((tx + 4, 848), f"{sec:02d}s", fill=TEXT_DIM, font=f_mono)

    # Bottom Row: 4 Broadcast Preset Comparison Cards
    card_y0 = 882
    card_y1 = height - 24
    gap = 18
    total_w = width - 48
    card_w = (total_w - gap * (len(presets) - 1)) // len(presets)

    for i, p in enumerate(presets):
        r = results[p.name]
        la = r.loudness_after
        lb = r.loudness_before
        cx0 = 24 + i * (card_w + gap)
        cx1 = cx0 + card_w
        is_primary = p.name == primary.preset_name
        _draw_rounded_rect(
            draw,
            (cx0, card_y0, cx1, card_y1),
            12,
            BG_PANEL,
            CYAN if is_primary else BORDER,
            2 if is_primary else 1,
        )

        # Card header
        draw.text((cx0 + 18, card_y0 + 16), p.label, fill=TEXT_MAIN, font=f_sec)
        draw.text((cx0 + 18, card_y0 + 38), f"preset: {p.name}", fill=CYAN if is_primary else TEXT_MUTED, font=f_mono_b)

        # Left vertical LUFS LED meter + GR LED meter
        m_y0 = card_y0 + 68
        m_y1 = card_y1 - 36
        _draw_led_meter(draw, (cx0 + 18, m_y0, cx0 + 48, m_y1), la.integrated_lufs, -30.0, -6.0, invert=False)
        draw.text((cx0 + 16, m_y1 + 6), "LUFS", fill=TEXT_DIM, font=f_mono)

        _draw_led_meter(draw, (cx0 + 60, m_y0, cx0 + 88, m_y1), abs(r.max_duck_gr_db), 0.0, 18.0, invert=True)
        draw.text((cx0 + 64, m_y1 + 6), "GR", fill=TEXT_DIM, font=f_mono)

        # Right metrics table
        tx = cx0 + 108
        rows = [
            ("Target LUFS", f"{p.target_lufs:+.1f} LUFS", GOLD),
            ("Measured", f"{la.integrated_lufs:+.2f} LUFS", EMERALD),
            ("Raw Input", f"{lb.integrated_lufs:+.2f} LUFS", TEXT_MUTED),
            ("True Peak", f"{la.true_peak_dbtp:+.2f} dBTP", TEXT_MAIN),
            ("Loudness LRA", f"{la.lra_lu:.1f} LU", VIOLET),
            ("Duck Depth", f"{r.max_duck_gr_db:.1f} dB", CORAL),
            ("Release", f"{p.duck_release_ms:.0f} ms", TEXT_MUTED),
        ]
        ry = m_y0 + 2
        for k, v, col in rows:
            draw.text((tx, ry), k, fill=TEXT_MUTED, font=f_mono)
            draw.text((cx1 - 128, ry), v, fill=col, font=f_mono_b)
            ry += 27

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG", optimize=True)
    return out


def render_demo_gif(
    output_path: str | Path,
    *,
    voice: AudioBuffer | None = None,
    bgm: AudioBuffer | None = None,
    preset: str = "youtube-doc",
    width: int = 960,
    height: int = 540,
    num_frames: int = 60,
    fps: int = 15,
) -> Path:
    """Render an animated GIF with a live playhead sweeping across ducking GR & LUFS meters."""
    if voice is None or bgm is None:
        voice, bgm = generate_demo_tracks(duration_s=10.0, sample_rate=48000, seed=42)

    res = mix_and_master(voice, bgm, preset=preset)
    dur = max(res.master.duration_s, 1e-6)

    f_title = _load_font(20, bold=True)
    f_sec = _load_font(12, bold=True)
    f_mono = _load_font(11, bold=False, mono=True)
    f_mono_b = _load_font(13, bold=True, mono=True)

    # Pre-render static background canvas once for speed and visual consistency
    base = Image.new("RGB", (width, height), BG_OUTER)
    bdraw = ImageDraw.Draw(base)

    _draw_rounded_rect(bdraw, (14, 12, width - 14, 62), 10, BG_PANEL, BORDER, 1)
    bdraw.text((28, 22), f"DUCKMIX STUDIO  •  {preset.upper()}", fill=TEXT_MAIN, font=f_title)
    bdraw.text((28, 45), "Live Lookahead Sidechain BGM Ducking & ITU-R BS.1770-4 Loudness Metering", fill=TEXT_MUTED, font=f_mono)

    # Plot area on left, live LED meters on right
    px0, px1 = 26, width - 196
    pw = px1 - px0
    meter_x0, meter_x1 = width - 180, width - 14
    _draw_rounded_rect(bdraw, (14, 72, width - 188, height - 14), 10, BG_PANEL, BORDER, 1)
    _draw_rounded_rect(bdraw, (meter_x0, 72, meter_x1, height - 14), 10, BG_PANEL, BORDER, 1)
    bdraw.text((meter_x0 + 14, 82), "LIVE METERS", fill=TEXT_MAIN, font=f_sec)

    v_pk, v_rms = _waveform_bins(res.voice_processed, pw)
    b_pre_pk, _ = _waveform_bins(res.bgm_before, pw)
    b_post_pk, b_post_rms = _waveform_bins(res.bgm_ducked, pw)
    bgm_scale = max(float(np.max(b_pre_pk)), float(np.max(b_post_pk)), 1e-6)

    lane_boxes = [
        ("VOICE NARRATION (SIDECHAIN KEY)", (px0, 96, px1, 186)),
        ("BGM BEFORE (DIM) vs. DUCKED (GOLD)", (px0, 210, px1, 302)),
        ("SIDECHAIN GAIN REDUCTION (dB)", (px0, 326, px1, 412)),
        ("MOMENTARY / SHORT-TERM LUFS", (px0, 436, px1, 514)),
    ]
    for idx, (label, box) in enumerate(lane_boxes):
        bdraw.text((box[0], box[1] - 16), label, fill=TEXT_MUTED, font=f_mono)
        bdraw.rectangle(box, fill=(12, 16, 23), outline=GRID_LINE, width=1)
        if idx == 0:
            _draw_waveform_lane(bdraw, box, v_pk, v_rms, CYAN, CYAN_FILL)
        elif idx == 1:
            _draw_waveform_lane(
                bdraw, box, b_post_pk, b_post_rms, GOLD, (176, 126, 40),
                scale_max=bgm_scale, ghost_peaks=b_pre_pk, ghost_color=GOLD_DIM
            )
        elif idx == 2:
            _draw_gr_lane(bdraw, box, res.gr_times_s, res.gain_reduction_db, dur, -18.0, f_mono)
        elif idx == 3:
            _draw_lufs_lane(bdraw, box, res, f_mono)

    frames: list[Image.Image] = []
    rep = res.loudness_after
    for fi in range(num_frames):
        frac = fi / float(max(num_frames - 1, 1))
        t_now = frac * dur
        play_x = px0 + int(round(frac * (pw - 1)))

        frame = base.copy()
        fdraw = ImageDraw.Draw(frame)

        # Sweeping playhead line across all 4 lanes
        for _, box in lane_boxes:
            fdraw.line([(play_x, box[1]), (play_x, box[3])], fill=WHITE, width=2)
        fdraw.polygon([(play_x - 5, 86), (play_x + 5, 86), (play_x, 95)], fill=WHITE)

        # Instantaneous values at playhead
        gr_now = float(np.interp(t_now, res.gr_times_s, res.gain_reduction_db)) if res.gr_times_s.size else 0.0
        m_now = float(np.interp(t_now, rep.times_s, rep.momentary_lufs)) if rep.times_s.size else rep.integrated_lufs

        # Live LED meters
        _draw_led_meter(fdraw, (meter_x0 + 18, 110, meter_x0 + 68, 360), m_now, -30.0, -6.0, invert=False)
        _draw_led_meter(fdraw, (meter_x0 + 96, 110, meter_x0 + 146, 360), abs(gr_now), 0.0, 18.0, invert=True)

        fdraw.text((meter_x0 + 24, 368), "LUFS", fill=EMERALD, font=f_mono_b)
        fdraw.text((meter_x0 + 108, 368), "GR", fill=CORAL, font=f_mono_b)

        # Digital readouts
        _draw_rounded_rect(fdraw, (meter_x0 + 12, 392, meter_x1 - 12, 514), 8, BG_CARD, BORDER, 1)
        fdraw.text((meter_x0 + 22, 402), f"TIME  {t_now:05.2f}s", fill=TEXT_MAIN, font=f_mono_b)
        fdraw.text((meter_x0 + 22, 426), f"MOM   {m_now:+.1f}", fill=EMERALD, font=f_mono_b)
        fdraw.text((meter_x0 + 22, 450), f"INT   {rep.integrated_lufs:+.1f}", fill=CYAN, font=f_mono_b)
        fdraw.text((meter_x0 + 22, 474), f"DUCK  {gr_now:+.1f} dB", fill=CORAL, font=f_mono_b)
        fdraw.text((meter_x0 + 22, 494), f"TP    {rep.true_peak_dbtp:+.2f} dBTP", fill=GOLD, font=f_mono)

        frames.append(frame.convert("P", palette=Image.ADAPTIVE, colors=128))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / max(fps, 1)))
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out
