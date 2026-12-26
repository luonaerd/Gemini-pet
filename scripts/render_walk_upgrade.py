"""Render ultra-smooth 60fps full-body walk & float animations using:
  1. OpenCV DIS bidirectional optical-flow morphing across 8 aligned walk keyframes
     (pure linear phase velocity — zero per-frame ease stutter, zero double-leg ghosting).
  2. Live2D-style full-body upper-body rig (shoulder-pivoted alternating arm swing,
     cheerful head bounce/tilt, billowing streaming hair wave, bouncy cat ears & ahoge,
     flaring skirt, wagging cat tail).
  3. Optical-flow lead-in & lead-out via 25-degree turnaround transition frames.

用法:
  python scripts/render_walk_upgrade.py
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label

from _common import CHARACTER_DIR, STEP04_DIR, get_ffmpeg
from anim_engine import (
    DeformParams,
    OpticalFlowPair,
    build_flow_sequence,
    deform_and_transform_canvas,
    make_canvas_rig,
    sample_flow_sequence,
    warp_rgba_affine,
)
from render_chibi_anims import (
    CENTER_X,
    FEET_Y,
    FPS,
    H,
    POSES_DIR,
    STAND_H,
    W,
    SpriteAsset,
    _bell,
    _draw_four_star,
    _ease_in_out,
    _encode_frames,
    _twitch,
)

WALK_SHEET_SRC = Path(
    r"C:\Users\pc\.gemini\antigravity\brain\58f375e6-5201-494b-aaf5-3d123cda5d7d\gemini_neko_walk_spritesheet_v3_1797922515285.jpg"
)
WALK_SHEET_DST = CHARACTER_DIR / "poses_walk_8f.png"
WALK_DIR = POSES_DIR / "walk_cycle"
TURN_LEFT_DIR = POSES_DIR / "turn_left"


def _extract_clean_rgba(crop_im: Image.Image) -> Image.Image:
    rgb = np.array(crop_im.convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    lum = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    is_bg = (lum > 236) & (sat < 18)

    ext = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_bg[y, x] and not ext[y, x]:
                ext[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg[y, x] and not ext[y, x]:
                ext[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not ext[ny, nx] and is_bg[ny, nx]:
                ext[ny, nx] = True
                q.append((ny, nx))

    fys, fxs = np.where(~ext)
    if len(fxs) > 0:
        fx1, fx2, fy1, fy2 = fxs.min(), fxs.max(), fys.min(), fys.max()
        fw, fh = fx2 - fx1 + 1, fy2 - fy1 + 1
        pure_w = (lum > 245) & (sat < 8) & (~ext)
        lbl, n = label(pure_w)
        for i in range(1, n + 1):
            pys, pxs = np.where(lbl == i)
            if len(pxs) < 30:
                continue
            rx = (pxs.mean() - fx1) / fw
            ry = (pys.mean() - fy1) / fh
            if (rx < 0.22 or rx > 0.78) and 0.36 < ry < 0.88:
                ext[lbl == i] = True

    alpha = np.where(ext, 0.0, 255.0)
    border_ring = binary_dilation(ext, iterations=2) & (~ext)
    b_ys, b_xs = np.where(border_ring)
    for y, x in zip(b_ys, b_xs):
        if lum[y, x] > 185 and sat[y, x] < 35:
            t = np.clip((246.0 - lum[y, x]) / 62.0, 0.0, 1.0)
            alpha[y, x] = t * 255.0
            rgb[y, x] = np.clip(rgb[y, x] * 0.45 + np.array([48, 36, 70]) * 0.55, 0, 255).astype(np.uint8)

    rgba = np.dstack([rgb, alpha.astype(np.uint8)])
    oys, oxs = np.where(rgba[:, :, 3] > 16)
    x1, x2 = max(0, int(oxs.min()) - 4), min(w, int(oxs.max()) + 5)
    y1, y2 = max(0, int(oys.min()) - 4), min(h, int(oys.max()) + 5)
    return Image.fromarray(rgba[y1:y2, x1:x2], mode="RGBA")


def _load_or_extract_walk_frames() -> list[SpriteAsset]:
    WALK_DIR.mkdir(parents=True, exist_ok=True)
    cached = [WALK_DIR / f"f{idx + 1}.png" for idx in range(8)]
    if all(p.is_file() for p in cached):
        raws = [Image.open(p).convert("RGBA") for p in cached]
    else:
        sheet = Image.open(WALK_SHEET_SRC if WALK_SHEET_SRC.is_file() else WALK_SHEET_DST).convert("RGB")
        sheet.save(WALK_SHEET_DST)
        arr = np.array(sheet, dtype=np.uint8)
        sh, sw, _ = arr.shape
        lum = arr.mean(axis=2)
        sat = arr.max(axis=2) - arr.min(axis=2)
        fg = ~((lum > 240) & (sat < 14))
        fg_conn = binary_dilation(fg, iterations=4)
        lbl, n = label(fg_conn)
        comps = []
        for i in range(1, n + 1):
            ys, xs = np.where(lbl == i)
            if len(xs) < 4000:
                continue
            comps.append((len(xs), int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        comps.sort(key=lambda t: t[0], reverse=True)
        top8 = comps[:8]
        assert len(top8) == 8, f"Expected 8 character components, found {len(top8)}"
        top8.sort(key=lambda t: (t[2] + t[4]) / 2.0)
        ordered = sorted(top8[:4], key=lambda t: (t[1] + t[3]) / 2.0) + sorted(top8[4:], key=lambda t: (t[1] + t[3]) / 2.0)
        raws = []
        pad = 8
        for idx, (_, x1, y1, x2, y2) in enumerate(ordered):
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(sw, x2 + pad + 1), min(sh, y2 + pad + 1)
            sub_rgb = arr[cy1:cy2, cx1:cx2].copy()
            sub_lbl = lbl[cy1:cy2, cx1:cx2]
            box_ids, counts = np.unique(sub_lbl[sub_lbl > 0], return_counts=True)
            main_id = int(box_ids[np.argmax(counts)])
            sub_rgb[(sub_lbl > 0) & (sub_lbl != main_id)] = 255
            sp_im = _extract_clean_rgba(Image.fromarray(sub_rgb, mode="RGB"))
            sp_im.save(WALK_DIR / f"f{idx + 1}.png")
            raws.append(sp_im)

    mean_h = sum(float(im.height) for im in raws) / len(raws)
    assets: list[SpriteAsset] = []
    for im in raws:
        scale = STAND_H / mean_h
        nw = max(2, int(round(im.width * scale)))
        nh = max(2, int(round(im.height * scale)))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        arr = np.array(resized)
        ys, xs = np.where(arr[:, :, 3] > 32)
        y_min, y_max = int(ys.min()), int(ys.max())
        head_cut = y_min + int((y_max - y_min) * 0.52)
        head_xs = xs[ys <= head_cut]
        sa = SpriteAsset.__new__(SpriteAsset)
        sa.img = resized
        sa.med_x = float(np.median(head_xs)) if len(head_xs) else nw / 2.0
        sa.top_y = float(y_min)
        sa.bottom_y = float(y_min) + STAND_H * 0.96
        sa._rig = None
        assets.append(sa)
    return assets


def _to_canvas(sp: SpriteAsset) -> Image.Image:
    return warp_rgba_affine(sp.img, W, H, sp.med_x, sp.bottom_y, CENTER_X, FEET_Y)


def main() -> int:
    get_ffmpeg()
    STEP04_DIR.mkdir(parents=True, exist_ok=True)
    walk_frames = _load_or_extract_walk_frames()
    stand = SpriteAsset(POSES_DIR / "stand.png", STAND_H)
    happy = SpriteAsset(POSES_DIR / "happy.png", STAND_H * 0.94)

    # Pre-align all walk frames + stand (+ intermediate 25° turn frame if present) on canvas
    walk_canvases = [_to_canvas(sa) for sa in walk_frames]
    stand_canvas = _to_canvas(stand)
    happy_canvas = _to_canvas(happy)

    t2_path = TURN_LEFT_DIR / "t2.png"
    if t2_path.is_file():
        t2_sp = SpriteAsset(t2_path, STAND_H)
        t2_canvas = _to_canvas(t2_sp)
        lead_in_frames = [stand_canvas, t2_canvas, walk_canvases[0]]
        lead_out_frames = [walk_canvases[0], t2_canvas, stand_canvas]
    else:
        lead_in_frames = [stand_canvas, walk_canvases[0]]
        lead_out_frames = [walk_canvases[0], stand_canvas]

    print("[INFO] Precomputing DIS optical flow for 8-frame walk loop & transitions...", flush=True)
    walk_pairs = build_flow_sequence(walk_canvases, closed_loop=True, max_disp=44.0)
    lead_in_pairs = build_flow_sequence(lead_in_frames, closed_loop=False, max_disp=46.0)
    lead_out_pairs = build_flow_sequence(lead_out_frames, closed_loop=False, max_disp=46.0)
    float_in_pair = OpticalFlowPair(stand_canvas, walk_canvases[3], max_disp=46.0)
    float_pose_pair = OpticalFlowPair(walk_canvases[3], happy_canvas, max_disp=46.0)

    canvas_rig = make_canvas_rig(W, H, CENTER_X, FEET_Y, STAND_H, body_w=206.0)

    # 1. 星光轻快小跑 (4.2s @ 60fps: DIS optical-flow gait + full upper-body arm/head/hair/ear/skirt/tail motion!)
    def anim_smooth_walk(i: int, n: int) -> Image.Image:
        t = i / n
        lead = 0.107  # ~0.45s (matches config leadSec=0.45)
        tail = 0.893  # ~0.45s (matches config tailSec=0.45)

        # 4.0 full 8-frame cycles (8 brisk footsteps in 3.30s = ~2.42 steps/sec, pure linear velocity!)
        cycles = 4.0
        if t <= lead:
            phase = 0.0
            u_in = _ease_in_out(t / lead)
            base_frame = sample_flow_sequence(lead_in_frames, lead_in_pairs, u_in * (len(lead_in_frames) - 1))
        elif t >= tail:
            phase = cycles
            u_out = _ease_in_out((t - tail) / (1.0 - tail))
            base_frame = sample_flow_sequence(lead_out_frames, lead_out_pairs, u_out * (len(lead_out_frames) - 1))
        else:
            phase = ((t - lead) / (tail - lead)) * cycles
            # Pure linear phase (NO per-frame ease-in-out!) -> continuous silky 60fps gait
            pos = (phase % 1.0) * 8.0
            base_frame = sample_flow_sequence(walk_canvases, walk_pairs, pos, closed_loop=True)

        # Smooth movement envelope so upper-body motion ramps cleanly in & out
        move_env = _bell(t, 0.02, 0.98, ramp=0.09)
        cycle_ang = phase * 2.0 * math.pi  # 1 full period = 2 footsteps (left + right)
        step_ang = cycle_ang * 2.0         # 1 full period = 1 footstep

        # Physical double-bounce per 8-frame cycle (contact low -> passing high -> contact low -> passing high)
        bounce = (0.5 - 0.5 * math.cos(step_ang)) * move_env
        bounce_lag = (0.5 - 0.5 * math.cos(step_ang - 0.65)) * move_env
        stride_sin = math.sin(cycle_ang) * move_env
        stride_cos = math.cos(cycle_ang) * move_env

        dy = -7.2 * bounce
        sy = 1.0 + 0.016 * (bounce - 0.35) * move_env
        sx = 1.0 / math.sqrt(sy)
        # Subtle natural forward lean with minimal body twist
        rot = (-1.6 + 0.8 * stride_sin) * move_env

        # Natural restrained upper-body motion: steady head/neck (zero neck shear!),
        # light alternating arm swing, soft flowing hair wave, bouncy ears/ahoge & wagging tail.
        ear_perk = -2.8 * _twitch(t, 0.42, 0.04)
        deform = DeformParams(
            head_rot_deg=1.1 * math.sin(cycle_ang - 0.25) * move_env,
            head_dy=-1.6 * bounce_lag,
            head_dx=0.0,
            ahoge_sway=(4.2 * math.sin(step_ang - 0.85) + 1.8) * move_env,
            ahoge_bob=-2.4 * bounce_lag,
            ear_l_bob=(-2.2 * bounce_lag + 0.8 * stride_sin + ear_perk) * move_env,
            ear_r_bob=(-2.2 * bounce_lag - 0.8 * stride_sin + ear_perk) * move_env,
            hair_sway=(6.2 * (0.55 + 0.45 * math.sin(step_ang - 0.75))) * move_env,
            hair_lift=(-4.2 * bounce_lag + 1.2) * move_env,
            hair_phase=step_ang,
            chest_expand=1.2 * bounce,
            torso_sway=0.0,
            arm_l_rot_deg=10.5 * stride_sin,
            arm_r_rot_deg=-10.5 * stride_sin,
            arm_l_dy=-2.6 * stride_sin + 1.0 * bounce,
            arm_r_dy=2.6 * stride_sin + 1.0 * bounce,
            arm_sway=1.2 * stride_cos,
            skirt_sway=2.6 * stride_sin,
            skirt_flare=2.2 * bounce,
            tail_wag_y=8.2 * (0.35 + 0.65 * move_env),
            tail_wag_x=3.5 * move_env,
            tail_phase=step_ang,
        )

        c = deform_and_transform_canvas(
            base_frame,
            canvas_rig,
            deform,
            CENTER_X,
            FEET_Y,
            dy=dy,
            sx=sx,
            sy=sy,
            rot_deg=rot,
        )

        # Trailing soft starlight step sparks behind feet
        if move_env > 0.15:
            for k in range(4):
                su = (phase * 1.6 + k * 0.25) % 1.0
                px = 352 + su * 88
                py = 318 - su * 22 + math.sin(su * 6.28) * 4
                sa = move_env * math.sin(su * math.pi) * 0.8
                col = (184, 166, 255) if k % 2 == 0 else (245, 196, 94)
                _draw_four_star(c, px, py, 6.2 * (1.0 - 0.3 * su), col, sa, rot_deg=su * 140)
        return c

    # 2. 星光漂浮漫步 (4.2s @ 60fps: anti-gravity float + billowing hair, gently swimming arms & stardust wake)
    def anim_smooth_float(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        blend = _bell(t, 0.06, 0.94, ramp=0.11)
        dy = (-22.0 + 6.0 * math.sin(tau * 2.5)) * blend
        rot = (-2.6 + 1.0 * math.sin(tau * 2.0)) * blend
        sy = 1.0 + 0.012 * math.cos(tau * 2.5)
        sx = 1.0 / math.sqrt(sy)

        sub = 0.5 + 0.5 * math.sin(tau * 2.0)
        if blend < 0.98:
            base_frame = float_in_pair.interpolate(blend)
        else:
            base_frame = float_pose_pair.interpolate(sub * 0.42)

        deform = DeformParams(
            head_rot_deg=1.2 * math.sin(tau * 2.0 - 0.4) * blend,
            head_dy=-1.2 * math.cos(tau * 2.5) * blend,
            ahoge_sway=4.5 * math.sin(tau * 2.5 - 0.7) * blend,
            ahoge_bob=-2.0 * math.sin(tau * 2.5) * blend,
            ear_l_bob=-1.8 * blend + 1.0 * math.sin(tau * 2.5),
            ear_r_bob=-1.8 * blend - 1.0 * math.sin(tau * 2.5),
            hair_sway=6.5 * blend,
            hair_lift=(-4.8 + 2.2 * math.sin(tau * 2.5 - 0.6)) * blend,
            hair_phase=tau * 2.5,
            arm_l_rot_deg=8.0 * math.sin(tau * 2.0) * blend,
            arm_r_rot_deg=-8.0 * math.sin(tau * 2.0) * blend,
            skirt_sway=3.2 * math.sin(tau * 2.0 - 0.5) * blend,
            skirt_flare=2.2 * blend,
            tail_wag_y=7.5,
            tail_wag_x=3.2,
            tail_phase=tau * 3.0,
        )
        c = deform_and_transform_canvas(
            base_frame,
            canvas_rig,
            deform,
            CENTER_X,
            FEET_Y,
            dy=dy,
            sx=sx,
            sy=sy,
            rot_deg=rot,
        )
        if blend > 0.1:
            for k in range(5):
                su = (t * 2.4 + k * 0.2) % 1.0
                px = 318 + su * 108 - 12
                py = 314 + dy * 0.55 + math.sin(su * 6.28 + k) * 8
                sa = blend * math.sin(su * math.pi)
                col = (150, 184, 250) if k % 2 == 0 else (206, 162, 248)
                _draw_four_star(c, px, py, 7.2, col, sa, rot_deg=su * 180)
        return c

    for name, sec, fn in (("星光轻快小跑", 4.2, anim_smooth_walk), ("星光漂浮漫步", 4.2, anim_smooth_float)):
        frames = int(round(sec * FPS))
        dst = STEP04_DIR / f"{name}.webm"
        _encode_frames(dst, frames, fn)
        print(f"[OK] {name}.webm ({sec:.1f}s, {frames}f) -> {dst.stat().st_size / 1024:.0f} KB", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
