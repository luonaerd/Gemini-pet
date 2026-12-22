"""Extract 8-frame walk-cycle sprite sheet with sub-pixel head alignment and render ultra-smooth walk animations.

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
    _blend_two_sprites,
    _composite_sprite,
    _draw_four_star,
    _ease_in_out,
    _encode_frames,
)

WALK_SHEET_SRC = Path(r"C:\Users\pc\.gemini\antigravity\brain\58f375e6-5201-494b-aaf5-3d123cda5d7d\gemini_neko_walk_spritesheet_v3_1797922515285.jpg")
WALK_SHEET_DST = CHARACTER_DIR / "poses_walk_8f.png"
WALK_DIR = POSES_DIR / "walk_cycle"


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

    # Clean enclosed hair-loop white gaps on far left/right outside torso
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


def _extract_8_frames() -> list[SpriteAsset]:
    WALK_DIR.mkdir(parents=True, exist_ok=True)
    if WALK_SHEET_SRC.is_file():
        sheet = Image.open(WALK_SHEET_SRC).convert("RGB")
        sheet.save(WALK_SHEET_DST)
    else:
        sheet = Image.open(WALK_SHEET_DST).convert("RGB")

    arr = np.array(sheet, dtype=np.uint8)
    sh, sw, _ = arr.shape
    lum = arr.mean(axis=2)
    sat = arr.max(axis=2) - arr.min(axis=2)
    fg = ~((lum > 240) & (sat < 14))
    # Dilate slightly so tiny detached hair lines / shoes belong to their own character,
    # without bridging the generous white gap between characters
    fg_conn = binary_dilation(fg, iterations=4)
    lbl, n = label(fg_conn)
    comps: list[tuple[int, int, int, int, int]] = []
    for i in range(1, n + 1):
        ys, xs = np.where(lbl == i)
        if len(xs) < 4000:
            continue
        comps.append((len(xs), int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    comps.sort(key=lambda t: t[0], reverse=True)
    top8 = comps[:8]
    assert len(top8) == 8, f"Expected 8 character components, found {len(top8)}"
    # Sort into Row 1 (top 4) and Row 2 (bottom 4), each left-to-right by center_x
    top8.sort(key=lambda t: (t[2] + t[4]) / 2.0)
    row1 = sorted(top8[:4], key=lambda t: (t[1] + t[3]) / 2.0)
    row2 = sorted(top8[4:], key=lambda t: (t[1] + t[3]) / 2.0)
    ordered = row1 + row2

    raws: list[Image.Image] = []
    head_heights: list[float] = []
    pad = 8
    for idx, (_, x1, y1, x2, y2) in enumerate(ordered):
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(sw, x2 + pad + 1), min(sh, y2 + pad + 1)
        # Mask out any pixels outside this component's label before matting so neighbors never bleed in
        sub_rgb = arr[cy1:cy2, cx1:cx2].copy()
        sub_lbl = lbl[cy1:cy2, cx1:cx2]
        # Find the dominant foreground component id inside the box center
        box_ids, counts = np.unique(sub_lbl[sub_lbl > 0], return_counts=True)
        main_id = int(box_ids[np.argmax(counts)])
        sub_rgb[(sub_lbl > 0) & (sub_lbl != main_id)] = 255
        sp_im = _extract_clean_rgba(Image.fromarray(sub_rgb, mode="RGB"))
        sp_im.save(WALK_DIR / f"f{idx + 1}.png")
        raws.append(sp_im)
        head_heights.append(float(sp_im.height))

    # Build aligned SpriteAssets: lock uniform scale from average height, and lock med_x to
    # upper-body (top 55%) x-median so swinging legs/tail never cause horizontal head wobble!
    mean_h = sum(head_heights) / len(head_heights)
    assets: list[SpriteAsset] = []
    for idx, im in enumerate(raws):
        scale = STAND_H / mean_h
        nw = max(2, int(round(im.width * scale)))
        nh = max(2, int(round(im.height * scale)))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        arr = np.array(resized)
        ys, xs = np.where(arr[:, :, 3] > 32)
        # Head/upper-body region (top 52% of opaque vertical span)
        y_min, y_max = int(ys.min()), int(ys.max())
        head_cut = y_min + int((y_max - y_min) * 0.52)
        head_xs = xs[ys <= head_cut]
        sa = SpriteAsset.__new__(SpriteAsset)
        sa.img = resized
        sa.med_x = float(np.median(head_xs)) if len(head_xs) else nw / 2.0
        sa.top_y = float(y_min)
        # Keep consistent foot baseline relative to head_top so legs visibly lift/plant naturally
        sa.bottom_y = float(y_min) + STAND_H * 0.96
        assets.append(sa)

    # Save an 8-frame dark-bg strip preview
    pw, ph = 180, 210
    strip = Image.new("RGBA", (pw * 4, ph * 2), (22, 23, 42, 255))
    for idx, sa in enumerate(assets):
        im = sa.img.copy()
        im.thumbnail((pw - 14, ph - 14), Image.Resampling.LANCZOS)
        r, c = divmod(idx, 4)
        strip.alpha_composite(im, (c * pw + (pw - im.width) // 2, r * ph + (ph - im.height) // 2))
    strip.convert("RGB").save(CHARACTER_DIR / "preview-walk-8f.png")
    return assets


def main() -> int:
    get_ffmpeg()
    STEP04_DIR.mkdir(parents=True, exist_ok=True)
    walk_frames = _extract_8_frames()
    stand = SpriteAsset(POSES_DIR / "stand.png", STAND_H)
    happy = SpriteAsset(POSES_DIR / "happy.png", STAND_H * 0.94)

    def new_canvas() -> Image.Image:
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # 1. 星光轻快小跑 (4.2s = 101f: 0.42s lead-in -> ~5.5 full 8-frame cycles -> 0.42s lead-out)
    def anim_smooth_walk(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        lead = 0.10  # ~0.42s
        tail = 0.90  # ~0.42s

        # Continuous gait cycle position (5 full 8-frame cycles during walk phase -> 10 steps)
        cycles = 5.0
        phase = ((t - lead) / (tail - lead)) * cycles if lead < t < tail else (0.0 if t <= lead else cycles)
        pos = (phase % 1.0) * 8.0
        idx_a = int(math.floor(pos)) % 8
        idx_b = (idx_a + 1) % 8
        frac = pos - math.floor(pos)
        # Crisp ease between adjacent walk keyframes (holds pose slightly then glides smoothly)
        u_frame = _ease_in_out(frac)

        # Physical walk bounce: 2 bounces per full 8-frame cycle (once per left/right footfall)
        cycle_ang = (phase % 1.0) * 2.0 * math.pi
        move_env = _bell(t, lead * 0.4, 1.0 - (1.0 - tail) * 0.4, ramp=0.08)
        bounce = (0.5 - 0.5 * math.cos(cycle_ang * 2.0)) * move_env  # 0 at down/contact, 1 at up/push
        dy = -10.5 * bounce
        sy = 1.0 + 0.024 * (bounce - 0.35) * move_env
        sx = 1.0 / math.sqrt(sy)
        # Gentle forward lean (-3.2 deg toward left) + subtle step-synced sway
        rot = (-3.2 + 2.2 * math.sin(cycle_ang)) * move_env

        if t < lead:
            u_in = _ease_in_out(t / lead)
            _blend_two_sprites(c, stand, walk_frames[0], u_in, dy=dy, sx=sx, sy=sy, rot_deg=rot)
        elif t > tail:
            u_out = _ease_in_out((t - tail) / (1.0 - tail))
            _blend_two_sprites(c, walk_frames[idx_a], stand, u_out, dy=dy, sx=sx, sy=sy, rot_deg=rot)
        else:
            _blend_two_sprites(c, walk_frames[idx_a], walk_frames[idx_b], u_frame, dy=dy, sx=sx, sy=sy, rot_deg=rot)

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

    # 2. 星光漂浮漫步 (4.2s: gentle anti-gravity hover using lifted-foot walk frame + stardust wake)
    def anim_smooth_float(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.06, 0.94, ramp=0.10)
        dy = (-26.0 + 7.5 * math.sin(t * 2.0 * math.pi * 2.5)) * blend
        rot = (-5.0 + 2.2 * math.sin(t * 2.0 * math.pi * 2.0)) * blend
        sy = 1.0 + 0.018 * math.cos(t * 2.0 * math.pi * 2.5)
        sx = 1.0 / math.sqrt(sy)
        # Smooth float glide between walk_frames[3] (lifted foot) and happy
        sub = 0.5 + 0.5 * math.sin(t * 2.0 * math.pi * 2.0)
        if blend < 0.98:
            _blend_two_sprites(c, stand, walk_frames[3], blend, dy=dy, sx=sx, sy=sy, rot_deg=rot)
        else:
            _blend_two_sprites(c, walk_frames[3], happy, sub * 0.45, dy=dy, sx=sx, sy=sy, rot_deg=rot)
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
