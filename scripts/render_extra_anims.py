"""Render 11 additional 640x360 VP9-alpha animations (turn, moves, impacts, wave, daily/play/food; default 60fps).

用法:
  python scripts/render_extra_anims.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import label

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


def _clean_play_orb_tail_gap() -> None:
    p = POSES_DIR / "play_orb.png"
    im = Image.open(p).convert("RGBA")
    arr = np.array(im)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3]
    lum = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    pure_w = (lum > 244) & (sat < 10) & (arr[:, :, 3] > 200)
    lbl, n = label(pure_w)
    for i in range(1, n + 1):
        ys, xs = np.where(lbl == i)
        if len(xs) >= 40:
            rx, ry = xs.mean() / w, ys.mean() / h
            if rx > 0.68 and ry > 0.74:
                arr[lbl == i, 3] = 0
    Image.fromarray(arr, mode="RGBA").save(p)


def _mirrored_sprite(path: Path, target_h: float) -> SpriteAsset:
    sp = SpriteAsset(path, target_h)
    sp.img = ImageOps.mirror(sp.img)
    arr = np.array(sp.img)
    ys, xs = np.where(arr[:, :, 3] > 32)
    sp.med_x = float(np.median(xs)) if len(xs) else sp.img.width / 2.0
    sp.bottom_y = float(ys.max()) if len(ys) else sp.img.height - 1.0
    sp.top_y = float(ys.min()) if len(ys) else 0.0
    return sp


def _draw_heart(layer: Image.Image, cx: float, cy: float, size: float, rgb: tuple[int, int, int], alpha: float) -> None:
    if alpha <= 0.02 or size <= 1.0:
        return
    draw = ImageDraw.Draw(layer, "RGBA")
    a = int(max(0, min(255, alpha * 235)))
    r = size * 0.52
    draw.ellipse((cx - r * 1.45, cy - r * 0.9, cx + r * 0.1, cy + r * 0.65), fill=(rgb[0], rgb[1], rgb[2], a))
    draw.ellipse((cx - r * 0.1, cy - r * 0.9, cx + r * 1.45, cy + r * 0.65), fill=(rgb[0], rgb[1], rgb[2], a))
    pts = [(cx - r * 1.38, cy + r * 0.08), (cx + r * 1.38, cy + r * 0.08), (cx, cy + r * 1.65)]
    draw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], a))


def main() -> int:
    get_ffmpeg()
    STEP04_DIR.mkdir(parents=True, exist_ok=True)
    _clean_play_orb_tail_gap()

    sp = {
        "stand": SpriteAsset(POSES_DIR / "stand.png", STAND_H),
        "blink": SpriteAsset(POSES_DIR / "blink.png", STAND_H),
        "happy": SpriteAsset(POSES_DIR / "happy.png", STAND_H * 0.94),
        "stretch": SpriteAsset(POSES_DIR / "stretch.png", STAND_H * 1.02),
        "milktea": SpriteAsset(POSES_DIR / "milktea.png", STAND_H),
        "snack": SpriteAsset(POSES_DIR / "snack.png", STAND_H),
        "play_orb": SpriteAsset(POSES_DIR / "play_orb.png", STAND_H),
        "walk": SpriteAsset(POSES_DIR / "walk.png", STAND_H),
        "dance": SpriteAsset(POSES_DIR / "dance.png", STAND_H),
        "dance_r": _mirrored_sprite(POSES_DIR / "dance.png", STAND_H),
        "dizzy": SpriteAsset(POSES_DIR / "dizzy.png", STAND_H),
        "wave": SpriteAsset(POSES_DIR / "wave.png", STAND_H),
        "side": SpriteAsset(POSES_DIR / "side.png", STAND_H),
        "side_r": _mirrored_sprite(POSES_DIR / "side.png", STAND_H),
        "back": SpriteAsset(POSES_DIR / "back.png", STAND_H),
    }

    def new_canvas() -> Image.Image:
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # 1. 东张西望 (turn, 3.6s)
    def anim_turn(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        hop = -8.0 * abs(math.sin(t * math.pi * 2.0)) * _bell(t, 0.12, 0.88, 0.1)
        if t < 0.22:
            u = _ease_in_out(t / 0.22)
            _blend_two_sprites(c, sp["stand"], sp["side"], u, dy=hop, rot_deg=-2.5 * u)
        elif t < 0.45:
            u = (t - 0.22) / 0.23
            _composite_sprite(c, sp["side"], dy=hop, rot_deg=-2.5 + 1.5 * math.sin(u * math.pi))
        elif t < 0.62:
            u = _ease_in_out((t - 0.45) / 0.17)
            _blend_two_sprites(c, sp["side"], sp["side_r"], u, dy=hop, rot_deg=-1.5 + 4.0 * u)
        elif t < 0.82:
            u = (t - 0.62) / 0.20
            _composite_sprite(c, sp["side_r"], dy=hop, rot_deg=2.5 - 1.2 * math.sin(u * math.pi))
        else:
            u = _ease_in_out((t - 0.82) / 0.18)
            _blend_two_sprites(c, sp["side_r"], sp["stand"], u, dy=hop, rot_deg=2.5 * (1.0 - u))
        return c

    # 2. 星光轻快小跑 (moves, 4.8s, leadSec=0.8, tailSec=0.8)
    def anim_trot(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.08, 0.92, ramp=0.09)
        stride = abs(math.sin(t * 2.0 * math.pi * 5.0)) * blend
        dy = -14.0 * stride
        sy = 1.0 + 0.03 * stride - 0.025 * (1.0 - stride) * blend
        sx = 1.0 / math.sqrt(sy)
        rot = (-4.5 + 3.2 * math.sin(t * 2.0 * math.pi * 5.0)) * blend
        _blend_two_sprites(c, sp["stand"], sp["walk"], blend, dy=dy, sx=sx, sy=sy, rot_deg=rot)
        # Trailing stardust puffs behind feet
        if blend > 0.1:
            for k in range(4):
                u = (t * 3.2 + k * 0.25) % 1.0
                px = 355 + u * 80
                py = 316 - u * 26 + math.sin(u * 6.28) * 5
                sa = blend * math.sin(u * math.pi) * 0.85
                col = (184, 166, 255) if k % 2 == 0 else (245, 196, 94)
                _draw_four_star(c, px, py, 6.5 * (1.0 - 0.3 * u), col, sa, rot_deg=u * 140)
        return c

    # 3. 星光漂浮漫步 (moves, 4.8s, leadSec=0.8, tailSec=0.8)
    def anim_float_move(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.08, 0.92, ramp=0.12)
        dy = (-26.0 + 7.5 * math.sin(t * 2.0 * math.pi * 2.5)) * blend
        rot = (-5.5 + 2.5 * math.sin(t * 2.0 * math.pi * 2.0)) * blend
        sy = 1.0 + 0.018 * math.cos(t * 2.0 * math.pi * 2.5)
        sx = 1.0 / math.sqrt(sy)
        _blend_two_sprites(c, sp["stand"], sp["happy"], blend * 0.85, dy=dy, sx=sx, sy=sy, rot_deg=rot)
        if blend > 0.1:
            for k in range(5):
                u = (t * 2.4 + k * 0.2) % 1.0
                px = 320 + u * 105 - 15
                py = 315 + dy * 0.6 + math.sin(u * 6.28 + k) * 9
                sa = blend * math.sin(u * math.pi)
                col = (150, 184, 250) if k % 2 == 0 else (206, 162, 248)
                _draw_four_star(c, px, py, 7.5, col, sa, rot_deg=u * 180)
        return c

    # 4. 碰撞-眩晕转圈 (impacts, 3.6s)
    def anim_dizzy(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        if t < 0.12:
            # Initial bonk squash
            u = t / 0.12
            sy = 1.0 - 0.12 * math.sin(u * math.pi)
            _blend_two_sprites(c, sp["stand"], sp["dizzy"], _ease_in_out(u), sx=1.0 / math.sqrt(sy), sy=sy)
        else:
            blend = _bell(t, 0.05, 0.94, ramp=0.10)
            wobble = 6.2 * math.sin(t * 2.0 * math.pi * 3.0) * blend
            dx = 6.0 * math.sin(t * 2.0 * math.pi * 3.0) * blend
            sy = 1.0 - 0.02 * abs(math.sin(t * 2.0 * math.pi * 3.0)) * blend
            _blend_two_sprites(c, sp["stand"], sp["dizzy"], blend, dx=dx, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=wobble)
            # 3 orbiting amber-gold dizzy stars above head
            star_fade = _bell(t, 0.10, 0.88, ramp=0.10)
            if star_fade > 0.02:
                for k in range(3):
                    ang = t * 2.0 * math.pi * 2.8 + k * (2.0 * math.pi / 3.0)
                    px = CENTER_X + dx + math.cos(ang) * 58.0
                    py = 76.0 + math.sin(ang) * 14.0
                    depth = 0.72 + 0.28 * math.sin(ang)
                    col = (245, 196, 94) if k != 2 else (196, 174, 255)
                    _draw_four_star(c, px, py, 10.5 * depth, col, star_fade * depth, rot_deg=ang * 45)
        return c

    # 5. 点击-元气挥手 (clicks & whisper, 3.6s)
    def anim_wave(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.05, 0.94, ramp=0.09)
        hop = -16.0 * abs(math.sin(t * math.pi * 2.0)) * _bell(t, 0.08, 0.78, 0.12)
        rot = 4.2 * math.sin(t * 2.0 * math.pi * 3.0) * blend
        sy = 1.0 + 0.022 * math.sin(t * 2.0 * math.pi * 3.0) * blend
        _blend_two_sprites(c, sp["stand"], sp["wave"], blend, dy=hop, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=rot)
        fx = _bell(t, 0.12, 0.86, ramp=0.12)
        if fx > 0.02:
            for k, (ox, oy, col) in enumerate(((-102, 130, (245, 196, 94)), (-116, 166, (186, 166, 255)), (106, 108, (240, 128, 158)))):
                sa = fx * (0.55 + 0.45 * math.sin(t * 14.0 + k * 2.1))
                _draw_four_star(c, CENTER_X + ox, oy + hop * 0.5 + math.sin(t * 8 + k) * 4, 8.5, col, sa, rot_deg=t * 120)
        return c

    # 6. 超大伸懒腰 (小动作, 4.4s)
    def anim_stretch(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.08, 0.92, ramp=0.14)
        peak = _bell(t, 0.20, 0.78, ramp=0.18)
        sy = 1.0 + 0.075 * peak
        sx = 1.0 / math.sqrt(sy)
        rot = 2.6 * math.sin(t * 2.0 * math.pi * 2.0) * peak
        _blend_two_sprites(c, sp["stand"], sp["stretch"], blend, sx=sx, sy=sy, rot_deg=rot)
        if peak > 0.05:
            for k, (ox, oy, col) in enumerate(((-96, 96, (192, 174, 255)), (98, 92, (245, 196, 94)))):
                _draw_four_star(c, CENTER_X + ox, oy - peak * 12, 8.5 * peak, col, peak * 0.9, rot_deg=t * 90 + k * 35)
        return c

    # 7. 原地360度展示 (小动作, 4.5s)
    def anim_spin360(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        hop = -12.0 * abs(math.sin(t * math.pi * 2.0)) * _bell(t, 0.08, 0.88, 0.1)
        if t < 0.18:
            _blend_two_sprites(c, sp["stand"], sp["side"], _ease_in_out(t / 0.18), dy=hop)
        elif t < 0.36:
            _blend_two_sprites(c, sp["side"], sp["back"], _ease_in_out((t - 0.18) / 0.18), dy=hop)
        elif t < 0.54:
            _blend_two_sprites(c, sp["back"], sp["side_r"], _ease_in_out((t - 0.36) / 0.18), dy=hop)
        elif t < 0.70:
            _blend_two_sprites(c, sp["side_r"], sp["wave"], _ease_in_out((t - 0.54) / 0.16), dy=hop)
        elif t < 0.86:
            u = (t - 0.70) / 0.16
            sy = 1.0 + 0.03 * math.sin(u * math.pi)
            _composite_sprite(c, sp["wave"], dy=hop, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=3.0 * math.sin(u * math.pi))
        else:
            _blend_two_sprites(c, sp["wave"], sp["stand"], _ease_in_out((t - 0.86) / 0.14), dy=hop)
        ring = _bell(t, 0.08, 0.86, ramp=0.10)
        if ring > 0.02:
            for k in range(4):
                ang = t * 2.0 * math.pi * 2.0 + k * (math.pi / 2.0)
                px = CENTER_X + math.cos(ang) * 104.0
                py = 215.0 + math.sin(ang) * 28.0
                col = (245, 196, 94) if k % 2 == 0 else (184, 166, 255)
                _draw_four_star(c, px, py, 8.5, col, ring * (0.6 + 0.4 * math.sin(ang)), rot_deg=ang * 60)
        return c

    # 8. 星光魔球玩耍 (玩耍, 4.6s)
    def anim_play_orb(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.06, 0.94, ramp=0.10)
        bob = math.sin(t * 2.0 * math.pi * 3.0) * blend
        sy = 1.0 + 0.022 * bob
        rot = 2.8 * math.sin(t * 2.0 * math.pi * 1.5) * blend
        _blend_two_sprites(c, sp["stand"], sp["play_orb"], blend, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=rot)
        fx = _bell(t, 0.10, 0.88, ramp=0.12)
        if fx > 0.02:
            # Orbiting mini stars around the glowing crystal orb near (305, 224)
            for k in range(4):
                ang = t * 2.0 * math.pi * 2.5 + k * (math.pi / 2.0)
                px = 306.0 + math.cos(ang) * 44.0
                py = 224.0 + math.sin(ang) * 22.0
                col = (245, 196, 94) if k % 2 == 0 else (196, 174, 255)
                _draw_four_star(c, px, py, 7.5, col, fx * 0.95, rot_deg=ang * 60)
        return c

    # 9. 星光轻快宅舞 (玩耍, 4.8s)
    def anim_dance(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.05, 0.95, ramp=0.08)
        beat = abs(math.sin(t * 2.0 * math.pi * 4.0)) * blend
        dy = -20.0 * beat
        rot = 5.5 * math.sin(t * 2.0 * math.pi * 2.0) * blend
        sy = 1.0 + 0.03 * beat - 0.02 * (1.0 - beat) * blend
        sx = 1.0 / math.sqrt(sy)
        # Alternate left/right twirl poses on the beat
        if t < 0.08 or t > 0.92:
            _blend_two_sprites(c, sp["stand"], sp["dance"], blend, dy=dy, sx=sx, sy=sy, rot_deg=rot)
        elif t < 0.48:
            _composite_sprite(c, sp["dance"], dy=dy, sx=sx, sy=sy, rot_deg=rot)
        elif t < 0.54:
            _blend_two_sprites(c, sp["dance"], sp["dance_r"], _ease_in_out((t - 0.48) / 0.06), dy=dy, sx=sx, sy=sy, rot_deg=rot)
        else:
            _composite_sprite(c, sp["dance_r"], dy=dy, sx=sx, sy=sy, rot_deg=rot)
        fx = _bell(t, 0.08, 0.90, ramp=0.10)
        if fx > 0.02:
            palette = [(240, 128, 158), (186, 166, 255), (245, 196, 94), (150, 184, 250)]
            for k in range(6):
                u = (t * 2.0 + k * 0.17) % 1.0
                px = 205 + k * 46 + math.sin(u * 6.28 + k) * 10
                py = 250 - u * 165
                _draw_four_star(c, px, py, 8.0, palette[k % len(palette)], fx * math.sin(u * math.pi), rot_deg=u * 180)
        return c

    # 10. 喝星光奶茶 (吃什么, 4.6s)
    def anim_milktea(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.06, 0.94, ramp=0.10)
        sip = math.sin(t * 2.0 * math.pi * 3.0) * blend
        sy = 1.0 + 0.018 * sip
        rot = 2.4 * math.sin(t * 2.0 * math.pi * 1.5) * blend
        _blend_two_sprites(c, sp["stand"], sp["milktea"], blend, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=rot)
        fx = _bell(t, 0.14, 0.88, ramp=0.12)
        if fx > 0.02:
            for k in range(3):
                u = (t * 1.8 + k * 0.33) % 1.0
                px = 404 + math.sin(u * 6.28 + k) * 9 + k * 10
                py = 148 - u * 64
                a = fx * math.sin(u * math.pi)
                if k % 2 == 0:
                    _draw_heart(c, px, py, 10.0, (242, 134, 168), a)
                else:
                    _draw_four_star(c, px, py, 8.0, (192, 174, 255), a, rot_deg=u * 120)
        return c

    # 11. 偷吃星光小饼干 (吃什么, 4.6s)
    def anim_snack(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        blend = _bell(t, 0.06, 0.94, ramp=0.10)
        munch = abs(math.sin(t * 2.0 * math.pi * 5.0)) * blend
        sy = 1.0 - 0.022 * munch
        rot = 2.6 * math.sin(t * 2.0 * math.pi * 2.5) * blend
        _blend_two_sprites(c, sp["stand"], sp["snack"], blend, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=rot)
        fx = _bell(t, 0.14, 0.88, ramp=0.12)
        if fx > 0.02:
            for k in range(4):
                u = (t * 2.2 + k * 0.25) % 1.0
                px = 232 + (k % 2) * 176 + math.sin(u * 6.28 + k) * 8
                py = 152 - u * 56
                col = (245, 196, 94) if k % 2 == 0 else (242, 134, 168)
                _draw_four_star(c, px, py, 7.5, col, fx * math.sin(u * math.pi), rot_deg=u * 150)
        return c

    jobs = [
        ("东张西望", 3.6, anim_turn),
        ("星光轻快小跑", 4.8, anim_trot),
        ("星光漂浮漫步", 4.8, anim_float_move),
        ("碰撞-眩晕转圈", 3.6, anim_dizzy),
        ("点击-元气挥手", 3.6, anim_wave),
        ("超大伸懒腰", 4.4, anim_stretch),
        ("原地360度展示", 4.5, anim_spin360),
        ("星光魔球玩耍", 4.6, anim_play_orb),
        ("星光轻快宅舞", 4.8, anim_dance),
        ("喝星光奶茶", 4.6, anim_milktea),
        ("偷吃星光小饼干", 4.6, anim_snack),
    ]

    import sys
    skip_walk = "--skip-walk" in sys.argv[1:]
    if skip_walk:
        jobs = [j for j in jobs if j[0] not in ("星光轻快小跑", "星光漂浮漫步")]

    for idx, (name, sec, fn) in enumerate(jobs, start=1):
        frames = int(round(sec * FPS))
        dst = STEP04_DIR / f"{name}.webm"
        _encode_frames(dst, frames, fn)
        print(f"[{idx:02d}/{len(jobs)}] {name}.webm ({sec:.1f}s, {frames}f) -> {dst.stat().st_size / 1024:.0f} KB", flush=True)

    print(f"全部 {len(jobs)} 个新增动画渲染完成 -> {STEP04_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
