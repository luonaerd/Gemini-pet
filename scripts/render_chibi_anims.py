"""Render all 13 core 640x360 VP9-alpha transparent .webm animations at true 60fps
using Live2D-style multi-zone mesh deformation + sub-pixel affine warping (zero 1px jitter).

用法:
  python scripts/render_chibi_anims.py          # 默认 60fps
  $env:PET_FPS=30; python scripts/render_chibi_anims.py
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from _common import CHARACTER_DIR, STEP04_DIR, get_ffmpeg
from anim_engine import (
    DeformParams,
    RiggedSpriteCache,
    render_deformed_sprite_layer,
    warp_rgba_affine,
)

POSES_DIR = CHARACTER_DIR / "poses"
W, H = 640, 360
FPS = int(os.environ.get("PET_FPS", "60"))
CENTER_X = 320.0
FEET_Y = 330.0
STAND_H = 264.0


def _ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def _bell(t: float, start: float, end: float, ramp: float = 0.15) -> float:
    if t <= start or t >= end:
        return 0.0
    if t < start + ramp:
        return _ease_in_out((t - start) / ramp)
    if t > end - ramp:
        return _ease_in_out((end - t) / ramp)
    return 1.0


def _twitch(t: float, center: float, width: float = 0.045) -> float:
    """Brief organic ear twitch pulse peaking at center."""
    d = abs(t - center)
    if d >= width:
        return 0.0
    u = 1.0 - d / width
    return math.sin(u * math.pi * 0.5) ** 2


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


class SpriteAsset:
    """Pre-scaled RGBA pose with horizontal median alignment, bottom anchor & lazy Live2D rig."""

    def __init__(self, path: Path, target_h: float):
        raw = Image.open(path).convert("RGBA")
        scale = target_h / raw.height
        nw = max(2, int(round(raw.width * scale)))
        nh = max(2, int(round(target_h)))
        self.img = raw.resize((nw, nh), Image.Resampling.LANCZOS)
        arr = np.array(self.img)
        ys, xs = np.where(arr[:, :, 3] > 32)
        self.med_x = float(np.median(xs)) if len(xs) else nw / 2.0
        self.bottom_y = float(ys.max()) if len(ys) else nh - 1.0
        self.top_y = float(ys.min()) if len(ys) else 0.0
        self._rig: RiggedSpriteCache | None = None

    @property
    def rig(self) -> RiggedSpriteCache:
        if self._rig is None:
            self._rig = RiggedSpriteCache(self.img, self.med_x, self.top_y, self.bottom_y)
        return self._rig


def _render_sprite_layer(
    sp: SpriteAsset,
    dx: float = 0.0,
    dy: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rot_deg: float = 0.0,
    pivot: str = "feet",
    deform: DeformParams | None = None,
) -> Image.Image:
    if deform is not None:
        return render_deformed_sprite_layer(
            sp.rig,
            deform,
            W,
            H,
            CENTER_X,
            FEET_Y,
            STAND_H,
            dx=dx,
            dy=dy,
            sx=sx,
            sy=sy,
            rot_deg=rot_deg,
            pivot=pivot,
        )
    anchor_x = sp.med_x
    anchor_y = sp.bottom_y if pivot == "feet" else (sp.top_y + 24.0)
    target_y = (FEET_Y + dy) if pivot == "feet" else (FEET_Y - STAND_H + 24.0 + dy)
    return warp_rgba_affine(
        sp.img,
        W,
        H,
        anchor_x,
        anchor_y,
        CENTER_X + dx,
        target_y,
        sx=sx,
        sy=sy,
        rot_deg=rot_deg,
    )


def _composite_sprite(
    canvas: Image.Image,
    sp: SpriteAsset,
    dx: float = 0.0,
    dy: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rot_deg: float = 0.0,
    opacity: float = 1.0,
    pivot: str = "feet",
    deform: DeformParams | None = None,
) -> None:
    if opacity <= 0.01:
        return
    layer = _render_sprite_layer(sp, dx=dx, dy=dy, sx=sx, sy=sy, rot_deg=rot_deg, pivot=pivot, deform=deform)
    if opacity < 0.995:
        arr = np.array(layer, dtype=np.float32)
        arr[:, :, 3] *= opacity
        layer = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    canvas.alpha_composite(layer)


def _blend_two_sprites(
    canvas: Image.Image,
    sp_a: SpriteAsset,
    sp_b: SpriteAsset,
    u: float,
    dx: float = 0.0,
    dy: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rot_deg: float = 0.0,
    pivot: str = "feet",
    deform: DeformParams | None = None,
    deform_b: DeformParams | None = None,
) -> None:
    """Premultiplied linear blend of two sub-pixel aligned (and optionally Live2D-deformed) poses."""
    u = max(0.0, min(1.0, u))
    if u <= 0.008:
        _composite_sprite(canvas, sp_a, dx=dx, dy=dy, sx=sx, sy=sy, rot_deg=rot_deg, pivot=pivot, deform=deform)
        return
    if u >= 0.992:
        _composite_sprite(
            canvas,
            sp_b,
            dx=dx,
            dy=dy,
            sx=sx,
            sy=sy,
            rot_deg=rot_deg,
            pivot=pivot,
            deform=deform_b if deform_b is not None else deform,
        )
        return
    la = np.array(
        _render_sprite_layer(sp_a, dx=dx, dy=dy, sx=sx, sy=sy, rot_deg=rot_deg, pivot=pivot, deform=deform),
        dtype=np.float32,
    )
    lb = np.array(
        _render_sprite_layer(
            sp_b,
            dx=dx,
            dy=dy,
            sx=sx,
            sy=sy,
            rot_deg=rot_deg,
            pivot=pivot,
            deform=deform_b if deform_b is not None else deform,
        ),
        dtype=np.float32,
    )
    pa = la[:, :, :3] * (la[:, :, 3:4] / 255.0)
    pb = lb[:, :, :3] * (lb[:, :, 3:4] / 255.0)
    out_a = la[:, :, 3:4] * (1.0 - u) + lb[:, :, 3:4] * u
    out_p = pa * (1.0 - u) + pb * u
    out_rgb = np.where(out_a > 1.0, np.clip(out_p / np.maximum(out_a / 255.0, 1e-4), 0, 255), 0)
    out = np.concatenate([out_rgb, np.clip(out_a, 0, 255)], axis=2).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(out, mode="RGBA"))


def _draw_four_star(
    layer: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    rgb: tuple[int, int, int],
    alpha: float,
    rot_deg: float = 0.0,
) -> None:
    if alpha <= 0.02 or radius <= 1.0:
        return
    rad0 = math.radians(rot_deg)
    inner = radius * 0.27
    pts = [
        (
            cx + math.cos(rad0 + i * math.pi / 4.0) * (radius if i % 2 == 0 else inner),
            cy + math.sin(rad0 + i * math.pi / 4.0) * (radius if i % 2 == 0 else inner),
        )
        for i in range(8)
    ]
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow, "RGBA")
    r_halo = radius * 0.85
    gdraw.ellipse((cx - r_halo, cy - r_halo, cx + r_halo, cy + r_halo), fill=(rgb[0], rgb[1], rgb[2], int(max(0, min(255, alpha * 115)))))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(2.0, radius * 0.42)))
    layer.alpha_composite(glow)

    # Always draw on a dedicated RGBA overlay and alpha_composite so low-alpha shapes
    # NEVER overwrite (punch holes into) opaque character pixels beneath!
    star_ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(star_ov, "RGBA")
    a_main = int(max(0, min(255, alpha * 248)))
    draw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], a_main))
    core_pts = [
        (
            cx + math.cos(rad0 + i * math.pi / 4.0) * (radius * 0.48 if i % 2 == 0 else inner * 0.48),
            cy + math.sin(rad0 + i * math.pi / 4.0) * (radius * 0.48 if i % 2 == 0 else inner * 0.48),
        )
        for i in range(8)
    ]
    draw.polygon(core_pts, fill=(255, 252, 255, int(a_main * 0.9)))
    layer.alpha_composite(star_ov)


def _draw_thought_bubbles(layer: Image.Image, phase: float, fade: float) -> None:
    if fade <= 0.02:
        return
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    bob = math.sin(phase * 2.0 * math.pi * 2.0) * 3.0
    a_fill = int(218 * fade)
    a_rim = int(220 * fade)
    for cx, cy, r in ((396, 114 + bob * 0.4, 5.5), (412, 95 + bob * 0.7, 9.0)):
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(44, 38, 86, a_fill), outline=(196, 178, 255, a_rim), width=2)
    mcx, mcy = 442, 65 + bob
    lobes = ((-16, 4, 15, 13), (16, 4, 15, 13), (0, -6, 19, 15), (0, 6, 22, 13))
    for ox, oy, rx, ry in lobes:
        draw.ellipse((mcx + ox - rx - 2, mcy + oy - ry - 2, mcx + ox + rx + 2, mcy + oy + ry + 2), fill=(196, 178, 255, int(195 * fade)))
    for ox, oy, rx, ry in lobes:
        draw.ellipse((mcx + ox - rx, mcy + oy - ry, mcx + ox + rx, mcy + oy + ry), fill=(42, 36, 84, a_fill))
    layer.alpha_composite(ov)
    _draw_four_star(layer, mcx, mcy, 11.5, (245, 196, 94), fade, rot_deg=phase * 180.0)


def _draw_holo_console(layer: Image.Image, phase: float, fade: float) -> None:
    if fade <= 0.02:
        return
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    y_off = math.sin(phase * 2.0 * math.pi * 3.0) * 2.2
    x1, y1, x2, y2 = 248, 228 + y_off, 392, 274 + y_off
    draw.rounded_rectangle((x1, y1, x2, y2), radius=10, fill=(38, 34, 78, int(175 * fade)), outline=(170, 158, 255, int(230 * fade)), width=2)
    colors = [(164, 147, 244), (150, 184, 250), (242, 190, 92), (164, 147, 244)]
    for row in range(3):
        ry = y1 + 10 + row * 11
        prog = (phase * 6.0 + row * 0.37) % 1.0
        bar_w = 24 + int(78 * (0.35 + 0.65 * abs(math.sin(prog * math.pi))))
        c = colors[row % len(colors)]
        draw.rounded_rectangle((x1 + 12, ry, x1 + 12 + bar_w, ry + 5), radius=2, fill=(c[0], c[1], c[2], int(215 * fade)))
    layer.alpha_composite(ov)
    for idx in range(4):
        sp = (phase * 3.5 + idx * 0.25) % 1.0
        sx = 274 + idx * 31 + math.sin(sp * 6.28) * 6
        sy = y1 - sp * 28
        sa = fade * math.sin(sp * math.pi)
        col = (242, 190, 92) if idx % 2 == 0 else (180, 165, 255)
        _draw_four_star(layer, sx, sy, 5.5, col, sa, rot_deg=sp * 90)


def _draw_crystal_cards(layer: Image.Image, phase: float, fade: float) -> None:
    if fade <= 0.02:
        return
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    gather = _ease_in_out(min(1.0, phase * 1.8)) if phase < 0.7 else 1.0
    specs = [(-56, -8, (164, 147, 244)), (0, -18, (150, 184, 250)), (56, -8, (206, 160, 248))]
    stars = []
    for idx, (ox, oy, c) in enumerate(specs):
        cx = CENTER_X + ox * (1.0 - gather * 0.88)
        cy = 238 + oy * (1.0 - gather * 0.72) + idx * 2.5 * gather + math.sin(phase * 6.28 * 2 + idx) * 2.5
        w0, h0 = 36, 44
        draw.rounded_rectangle(
            (cx - w0 / 2, cy - h0 / 2, cx + w0 / 2, cy + h0 / 2),
            radius=7,
            fill=(44, 38, 86, int(195 * fade)),
            outline=(c[0], c[1], c[2], int(240 * fade)),
            width=2,
        )
        stars.append((cx, cy, (242, 190, 92) if idx == 1 else c, idx * 25 + phase * 40))
    layer.alpha_composite(ov)
    for cx, cy, col, rdeg in stars:
        _draw_four_star(layer, cx, cy, 7.5, col, fade * 0.9, rot_deg=rdeg)


def _draw_sweat_and_cloud(layer: Image.Image, phase: float, fade: float) -> None:
    if fade <= 0.02:
        return
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    drop_cycle = (phase * 2.0) % 1.0
    dx = 390
    dy = 132 + drop_cycle * 34
    da = fade * math.sin(drop_cycle * math.pi)
    if da > 0.05:
        pts = [(dx, dy - 14), (dx + 8, dy + 2), (dx, dy + 10), (dx - 8, dy + 2)]
        draw.polygon(pts, fill=(176, 224, 255, int(235 * da)))
        draw.ellipse((dx - 7.5, dy - 2, dx + 7.5, dy + 11), fill=(176, 224, 255, int(235 * da)), outline=(95, 130, 195, int(220 * da)), width=2)
        draw.ellipse((dx - 3, dy + 1, dx, dy + 5), fill=(255, 255, 255, int(230 * da)))
    cx, cy = 236 + math.sin(phase * 6.28 * 2) * 3, 88 + math.cos(phase * 6.28 * 2) * 2
    lobes = ((-14, 4, 14, 11), (13, 4, 14, 11), (0, -5, 17, 13))
    for ox, oy, rx, ry in lobes:
        draw.ellipse((cx + ox - rx - 2, cy + oy - ry - 2, cx + ox + rx + 2, cy + oy + ry + 2), fill=(176, 158, 238, int(185 * fade)))
    for ox, oy, rx, ry in lobes:
        draw.ellipse((cx + ox - rx, cy + oy - ry, cx + ox + rx, cy + oy + ry), fill=(64, 54, 108, int(225 * fade)))
    layer.alpha_composite(ov)


def _draw_zzz(layer: Image.Image, phase: float, fonts: list) -> None:
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    configs = [
        (0.06, 0.56, 366, 132, 0),
        (0.24, 0.74, 386, 114, 1),
        (0.42, 0.92, 404, 96, 2),
    ]
    for t0, t1, bx, by, fidx in configs:
        if not (t0 <= phase <= t1):
            continue
        u = (phase - t0) / (t1 - t0)
        alpha = math.sin(u * math.pi)
        x = bx + math.sin(u * math.pi * 1.5) * 8.0 + u * 14.0
        y = by - u * 48.0
        f = fonts[fidx]
        draw.text((x + 1.5, y + 1.5), "Z", font=f, fill=(32, 28, 64, int(185 * alpha)))
        draw.text((x, y), "Z", font=f, fill=(236, 228, 255, int(245 * alpha)))
    layer.alpha_composite(ov)


def _encode_frames(dst: Path, total_frames: int, render_fn) -> None:
    ffmpeg = get_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuva420p",
        "-crf",
        "28",
        "-b:v",
        "0",
        "-g",
        str(FPS),
        "-auto-alt-ref",
        "0",
        "-row-mt",
        "1",
        "-an",
        str(dst),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for idx in range(total_frames):
        frame = render_fn(idx, total_frames)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg 编码失败 ({dst.name}, rc={rc}): {err}")


def main() -> int:
    get_ffmpeg()
    STEP04_DIR.mkdir(parents=True, exist_ok=True)

    sp = {
        "stand": SpriteAsset(POSES_DIR / "stand.png", STAND_H),
        "blink": SpriteAsset(POSES_DIR / "blink.png", STAND_H),
        "happy": SpriteAsset(POSES_DIR / "happy.png", STAND_H * 0.94),
        "shy": SpriteAsset(POSES_DIR / "shy.png", STAND_H),
        "drag": SpriteAsset(POSES_DIR / "drag.png", STAND_H),
        "sleep": SpriteAsset(POSES_DIR / "sleep.png", STAND_H * 0.78),
        "think": SpriteAsset(POSES_DIR / "think.png", STAND_H),
        "work": SpriteAsset(POSES_DIR / "work.png", STAND_H),
        "error": SpriteAsset(POSES_DIR / "error.png", STAND_H),
    }
    zzz_fonts = [_load_font(18), _load_font(23), _load_font(28)]

    def new_canvas() -> Image.Image:
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # 1. 待机呼吸 (6.0s pixel-exact seamless gentle breathing + cute ear twitch + hair & tail waves)
    def anim_idle(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        breath = math.sin(tau * 2.0)
        sy = 1.0 + 0.010 * breath
        sx = 1.0 / math.sqrt(sy)
        sway = math.sin(tau)

        ear_l_tw = -3.4 * _twitch(t, 0.16, 0.04)
        ear_r_tw = -3.4 * _twitch(t, 0.62, 0.04)
        deform = DeformParams(
            head_dx=0.0,
            head_dy=-0.9 * math.sin(tau * 2.0 - 0.45),
            head_rot_deg=0.7 * math.sin(tau - 0.35),
            ahoge_sway=3.2 * math.sin(tau * 2.0 - 0.9),
            ahoge_bob=-1.4 * math.cos(tau * 2.0 - 0.6),
            ear_l_bob=ear_l_tw - 0.7 * breath,
            ear_r_bob=ear_r_tw - 0.7 * breath,
            hair_sway=3.2 * math.sin(tau - 0.5),
            hair_lift=-1.0 * math.sin(tau * 2.0 - 0.8),
            hair_phase=tau * 2.0,
            chest_expand=1.2 * breath,
            torso_sway=0.0,
            arm_l_dy=1.2 * math.sin(tau * 2.0 - 0.4),
            arm_r_dy=1.2 * math.sin(tau * 2.0 - 0.4),
            skirt_sway=1.0 * math.sin(tau - 0.6),
            tail_wag_y=5.8,
            tail_wag_x=2.4,
            tail_phase=tau * 2.0,
        )
        b1 = _bell(t, 0.26, 0.32, ramp=0.015)
        b2 = _bell(t, 0.72, 0.77, ramp=0.015)
        blink_a = max(b1, b2)
        _blend_two_sprites(c, sp["stand"], sp["blink"], blink_a, sx=sx, sy=sy, rot_deg=0.35 * sway, deform=deform)
        glint = _bell(t, 0.44, 0.60, ramp=0.06)
        if glint > 0.01:
            _draw_four_star(c, 376 + 1.0 * sway, 128 - 1.2 * breath, 9.0 * glint, (245, 204, 110), glint * 0.85, rot_deg=t * 90)
        return c

    # 2. 拖拽悬空 (3.0s pendulum + reactive trailing hair, ears, skirt & tail)
    def anim_drag(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        swing = math.sin(tau)
        lag = math.sin(tau - 0.85)
        rot = 4.8 * swing
        dy = -14.0 + 3.5 * math.cos(tau * 2.0)
        dx = 3.5 * swing
        deform = DeformParams(
            head_rot_deg=-0.9 * lag,
            ahoge_sway=-4.2 * lag,
            ahoge_bob=1.5 * math.cos(tau * 2.0),
            ear_l_bob=1.4 * math.sin(tau * 2.0),
            ear_r_bob=1.4 * math.sin(tau * 2.0 + 0.5),
            hair_sway=-6.2 * lag,
            hair_lift=-2.2 * abs(swing),
            hair_phase=tau * 2.0,
            arm_l_dy=3.0 * math.sin(tau * 2.0),
            arm_r_dy=-3.0 * math.sin(tau * 2.0),
            skirt_sway=-4.2 * lag,
            skirt_flare=1.8 * abs(swing),
            tail_wag_y=7.5,
            tail_wag_x=3.2,
            tail_phase=tau * 3.0,
        )
        _composite_sprite(c, sp["drag"], dx=dx, dy=dy, sx=0.99, sy=1.015, rot_deg=rot, pivot="top", deform=deform)
        return c

    # 3. 点击-开心跃动 (3.6s bouncy arcs + soft hair billow + excited ears/tail)
    def anim_happy(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        if t < 0.14:
            u = _ease_in_out(t / 0.14)
            sy = 1.0 - 0.065 * u
            deform = DeformParams(
                head_dy=1.4 * u,
                ear_l_bob=2.0 * u,
                ear_r_bob=2.0 * u,
                hair_lift=-2.2 * u,
                skirt_flare=2.2 * u,
                tail_wag_y=5.0,
                tail_phase=tau * 4.0,
            )
            _composite_sprite(c, sp["stand"], sx=1.0 / math.sqrt(sy), sy=sy, deform=deform)
        elif t < 0.72:
            u = (t - 0.14) / 0.58
            arc = abs(math.sin(u * math.pi * 2.0))
            vel = math.cos(u * math.pi * 2.0)
            jump_h = 38.0 * (arc ** 0.75)
            sy = 1.0 + 0.036 * arc - 0.028 * (1.0 - arc)
            sx = 1.0 / math.sqrt(sy)
            rot = 1.8 * math.sin(u * math.pi * 2.0)
            deform = DeformParams(
                head_rot_deg=1.2 * math.sin(u * math.pi * 2.0 - 0.4),
                ahoge_bob=3.0 * vel,
                ahoge_sway=3.5 * math.sin(u * math.pi * 4.0),
                ear_l_bob=-2.6 * arc + 1.2 * vel,
                ear_r_bob=-2.6 * arc + 1.2 * vel,
                hair_lift=3.8 * vel - 2.6 * (1.0 - arc),
                hair_sway=4.2 * math.sin(u * math.pi * 2.0 - 0.6),
                hair_phase=u * math.pi * 4.0,
                skirt_flare=2.8 * (1.0 - 0.4 * arc),
                tail_wag_y=8.5,
                tail_wag_x=3.5,
                tail_phase=u * math.pi * 6.0,
            )
            fade_in = min(1.0, u / 0.08)
            _blend_two_sprites(c, sp["stand"], sp["happy"], fade_in, dy=-jump_h, sx=sx, sy=sy, rot_deg=rot, deform=deform)
            for k in range(6):
                ang = -math.pi * 0.85 + k * (math.pi * 0.70 / 5.0)
                dist = 65.0 + u * 85.0
                px = CENTER_X + math.cos(ang) * dist
                py = 148 + math.sin(ang) * dist * 0.85 - jump_h * 0.4
                sa = math.sin(min(1.0, u * 1.15) * math.pi)
                col = (245, 196, 94) if k % 2 == 0 else (182, 162, 255)
                _draw_four_star(c, px, py, 10.5 - (k % 2) * 2, col, sa, rot_deg=u * 160 + k * 25)
        else:
            u = (t - 0.72) / 0.28
            bounce = math.sin(u * math.pi) * math.exp(-2.5 * u)
            sy = 1.0 - 0.055 * bounce
            fade = min(1.0, u / 0.35)
            deform = DeformParams(
                hair_lift=-3.2 * bounce,
                ahoge_bob=2.4 * bounce,
                ear_l_bob=1.8 * bounce,
                ear_r_bob=1.8 * bounce,
                skirt_flare=2.0 * bounce,
                tail_wag_y=5.0 * (1.0 - u),
                tail_phase=tau * 3.0,
            )
            _blend_two_sprites(c, sp["happy"], sp["stand"], fade, sx=1.0 / math.sqrt(sy), sy=sy, deform=deform)
        return c

    # 4. 点击-傲娇害羞 (4.0s gentle shy tilt + ear twitch + hair/tail flutter)
    def anim_shy(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.06, 0.94, ramp=0.10)
        hop = -9.0 * math.sin(min(1.0, t / 0.14) * math.pi) if t < 0.14 else 0.0
        w = math.sin((t - 0.12) * 2.0 * math.pi * 2.0) * blend
        wiggle = 1.6 * w
        dx = 2.0 * w
        sy = 1.0 + 0.011 * math.sin(tau * 3.0)
        sx = 1.0 / math.sqrt(sy)
        deform = DeformParams(
            head_rot_deg=1.6 * w,
            head_dx=0.0,
            ear_l_bob=2.0 * blend - 3.0 * _twitch(t, 0.38, 0.045),
            ear_r_bob=1.5 * blend - 3.0 * _twitch(t, 0.66, 0.045),
            ahoge_sway=3.8 * math.sin(tau * 3.0),
            hair_sway=3.8 * math.sin(tau * 2.0 - 0.6) * blend,
            hair_phase=tau * 2.0,
            skirt_sway=2.0 * w,
            tail_wag_y=7.2 * (0.4 + 0.6 * blend),
            tail_wag_x=3.0,
            tail_phase=tau * 4.0,
        )
        _blend_two_sprites(c, sp["stand"], sp["shy"], blend, dx=dx, dy=hop, sx=sx, sy=sy, rot_deg=wiggle, deform=deform)
        if blend > 0.01:
            for k, (ox, oy, col) in enumerate(((-96, 126, (240, 128, 158)), (100, 112, (186, 166, 255)))):
                sa = blend * (0.55 + 0.45 * math.sin(t * 12.0 + k * 2.0))
                _draw_four_star(c, CENTER_X + ox, oy + math.sin(tau + k) * 4, 8.0, col, sa, rot_deg=t * 90)
        return c

    # 5. 状态-思考 (4.5s gentle contemplative tilt + curious ear perks + soft hair & tail)
    def anim_think(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.04, 0.96, ramp=0.10)
        sy = 1.0 + 0.010 * math.sin(tau * 2.0)
        tilt = math.sin(tau) * blend
        deform = DeformParams(
            head_rot_deg=1.4 * tilt,
            head_dx=0.0,
            head_dy=-0.8 * math.sin(tau * 2.0),
            ear_l_bob=-3.0 * _twitch(t, 0.25, 0.05) - 0.8 * tilt,
            ear_r_bob=-3.0 * _twitch(t, 0.68, 0.05) + 0.8 * tilt,
            ahoge_sway=3.6 * math.sin(tau * 2.0 - 0.6),
            hair_sway=3.4 * math.sin(tau - 0.5),
            hair_phase=tau * 2.0,
            chest_expand=1.2 * math.sin(tau * 2.0),
            tail_wag_y=6.0,
            tail_wag_x=2.4,
            tail_phase=tau * 2.0,
        )
        _blend_two_sprites(c, sp["stand"], sp["think"], blend, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=0.6 * tilt, deform=deform)
        _draw_thought_bubbles(c, t, _bell(t, 0.08, 0.90, ramp=0.12))
        return c

    # 6. 状态-工作 (4.5s focused typing arm rhythm + subtle nod + lively hair & tail)
    def anim_work(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.04, 0.96, ramp=0.10)
        bob = abs(math.sin(tau * 5.0)) * blend
        sy = 1.0 - 0.012 * bob
        sx = 1.0 / math.sqrt(sy)
        deform = DeformParams(
            head_dy=1.2 * bob,
            head_rot_deg=0.8 * math.sin(tau * 2.5) * blend,
            ahoge_bob=-2.2 * bob,
            ahoge_sway=3.0 * math.sin(tau * 5.0),
            ear_l_bob=-1.8 * blend + 1.0 * bob,
            ear_r_bob=-1.8 * blend + 1.0 * bob,
            hair_sway=3.4 * math.sin(tau * 2.5 - 0.5) * blend,
            hair_lift=-1.8 * bob,
            hair_phase=tau * 5.0,
            arm_l_dy=3.8 * math.sin(tau * 6.0) * blend,
            arm_r_dy=-3.8 * math.sin(tau * 6.0) * blend,
            skirt_sway=1.2 * math.sin(tau * 2.5) * blend,
            tail_wag_y=6.8,
            tail_wag_x=2.8,
            tail_phase=tau * 4.0,
        )
        _blend_two_sprites(c, sp["stand"], sp["work"], blend, sx=sx, sy=sy, rot_deg=0.55 * math.sin(tau * 2.5) * blend, deform=deform)
        _draw_holo_console(c, t, _bell(t, 0.08, 0.90, ramp=0.12))
        return c

    # 7. 状态-整理 (4.5s gentle head nod + flowing hair & tail)
    def anim_result(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.05, 0.95, ramp=0.10)
        sy = 1.0 + 0.010 * math.sin(tau * 2.0)
        deform = DeformParams(
            head_rot_deg=1.0 * math.sin(tau * 2.0) * blend,
            head_dy=-1.0 * math.sin(tau * 3.0) * blend,
            ahoge_sway=3.0 * math.sin(tau * 2.0 - 0.5),
            ear_l_bob=-1.6 * blend,
            ear_r_bob=-1.6 * blend - 2.6 * _twitch(t, 0.52, 0.045),
            hair_sway=3.2 * math.sin(tau * 2.0 - 0.7),
            hair_phase=tau * 2.0,
            arm_l_dy=2.2 * math.sin(tau * 2.0) * blend,
            arm_r_dy=-2.2 * math.sin(tau * 2.0) * blend,
            tail_wag_y=6.2,
            tail_wag_x=2.4,
            tail_phase=tau * 3.0,
        )
        _blend_two_sprites(c, sp["stand"], sp["think"], blend, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=0.5 * math.sin(tau) * blend, deform=deform)
        _draw_crystal_cards(c, t, _bell(t, 0.08, 0.90, ramp=0.12))
        return c

    # 8. 状态-等待 (4.5s gentle expectant sway + alternating ear perks + wagging tail)
    def anim_waiting(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        rock = math.sin(tau * 2.0)
        rot = 1.2 * rock
        dx = 1.8 * rock
        sy = 1.0 + 0.010 * math.cos(tau * 4.0)
        deform = DeformParams(
            head_rot_deg=1.1 * math.sin(tau * 2.0 - 0.3),
            head_dx=0.0,
            ahoge_sway=3.8 * math.sin(tau * 2.0 - 0.8),
            ear_l_bob=-3.0 * _twitch(t, 0.20, 0.045) - 0.8 * rock,
            ear_r_bob=-3.0 * _twitch(t, 0.70, 0.045) + 0.8 * rock,
            hair_sway=4.0 * math.sin(tau * 2.0 - 0.75),
            hair_phase=tau * 2.0,
            skirt_sway=2.2 * math.sin(tau * 2.0 - 0.5),
            tail_wag_y=7.2,
            tail_wag_x=3.0,
            tail_phase=tau * 3.0,
        )
        blink_a = max(_bell(t, 0.22, 0.29, ramp=0.018), _bell(t, 0.68, 0.74, ramp=0.018))
        _blend_two_sprites(c, sp["stand"], sp["blink"], blink_a, dx=dx, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=rot, deform=deform)
        p_star = 0.45 + 0.55 * math.sin(tau * 2.0)
        _draw_four_star(c, 412, 108, 8.5, (245, 196, 94), p_star * 0.85, rot_deg=t * 180)
        return c

    # 9. 状态-完成 (4.0s celebratory jumps + clean hair/ear/skirt/tail celebration)
    def anim_success(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.08, 0.86, ramp=0.08)
        jump = 0.0
        vel = 0.0
        if 0.08 <= t <= 0.78:
            u = (t - 0.08) / 0.70
            arc = abs(math.sin(u * math.pi * 2.0))
            jump = 34.0 * (arc ** 0.8)
            vel = math.cos(u * math.pi * 2.0)
        sy = 1.0 + 0.022 * (jump / 34.0)
        sx = 1.0 / math.sqrt(sy)
        rot = 1.4 * math.sin(tau * 2.0) * blend
        deform = DeformParams(
            head_rot_deg=1.2 * math.sin(tau * 2.0 - 0.4) * blend,
            ahoge_bob=3.0 * vel * blend,
            ahoge_sway=4.0 * math.sin(tau * 3.0) * blend,
            ear_l_bob=-2.6 * blend + 1.2 * vel,
            ear_r_bob=-2.6 * blend + 1.2 * vel,
            hair_lift=(3.2 * vel - 2.0) * blend,
            hair_sway=4.5 * math.sin(tau * 2.0 - 0.6) * blend,
            hair_phase=tau * 3.0,
            skirt_flare=2.8 * blend,
            tail_wag_y=8.5,
            tail_wag_x=3.5,
            tail_phase=tau * 5.0,
        )
        _blend_two_sprites(c, sp["stand"], sp["happy"], blend, dy=-jump, sx=sx, sy=sy, rot_deg=rot, deform=deform)
        fx_fade = _bell(t, 0.08, 0.90, ramp=0.10)
        if fx_fade > 0.01:
            palette = [(182, 162, 255), (245, 196, 94), (150, 184, 250), (240, 128, 158)]
            for k in range(10):
                u = (t * 1.4 + k * 0.11) % 1.0
                px = 190 + (k * 29) + math.sin(u * 6.28 + k) * 14
                py = 42 + u * 230
                sa = fx_fade * math.sin(u * math.pi)
                _draw_four_star(c, px, py, 7.0 + (k % 3) * 2.0, palette[k % len(palette)], sa, rot_deg=u * 200 + k * 30)
        return c

    # 10. 状态-报错 (4.2s gently drooping ears + soft sigh slump)
    def anim_error(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.06, 0.92, ramp=0.10)
        slump = (0.5 - 0.5 * math.cos(tau * 2.0)) * blend
        sy = 1.0 - 0.022 * slump
        sx = 1.0 / math.sqrt(sy)
        deform = DeformParams(
            head_dy=1.6 * slump,
            head_rot_deg=-1.3 * math.sin(tau) * blend,
            ear_l_bob=3.8 * blend,
            ear_r_bob=3.8 * blend,
            ear_spread=1.8 * blend,
            ahoge_bob=2.5 * blend,
            ahoge_sway=-1.8 * math.sin(tau) * blend,
            hair_sway=2.2 * math.sin(tau - 0.6) * blend,
            hair_phase=tau,
            tail_wag_y=2.8,
            tail_phase=tau,
        )
        _blend_two_sprites(c, sp["stand"], sp["error"], blend, sx=sx, sy=sy, rot_deg=-0.8 * math.sin(tau) * blend, deform=deform)
        _draw_sweat_and_cloud(c, t, _bell(t, 0.10, 0.88, ramp=0.12))
        return c

    # 11. 睡觉-开始 (3.5s drowsy yawn -> curled sleep, ends pixel-exact on sleep!)
    def anim_sleep_start(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        if t < 0.30:
            u = t / 0.30
            b = _ease_in_out(min(1.0, u * 1.6))
            sy = 1.0 + 0.04 * math.sin(u * math.pi)
            deform = DeformParams(
                head_dy=3.0 * u,
                ear_l_bob=4.5 * u,
                ear_r_bob=4.5 * u,
                ahoge_bob=2.5 * u,
                hair_sway=3.0 * math.sin(u * math.pi),
            )
            _blend_two_sprites(c, sp["stand"], sp["blink"], b, sx=1.0 / math.sqrt(sy), sy=sy, deform=deform)
        elif t < 0.72:
            u = _ease_in_out((t - 0.30) / 0.42)
            sy_b = 1.0 - 0.18 * u
            _composite_sprite(c, sp["blink"], sx=1.0 + 0.08 * u, sy=sy_b, opacity=1.0 - u)
            sy_s = 0.92 + 0.08 * u
            _composite_sprite(c, sp["sleep"], sx=1.0 / math.sqrt(sy_s), sy=sy_s, opacity=u)
        else:
            u = (t - 0.72) / 0.28
            settle = math.sin(u * math.pi) * (1.0 - u)
            sy = 1.0 - 0.025 * settle
            _composite_sprite(c, sp["sleep"], sx=1.0 / math.sqrt(sy), sy=sy)
        return c

    # 12. 睡觉-循环 (5.0s pixel-exact seamless loop with soft dream ear twitch & breathing!)
    def anim_sleep_loop(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        breath = math.sin(tau * 2.0)
        sy = 1.0 + 0.022 * breath
        sx = 1.0 / math.sqrt(sy)
        deform = DeformParams(
            ear_l_bob=-3.5 * _twitch(t, 0.36, 0.04),
            ear_r_bob=-2.5 * _twitch(t, 0.74, 0.04),
            ahoge_sway=3.2 * math.sin(tau * 2.0 - 0.5),
            hair_sway=2.4 * math.sin(tau),
            hair_phase=tau * 2.0,
        )
        _composite_sprite(c, sp["sleep"], sx=sx, sy=sy, deform=deform)
        _draw_zzz(c, t, zzz_fonts)
        return c

    # 13. 睡觉-起来 (3.5s sleep -> wake stretch -> stand)
    def anim_sleep_end(i: int, n: int) -> Image.Image:
        t = i / n
        c = new_canvas()
        if t < 0.24:
            u = t / 0.24
            rot = 3.0 * math.sin(u * math.pi * 2.0)
            deform = DeformParams(ear_l_bob=-3.0 * math.sin(u * math.pi), ear_r_bob=-3.0 * math.sin(u * math.pi))
            _composite_sprite(c, sp["sleep"], rot_deg=rot, deform=deform)
        elif t < 0.68:
            u = _ease_in_out((t - 0.24) / 0.44)
            _composite_sprite(c, sp["sleep"], sy=1.0 + 0.08 * u, opacity=1.0 - u)
            sy_b = 0.88 + 0.16 * u
            _composite_sprite(c, sp["blink"], sx=1.0 / math.sqrt(sy_b), sy=sy_b, opacity=u)
        else:
            u = (t - 0.68) / 0.32
            open_b = _ease_in_out(min(1.0, u * 1.8))
            sy = 1.04 - 0.04 * _ease_in_out(u)
            deform = DeformParams(
                ear_l_bob=-3.5 * (1.0 - u),
                ear_r_bob=-3.5 * (1.0 - u),
                hair_lift=-3.0 * math.sin(u * math.pi),
            )
            _blend_two_sprites(c, sp["blink"], sp["stand"], open_b, sx=1.0 / math.sqrt(sy), sy=sy, deform=deform)
        return c

    jobs = [
        ("待机呼吸", 6.0, anim_idle),
        ("拖拽悬空", 3.0, anim_drag),
        ("点击-开心跃动", 3.6, anim_happy),
        ("点击-傲娇害羞", 4.0, anim_shy),
        ("状态-思考", 4.5, anim_think),
        ("状态-工作", 4.5, anim_work),
        ("状态-整理", 4.5, anim_result),
        ("状态-等待", 4.5, anim_waiting),
        ("状态-完成", 4.0, anim_success),
        ("状态-报错", 4.2, anim_error),
        ("睡觉-开始", 3.5, anim_sleep_start),
        ("睡觉-循环", 5.0, anim_sleep_loop),
        ("睡觉-起来", 3.5, anim_sleep_end),
    ]

    for idx, (name, sec, fn) in enumerate(jobs, start=1):
        frames = int(round(sec * FPS))
        dst = STEP04_DIR / f"{name}.webm"
        _encode_frames(dst, frames, fn)
        print(f"[{idx:02d}/{len(jobs)}] {name}.webm ({sec:.1f}s, {frames}f) -> {dst.stat().st_size / 1024:.0f} KB", flush=True)

    print(f"全部 {len(jobs)} 个核心动画渲染完成 -> {STEP04_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
