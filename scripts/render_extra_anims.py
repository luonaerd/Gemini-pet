"""Render 11 additional 640x360 VP9-alpha animations at true 60fps:
  - 东张西望: 15-angle (~24° step) DIS optical-flow smooth turn ending pixel-exact on mirror(stand)
    so dsh-pet's post-turn scaleX(-1) flip has ZERO snap or ghosting!
  - 原地360度展示: 12-angle true-3D clockwise 360° turnaround with DIS optical flow & accurate heterochromia!
  - All daily/play/food/click/impact actions upgraded with Live2D multi-zone deformation & sub-pixel warp.

用法:
  python scripts/render_extra_anims.py --skip-walk
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import label

from _common import STEP04_DIR, get_ffmpeg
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
    _blend_two_sprites,
    _composite_sprite,
    _draw_four_star,
    _ease_in_out,
    _encode_frames,
    _twitch,
)

TURN_LEFT_DIR = POSES_DIR / "turn_left"
TURN_RIGHT_DIR = POSES_DIR / "turn_right"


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
    sp._rig = None
    return sp


def _align_turn_sprite(path: Path, target_h: float, mirror: bool = False) -> Image.Image:
    """Place a turnaround sprite onto 640x360 canvas aligned by upper-body center & consistent feet."""
    raw = Image.open(path).convert("RGBA")
    if mirror:
        raw = ImageOps.mirror(raw)
    scale = target_h / raw.height
    nw = max(2, int(round(raw.width * scale)))
    nh = max(2, int(round(target_h)))
    im = raw.resize((nw, nh), Image.Resampling.LANCZOS)
    arr = np.array(im)
    ys, xs = np.where(arr[:, :, 3] > 32)
    y_min, y_max = int(ys.min()), int(ys.max())
    # Align horizontally by head/upper-body median so turning hair/tail never shifts head center
    head_cut = y_min + int((y_max - y_min) * 0.55)
    head_xs = xs[ys <= head_cut]
    med_x = float(np.median(head_xs)) if len(head_xs) else nw / 2.0
    bottom_y = float(y_max)
    return warp_rgba_affine(im, W, H, med_x, bottom_y, CENTER_X, FEET_Y)


def _draw_heart(layer: Image.Image, cx: float, cy: float, size: float, rgb: tuple[int, int, int], alpha: float) -> None:
    if alpha <= 0.02 or size <= 1.0:
        return
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    a = int(max(0, min(255, alpha * 235)))
    r = size * 0.52
    draw.ellipse((cx - r * 1.45, cy - r * 0.9, cx + r * 0.1, cy + r * 0.65), fill=(rgb[0], rgb[1], rgb[2], a))
    draw.ellipse((cx - r * 0.1, cy - r * 0.9, cx + r * 1.45, cy + r * 0.65), fill=(rgb[0], rgb[1], rgb[2], a))
    pts = [(cx - r * 1.38, cy + r * 0.08), (cx + r * 1.38, cy + r * 0.08), (cx, cy + r * 1.65)]
    draw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], a))
    layer.alpha_composite(ov)


def _angle_to_seq_pos(deg: float, angles: list[float]) -> float:
    """Map continuous rotation angle (degrees) to exact fractional sequence index for constant angular velocity."""
    if deg <= angles[0]:
        return 0.0
    if deg >= angles[-1]:
        return float(len(angles) - 1)
    for k in range(len(angles) - 1):
        a0, a1 = angles[k], angles[k + 1]
        if a0 <= deg <= a1:
            return k + (deg - a0) / max(a1 - a0, 1e-6)
    return float(len(angles) - 1)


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

    # Build dense turnaround sequences + DIS optical flow pairs
    stand_c = warp_rgba_affine(sp["stand"].img, W, H, sp["stand"].med_x, sp["stand"].bottom_y, CENTER_X, FEET_Y)
    stand_mir_sp = _mirrored_sprite(POSES_DIR / "stand.png", STAND_H)
    stand_mir_c = warp_rgba_affine(stand_mir_sp.img, W, H, stand_mir_sp.med_x, stand_mir_sp.bottom_y, CENTER_X, FEET_Y)

    # 8-angle left turnaround (t1..t8: 0° -> 25° -> 55° -> 90° -> 115° -> 140° -> 162° -> 180°)
    # Replace index 0 with exact stand.png so Frame 0 matches 待机呼吸 pixel-for-pixel!
    tl_paths = [TURN_LEFT_DIR / f"t{i}.png" for i in range(1, 9)]
    tr_paths = [TURN_RIGHT_DIR / f"r{i}.png" for i in range(1, 5)]
    assert all(p.is_file() for p in tl_paths), "Missing turn_left/t1..t8.png"
    assert all(p.is_file() for p in tr_paths), "Missing turn_right/r1..r4.png"

    left_canvases = [stand_c] + [_align_turn_sprite(p, STAND_H, mirror=False) for p in tl_paths[1:]]
    # 15-angle seamless mirror-turn sequence for 东张西望:
    # 0°(stand) -> 25°L -> 55°L -> 90°L -> 115° -> 140° -> 162° -> 180° ->
    # mirror(162°) -> mirror(140°) -> mirror(115°) -> mirror(90°L) -> mirror(55°L) -> mirror(25°L) -> mirror(stand)
    turn_mirror_seq = left_canvases + [
        _align_turn_sprite(p, STAND_H, mirror=True) for p in reversed(tl_paths[1:7])
    ] + [stand_mir_c]

    # 13-frame true-3D 360° sequence for 原地360度展示 (returns to exact unmirrored stand!):
    # 0° -> 25° -> 55° -> 90° -> 115° -> 140° -> 162° -> 180° -> 215° -> 250° -> 275° -> 330° -> 0°
    spin360_seq = left_canvases + [_align_turn_sprite(p, STAND_H, mirror=False) for p in tr_paths] + [stand_c]

    print("[INFO] Precomputing DIS optical flow for 15-angle 东张西望 & 12-angle 原地360度展示...", flush=True)
    turn_mirror_pairs = build_flow_sequence(turn_mirror_seq, closed_loop=False, max_disp=44.0)
    spin360_pairs = build_flow_sequence(spin360_seq, closed_loop=False, max_disp=46.0)

    # Also precompute optical-flow turn between dance <-> dance_r via stand for silky dance transition
    dance_l_c = warp_rgba_affine(sp["dance"].img, W, H, sp["dance"].med_x, sp["dance"].bottom_y, CENTER_X, FEET_Y)
    dance_r_c = warp_rgba_affine(sp["dance_r"].img, W, H, sp["dance_r"].med_x, sp["dance_r"].bottom_y, CENTER_X, FEET_Y)
    dance_flip_seq = [dance_l_c, stand_c, dance_r_c]
    dance_flip_pairs = build_flow_sequence(dance_flip_seq, closed_loop=False, max_disp=48.0)

    canvas_rig = make_canvas_rig(W, H, CENTER_X, FEET_Y, STAND_H, body_w=206.0)

    def new_canvas() -> Image.Image:
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # 1. 东张西望 (turn, 3.2s @ 60fps: 15-angle continuous optical-flow turn ending EXACTLY on mirror(stand)!)
    def anim_turn(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        max_idx = float(len(turn_mirror_seq) - 1)  # 14.0

        # Continuous piecewise-smooth angle trajectory:
        # 0.00..0.22: glance left smoothly (0 -> 3.0 = 90° left)
        # 0.22..0.32: brief curious peek left (linger smoothly around 3.0..3.15)
        # 0.32..0.72: graceful continuous clockwise spin around the back (3.15 -> 11.0 = 90° right)
        # 0.72..0.82: brief curious peek right (linger smoothly around 11.0..11.15)
        # 0.82..1.00: turn smoothly forward to mirror(stand) (11.15 -> 14.0)
        if t < 0.22:
            u = _ease_in_out(t / 0.22)
            pos = 3.0 * u
            spin_vel = math.sin((t / 0.22) * math.pi) * 0.55
            hop = -3.0 * math.sin((t / 0.22) * math.pi)
        elif t < 0.32:
            u = (t - 0.22) / 0.10
            pos = 3.0 + 0.15 * _ease_in_out(u)
            spin_vel = 0.04
            hop = -1.2 * math.sin(u * math.pi)
        elif t < 0.72:
            u = _ease_in_out((t - 0.32) / 0.40)
            pos = 3.15 + (11.0 - 3.15) * u
            spin_vel = math.sin(((t - 0.32) / 0.40) * math.pi) * 0.95
            hop = -6.5 * math.sin(((t - 0.32) / 0.40) * math.pi)
        elif t < 0.82:
            u = (t - 0.72) / 0.10
            pos = 11.0 + 0.15 * _ease_in_out(u)
            spin_vel = 0.04
            hop = -1.2 * math.sin(u * math.pi)
        else:
            u = _ease_in_out((t - 0.82) / 0.18)
            pos = 11.15 + (max_idx - 11.15) * u
            spin_vel = math.sin(((t - 0.82) / 0.18) * math.pi) * 0.55
            hop = -2.8 * math.sin(((t - 0.82) / 0.18) * math.pi)

        base_frame = sample_flow_sequence(turn_mirror_seq, turn_mirror_pairs, pos, closed_loop=False)

        env = _bell(t, 0.01, 0.99, ramp=0.06)
        mirrored = pos >= 7.0
        peek_l = _bell(t, 0.20, 0.34, ramp=0.04)
        peek_r = _bell(t, 0.70, 0.84, ramp=0.04)
        deform = DeformParams(
            ahoge_sway=-3.8 * spin_vel * env,
            ahoge_bob=-1.8 * spin_vel * env,
            ear_l_bob=(-2.4 * peek_l - 1.2 * spin_vel) * env,
            ear_r_bob=(-2.4 * peek_r - 1.2 * spin_vel) * env,
            hair_sway=4.8 * spin_vel * env,
            hair_lift=-2.6 * spin_vel * env,
            hair_phase=tau * 2.0,
            skirt_flare=2.4 * spin_vel * env,
            skirt_sway=2.4 * spin_vel * env,
            tail_wag_y=4.8 * env,
            tail_wag_x=2.2 * env,
            tail_phase=tau * 2.5,
            mirrored=mirrored,
        )
        sy = 1.0 + 0.012 * (-hop / 6.5)
        sx = 1.0 / math.sqrt(sy)
        return deform_and_transform_canvas(
            base_frame,
            canvas_rig,
            deform,
            CENTER_X,
            FEET_Y,
            dy=hop,
            sx=sx,
            sy=sy,
            rot_deg=0.45 * math.sin(tau) * env,
        )

    # 2. 原地360度展示 (小动作, 4.4s @ 60fps: true-3D 12-angle optical-flow 360° spin with constant angular velocity!)
    spin360_angles = [0.0, 25.0, 55.0, 90.0, 115.0, 140.0, 162.0, 180.0, 215.0, 250.0, 275.0, 330.0, 360.0]

    def anim_spin360(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()

        if t < 0.72:
            u = _ease_in_out(t / 0.72)
            deg = 360.0 * u
            pos = _angle_to_seq_pos(deg, spin360_angles)
            spin_vel = math.sin((t / 0.72) * math.pi)
            hop = -7.5 * abs(math.sin((t / 0.72) * math.pi * 2.0)) * _bell(t, 0.03, 0.70, 0.08)
            base_frame = sample_flow_sequence(spin360_seq, spin360_pairs, pos, closed_loop=False)
            deform = DeformParams(
                ahoge_sway=-4.5 * spin_vel,
                ahoge_bob=-2.2 * spin_vel,
                ear_l_bob=-1.8 * spin_vel,
                ear_r_bob=-1.8 * spin_vel,
                hair_sway=5.8 * spin_vel,
                hair_lift=-3.2 * spin_vel,
                hair_phase=tau * 3.0,
                skirt_flare=3.0 * spin_vel,
                skirt_sway=3.0 * spin_vel,
                tail_wag_y=5.5 * spin_vel,
                tail_phase=tau * 3.0,
            )
            sy = 1.0 + 0.014 * (-hop / 7.5)
            c = deform_and_transform_canvas(
                base_frame,
                canvas_rig,
                deform,
                CENTER_X,
                FEET_Y,
                dy=hop,
                sx=1.0 / math.sqrt(sy),
                sy=sy,
            )
        elif t < 0.88:
            u = (t - 0.72) / 0.16
            b_in = _ease_in_out(min(1.0, u / 0.35))
            sy = 1.0 + 0.020 * math.sin(u * math.pi)
            deform = DeformParams(
                head_rot_deg=1.2 * math.sin(u * math.pi),
                ear_l_bob=-2.2 * math.sin(u * math.pi),
                ear_r_bob=-2.2 * math.sin(u * math.pi),
                hair_sway=3.2 * math.sin(u * math.pi),
                arm_l_rot_deg=-10.0 * math.sin(u * math.pi * 2.0),
                tail_wag_y=6.5,
                tail_phase=tau * 4.0,
            )
            _blend_two_sprites(c, sp["stand"], sp["wave"], b_in, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=1.0 * math.sin(u * math.pi), deform=deform)
        else:
            u = _ease_in_out((t - 0.88) / 0.12)
            deform = DeformParams(
                hair_sway=3.0 * (1.0 - u),
                tail_wag_y=5.0 * (1.0 - u),
                tail_phase=tau * 3.0,
            )
            _blend_two_sprites(c, sp["wave"], sp["stand"], u, deform=deform)

        ring = _bell(t, 0.06, 0.88, ramp=0.10)
        if ring > 0.02:
            for k in range(4):
                ang = tau * 2.0 + k * (math.pi / 2.0)
                px = CENTER_X + math.cos(ang) * 112.0
                py = 236.0 + math.sin(ang) * 26.0
                col = (245, 196, 94) if k % 2 == 0 else (184, 166, 255)
                _draw_four_star(c, px, py, 8.5, col, ring * (0.65 + 0.35 * math.sin(ang)), rot_deg=ang * 60)
        return c

    # 3. 碰撞-眩晕转圈 (impacts, 3.6s)
    def anim_dizzy(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        if t < 0.12:
            u = t / 0.12
            sy = 1.0 - 0.12 * math.sin(u * math.pi)
            deform = DeformParams(
                ear_l_bob=6.0 * math.sin(u * math.pi),
                ear_r_bob=6.0 * math.sin(u * math.pi),
                hair_lift=-6.0 * math.sin(u * math.pi),
                skirt_flare=5.0 * math.sin(u * math.pi),
            )
            _blend_two_sprites(c, sp["stand"], sp["dizzy"], _ease_in_out(u), sx=1.0 / math.sqrt(sy), sy=sy, deform=deform)
        else:
            blend = _bell(t, 0.05, 0.94, ramp=0.10)
            w = math.sin(tau * 3.0) * blend
            wobble = 2.6 * w
            dx = 2.8 * w
            sy = 1.0 - 0.012 * abs(w)
            deform = DeformParams(
                head_rot_deg=1.8 * math.sin(tau * 3.0 - 0.35) * blend,
                ahoge_sway=-5.2 * math.sin(tau * 3.0 - 0.9) * blend,
                ear_l_bob=3.0 * blend + 1.2 * w,
                ear_r_bob=3.0 * blend - 1.2 * w,
                hair_sway=-4.8 * math.sin(tau * 3.0 - 0.7) * blend,
                hair_phase=tau * 3.0,
                skirt_sway=-2.8 * math.sin(tau * 3.0 - 0.5) * blend,
                tail_wag_y=5.5,
                tail_phase=tau * 2.5,
            )
            _blend_two_sprites(c, sp["stand"], sp["dizzy"], blend, dx=dx, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=wobble, deform=deform)
            star_fade = _bell(t, 0.10, 0.88, ramp=0.10)
            if star_fade > 0.02:
                for k in range(3):
                    ang = tau * 2.8 + k * (2.0 * math.pi / 3.0)
                    px = CENTER_X + dx + math.cos(ang) * 58.0
                    py = 76.0 + math.sin(ang) * 14.0
                    depth = 0.72 + 0.28 * math.sin(ang)
                    col = (245, 196, 94) if k != 2 else (196, 174, 255)
                    _draw_four_star(c, px, py, 10.5 * depth, col, star_fade * depth, rot_deg=ang * 45)
        return c

    # 4. 点击-元气挥手 (clicks & whisper, 3.6s)
    def anim_wave(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.05, 0.94, ramp=0.09)
        hop = -10.0 * abs(math.sin(t * math.pi * 2.0)) * _bell(t, 0.08, 0.78, 0.12)
        wave_s = math.sin(tau * 3.0) * blend
        sy = 1.0 + 0.014 * wave_s
        deform = DeformParams(
            head_rot_deg=1.3 * math.sin(tau * 2.0 - 0.3) * blend,
            head_dy=-1.0 * abs(wave_s),
            ahoge_sway=4.2 * math.sin(tau * 3.0 - 0.6) * blend,
            ear_l_bob=-2.4 * blend + 1.0 * wave_s,
            ear_r_bob=-2.4 * blend - 1.0 * wave_s,
            hair_sway=4.8 * math.sin(tau * 2.0 - 0.6) * blend,
            hair_lift=-2.0 * abs(hop / 10.0),
            hair_phase=tau * 3.0,
            arm_l_rot_deg=12.0 * math.sin(tau * 4.0) * blend,
            arm_r_rot_deg=-5.0 * math.sin(tau * 2.0) * blend,
            skirt_sway=2.4 * wave_s,
            tail_wag_y=7.5,
            tail_wag_x=3.2,
            tail_phase=tau * 4.0,
        )
        _blend_two_sprites(c, sp["stand"], sp["wave"], blend, dy=hop, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=1.2 * wave_s, deform=deform)
        fx = _bell(t, 0.12, 0.86, ramp=0.12)
        if fx > 0.02:
            for k, (ox, oy, col) in enumerate(((-102, 130, (245, 196, 94)), (-116, 166, (186, 166, 255)), (106, 108, (240, 128, 158)))):
                sa = fx * (0.55 + 0.45 * math.sin(t * 14.0 + k * 2.1))
                _draw_four_star(c, CENTER_X + ox, oy + hop * 0.5 + math.sin(t * 8 + k) * 4, 8.5, col, sa, rot_deg=t * 120)
        return c

    # 5. 超大伸懒腰 (小动作, 4.4s)
    def anim_stretch(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.08, 0.92, ramp=0.14)
        peak = _bell(t, 0.20, 0.78, ramp=0.18)
        sy = 1.0 + 0.055 * peak
        sx = 1.0 / math.sqrt(sy)
        deform = DeformParams(
            head_dy=-1.6 * peak,
            head_rot_deg=1.0 * math.sin(tau * 2.0) * peak,
            ahoge_bob=-2.8 * peak,
            ahoge_sway=3.5 * math.sin(tau * 2.0) * peak,
            ear_l_bob=-2.8 * peak,
            ear_r_bob=-2.8 * peak,
            hair_lift=-3.5 * peak,
            hair_sway=3.8 * math.sin(tau * 2.0 - 0.5) * blend,
            hair_phase=tau * 2.0,
            chest_expand=2.4 * peak,
            arm_l_dy=-4.5 * peak,
            arm_r_dy=-4.5 * peak,
            tail_wag_y=7.0,
            tail_wag_x=3.0,
            tail_phase=tau * 2.0,
        )
        _blend_two_sprites(c, sp["stand"], sp["stretch"], blend, sx=sx, sy=sy, rot_deg=0.9 * math.sin(tau * 2.0) * peak, deform=deform)
        if peak > 0.05:
            for k, (ox, oy, col) in enumerate(((-96, 96, (192, 174, 255)), (98, 92, (245, 196, 94)))):
                _draw_four_star(c, CENTER_X + ox, oy - peak * 12, 8.5 * peak, col, peak * 0.9, rot_deg=t * 90 + k * 35)
        return c

    # 6. 星光魔球玩耍 (玩耍, 4.6s)
    def anim_play_orb(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.06, 0.94, ramp=0.10)
        bob = math.sin(tau * 3.0) * blend
        sy = 1.0 + 0.012 * bob
        deform = DeformParams(
            head_rot_deg=1.1 * math.sin(tau * 1.5 - 0.3) * blend,
            head_dy=-1.0 * bob,
            ahoge_sway=3.5 * math.sin(tau * 3.0 - 0.6) * blend,
            ear_l_bob=-2.0 * blend - 2.4 * _twitch(t, 0.34, 0.045),
            ear_r_bob=-2.0 * blend - 2.4 * _twitch(t, 0.68, 0.045),
            hair_sway=4.0 * math.sin(tau * 1.5 - 0.6) * blend,
            hair_lift=-1.8 * abs(bob),
            hair_phase=tau * 2.5,
            arm_l_dy=2.4 * math.sin(tau * 3.0) * blend,
            arm_r_dy=-2.4 * math.sin(tau * 3.0) * blend,
            tail_wag_y=7.0,
            tail_wag_x=3.0,
            tail_phase=tau * 3.5,
        )
        _blend_two_sprites(c, sp["stand"], sp["play_orb"], blend, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=0.8 * math.sin(tau * 1.5) * blend, deform=deform)
        fx = _bell(t, 0.10, 0.88, ramp=0.12)
        if fx > 0.02:
            for k in range(4):
                ang = tau * 2.5 + k * (math.pi / 2.0)
                px = 306.0 + math.cos(ang) * 44.0
                py = 224.0 + math.sin(ang) * 22.0
                col = (245, 196, 94) if k % 2 == 0 else (196, 174, 255)
                _draw_four_star(c, px, py, 7.5, col, fx * 0.95, rot_deg=ang * 60)
        return c

    # 7. 星光轻快宅舞 (玩耍, 4.8s @ 60fps: bouncy Live2D dance + smooth optical-flow twirl flip!)
    def anim_dance(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.05, 0.95, ramp=0.08)
        beat = abs(math.sin(tau * 4.0)) * blend
        beat_lag = abs(math.sin(tau * 4.0 - 0.55)) * blend
        dy = -14.0 * beat
        rot = 2.4 * math.sin(tau * 2.0) * blend
        sy = 1.0 + 0.020 * beat - 0.014 * (1.0 - beat) * blend
        sx = 1.0 / math.sqrt(sy)

        mirrored = t >= 0.50
        deform = DeformParams(
            head_rot_deg=1.8 * math.sin(tau * 2.0 - 0.35) * blend,
            head_dy=-1.6 * beat_lag,
            ahoge_sway=5.0 * math.sin(tau * 4.0 - 0.7) * blend,
            ahoge_bob=-2.6 * beat_lag,
            ear_l_bob=-2.4 * beat_lag + 1.0 * math.sin(tau * 2.0) * blend,
            ear_r_bob=-2.4 * beat_lag - 1.0 * math.sin(tau * 2.0) * blend,
            hair_sway=6.2 * math.sin(tau * 2.0 - 0.65) * blend,
            hair_lift=(-4.2 * beat_lag + 1.2) * blend,
            hair_phase=tau * 4.0,
            arm_l_rot_deg=11.0 * math.sin(tau * 4.0) * blend,
            arm_r_rot_deg=-11.0 * math.sin(tau * 4.0) * blend,
            skirt_sway=4.0 * math.sin(tau * 2.0 - 0.45) * blend,
            skirt_flare=3.2 * beat,
            tail_wag_y=8.5,
            tail_wag_x=3.5,
            tail_phase=tau * 5.0,
            mirrored=mirrored,
        )

        if t < 0.08:
            _blend_two_sprites(c, sp["stand"], sp["dance"], _ease_in_out(t / 0.08), dy=dy, sx=sx, sy=sy, rot_deg=rot, deform=deform)
        elif t > 0.92:
            _blend_two_sprites(c, sp["dance_r"], sp["stand"], _ease_in_out((t - 0.92) / 0.08), dy=dy, sx=sx, sy=sy, rot_deg=rot, deform=deform)
        elif t < 0.44:
            _composite_sprite(c, sp["dance"], dy=dy, sx=sx, sy=sy, rot_deg=rot, deform=deform)
        elif t < 0.56:
            # Optical-flow smooth twirl transition through center (dance -> stand -> dance_r)!
            u = _ease_in_out((t - 0.44) / 0.12)
            base_frame = sample_flow_sequence(dance_flip_seq, dance_flip_pairs, u * 2.0, closed_loop=False)
            c = deform_and_transform_canvas(base_frame, canvas_rig, deform, CENTER_X, FEET_Y, dy=dy, sx=sx, sy=sy, rot_deg=rot)
        else:
            _composite_sprite(c, sp["dance_r"], dy=dy, sx=sx, sy=sy, rot_deg=rot, deform=deform)

        fx = _bell(t, 0.08, 0.90, ramp=0.10)
        if fx > 0.02:
            palette = [(240, 128, 158), (186, 166, 255), (245, 196, 94), (150, 184, 250)]
            for k in range(6):
                u = (t * 2.0 + k * 0.17) % 1.0
                px = 205 + k * 46 + math.sin(u * 6.28 + k) * 10
                py = 250 - u * 165
                _draw_four_star(c, px, py, 8.0, palette[k % len(palette)], fx * math.sin(u * math.pi), rot_deg=u * 180)
        return c

    # 8. 喝星光奶茶 (吃什么, 4.6s)
    def anim_milktea(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.06, 0.94, ramp=0.10)
        sip = math.sin(tau * 3.0) * blend
        sy = 1.0 + 0.012 * sip
        deform = DeformParams(
            head_dy=-1.0 * sip,
            head_rot_deg=1.1 * math.sin(tau * 1.5 - 0.3) * blend,
            ahoge_sway=3.2 * math.sin(tau * 3.0 - 0.5) * blend,
            ear_l_bob=-2.8 * _twitch(t, 0.30, 0.045) - 1.0 * sip,
            ear_r_bob=-2.8 * _twitch(t, 0.65, 0.045) - 1.0 * sip,
            hair_sway=3.4 * math.sin(tau * 1.5 - 0.6) * blend,
            hair_phase=tau * 2.0,
            chest_expand=1.4 * sip,
            tail_wag_y=7.0,
            tail_wag_x=2.8,
            tail_phase=tau * 3.5,
        )
        _blend_two_sprites(c, sp["stand"], sp["milktea"], blend, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=0.75 * math.sin(tau * 1.5) * blend, deform=deform)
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

    # 9. 偷吃星光小饼干 (吃什么, 4.6s)
    def anim_snack(i: int, n: int) -> Image.Image:
        t = i / n
        tau = 2.0 * math.pi * t
        c = new_canvas()
        blend = _bell(t, 0.06, 0.94, ramp=0.10)
        munch = abs(math.sin(tau * 5.0)) * blend
        sy = 1.0 - 0.012 * munch
        deform = DeformParams(
            head_dy=1.2 * munch,
            head_rot_deg=1.1 * math.sin(tau * 2.5 - 0.3) * blend,
            ahoge_bob=-2.0 * munch,
            ahoge_sway=3.4 * math.sin(tau * 2.5 - 0.5) * blend,
            ear_l_bob=-2.6 * _twitch(t, 0.28, 0.045) + 1.0 * munch,
            ear_r_bob=-2.6 * _twitch(t, 0.62, 0.045) + 1.0 * munch,
            hair_sway=3.6 * math.sin(tau * 2.5 - 0.6) * blend,
            hair_lift=-1.4 * munch,
            hair_phase=tau * 3.0,
            tail_wag_y=7.5,
            tail_wag_x=3.0,
            tail_phase=tau * 4.5,
        )
        _blend_two_sprites(c, sp["stand"], sp["snack"], blend, sx=1.0 / math.sqrt(sy), sy=sy, rot_deg=0.8 * math.sin(tau * 2.5) * blend, deform=deform)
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
        ("东张西望", 3.2, anim_turn),
        ("碰撞-眩晕转圈", 3.6, anim_dizzy),
        ("点击-元气挥手", 3.6, anim_wave),
        ("超大伸懒腰", 4.4, anim_stretch),
        ("原地360度展示", 4.4, anim_spin360),
        ("星光魔球玩耍", 4.6, anim_play_orb),
        ("星光轻快宅舞", 4.8, anim_dance),
        ("喝星光奶茶", 4.6, anim_milktea),
        ("偷吃星光小饼干", 4.6, anim_snack),
    ]

    for idx, (name, sec, fn) in enumerate(jobs, start=1):
        frames = int(round(sec * FPS))
        dst = STEP04_DIR / f"{name}.webm"
        _encode_frames(dst, frames, fn)
        print(f"[{idx:02d}/{len(jobs)}] {name}.webm ({sec:.1f}s, {frames}f) -> {dst.stat().st_size / 1024:.0f} KB", flush=True)

    print(f"全部 {len(jobs)} 个新增动画渲染完成 -> {STEP04_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
