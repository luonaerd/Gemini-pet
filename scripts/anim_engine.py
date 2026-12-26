"""Next-gen 2D desktop pet animation engine: Live2D-style multi-zone mesh deformation
+ OpenCV DIS bidirectional optical-flow morphing (zero ghosting, true 60fps motion).

Used by render_chibi_anims.py, render_extra_anims.py, and render_walk_upgrade.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DeformParams:
    """Per-frame continuous multi-zone Live2D-style deformation parameters.

    All displacements are in sprite-local pixels (relative to ~264px sprite height)
    and automatically scaled with the sprite dimensions.
    """

    # Hair long side/back locks traveling wave (independent secondary motion)
    hair_sway: float = 0.0        # horizontal sway amplitude (px) at hair tips
    hair_lift: float = 0.0        # vertical float/bounce (px, negative = billows up)
    hair_phase: float = 0.0       # radians for traveling wave from top to tips
    # Top ahoge (呆毛) spring bounce
    ahoge_sway: float = 0.0       # horizontal swing (px)
    ahoge_bob: float = 0.0        # vertical bounce (px)
    # Cat ears perk / droop / independent twitch
    ear_l_bob: float = 0.0        # left ear vertical shift / tilt (px)
    ear_r_bob: float = 0.0        # right ear vertical shift / tilt (px)
    ear_spread: float = 0.0       # outward/inward ear flare (px)
    # Head & face 2.5D motion (rigid face core pivoting gently above neck)
    head_dx: float = 0.0          # horizontal 2.5D head shift (px)
    head_dy: float = 0.0          # vertical head nod/bob (px)
    head_rot_deg: float = 0.0     # head roll around neck pivot (degrees)
    # Upper-body / chest breathing & shoulder sway
    chest_expand: float = 0.0     # subtle ribcage breath expansion (px)
    torso_sway: float = 0.0       # horizontal upper-torso twist/sway (px)
    # Left & right arms/sleeves gentle swing & shoulder-pivot rotation
    arm_l_dy: float = 0.0         # viewer-left arm vertical swing (px)
    arm_r_dy: float = 0.0         # viewer-right arm vertical swing (px)
    arm_sway: float = 0.0         # forward/back horizontal arm sway (px)
    arm_l_rot_deg: float = 0.0    # viewer-left arm rotation around shoulder pivot (deg)
    arm_r_rot_deg: float = 0.0    # viewer-right arm rotation around shoulder pivot (deg)
    # Pleated skirt flare & sway
    skirt_sway: float = 0.0       # horizontal skirt hem swing (px)
    skirt_flare: float = 0.0      # outward skirt puff/flare (px)
    # Cat tail continuous traveling-wave wag
    tail_wag_y: float = 0.0       # vertical tail tip wave (px)
    tail_wag_x: float = 0.0       # horizontal tail reach/curl (px)
    tail_phase: float = 0.0       # radians for smooth S-wave along tail
    # Flip tail/asymmetric side if sprite is horizontally mirrored
    mirrored: bool = False


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss2d(u: np.ndarray, v: np.ndarray, cu: float, cv: float, su: float, sv: float) -> np.ndarray:
    du = (u - cu) / max(su, 1e-5)
    dv = (v - cv) / max(sv, 1e-5)
    return np.exp(-0.5 * (du * du + dv * dv))


def _to_premul(rgba: np.ndarray) -> np.ndarray:
    """Convert uint8 RGBA (H,W,4) to float32 premultiplied RGBA [0..255]."""
    f = rgba.astype(np.float32)
    a = f[:, :, 3:4] / 255.0
    out = np.empty_like(f)
    out[:, :, :3] = f[:, :, :3] * a
    out[:, :, 3:4] = f[:, :, 3:4]
    return out


def _from_premul(premul: np.ndarray) -> np.ndarray:
    """Convert float32 premultiplied RGBA [0..255] back to clean uint8 RGBA."""
    a = np.clip(premul[:, :, 3:4], 0.0, 255.0)
    a_norm = a / 255.0
    rgb = np.where(a > 1.0, np.clip(premul[:, :, :3] / np.maximum(a_norm, 1e-4), 0.0, 255.0), 0.0)
    return np.concatenate([rgb, a], axis=2).astype(np.uint8)


class RiggedSpriteCache:
    """Caches normalized coordinate grids and smooth anatomical weight fields per sprite size."""

    def __init__(self, img: Image.Image, med_x: float, top_y: float, bottom_y: float, pad: int = 24):
        raw = np.array(img.convert("RGBA"), dtype=np.uint8)
        h, w, _ = raw.shape
        self.pad = pad
        self.pw = w + pad * 2
        self.ph = h + pad * 2

        padded = np.zeros((self.ph, self.pw, 4), dtype=np.uint8)
        padded[pad : pad + h, pad : pad + w] = raw
        self.premul = _to_premul(padded)

        self.med_x = med_x + pad
        self.top_y = top_y + pad
        self.bottom_y = bottom_y + pad
        self.body_h = max(16.0, bottom_y - top_y)
        self.body_w = max(16.0, float(w))
        self.scale = self.body_h / 264.0

        # Base pixel grid (float32)
        yy, xx = np.mgrid[0 : self.ph, 0 : self.pw].astype(np.float32)
        self.grid_x = xx
        self.grid_y = yy

        # Normalized anatomical coords:
        # u = 0 at body center (med_x), +/-0.5 at left/right silhouette bounds
        # v = 0 at top of ahoge/ears, v = 1 at bottom of shoes
        u = (xx - self.med_x) / self.body_w
        v = (yy - self.top_y) / self.body_h
        self.u = u
        self.v = v

        # Neck pivot in pixel coords (just below chin so small head tilt never stretches neck)
        self.neck_x = self.med_x
        self.neck_y = self.top_y + self.body_h * 0.555
        self.rx_neck = xx - self.neck_x
        self.ry_neck = yy - self.neck_y

        # Smooth C-infinity anatomical zone masks (zero tearing, face & neck stay cohesive)
        # 1. Head region: wide gentle transition across neck (v=0.48..0.65) prevents neck shear
        self.w_head = 1.0 - _smoothstep(0.48, 0.65, v)

        # 2. Face & neck protection mask — excluded from hair/ear/arm warps
        face_core = _gauss2d(u, v, 0.0, 0.40, 0.24, 0.16)
        self.not_face = np.clip(1.0 - face_core * 1.25, 0.0, 1.0)

        # 3. Ahoge (top hair curl at center top v=0.0..0.14)
        self.w_ahoge = _gauss2d(u, v, 0.0, 0.055, 0.13, 0.065) * (1.0 - _smoothstep(0.11, 0.17, v))

        # 4. Left & right cat ears
        self.w_ear_l = _gauss2d(u, v, -0.27, 0.13, 0.13, 0.095) * (1.0 - _smoothstep(0.21, 0.28, v))
        self.w_ear_r = _gauss2d(u, v, 0.27, 0.13, 0.13, 0.095) * (1.0 - _smoothstep(0.21, 0.28, v))

        # 5. Long wavy side & back hair locks (outer sides + lower hair tips, protects face & shoes)
        outer_x = _smoothstep(0.17, 0.34, np.abs(u))
        hair_v = _smoothstep(0.24, 0.42, v) * (1.0 - _smoothstep(0.76, 0.90, v))
        # Progressive flexibility: hair tips near v=0.72 move much more than roots near v=0.30
        hair_len = _smoothstep(0.26, 0.78, v)
        self.w_hair = outer_x * hair_v * (0.35 + 0.65 * hair_len) * self.not_face
        self.hair_v_norm = np.clip((v - 0.25) / 0.58, 0.0, 1.0)

        # 6. Upper torso / chest breathing (v=0.54..0.72, center)
        self.w_chest = _gauss2d(u, v, 0.0, 0.63, 0.22, 0.09)
        self.w_torso = _smoothstep(0.50, 0.58, v) * (1.0 - _smoothstep(0.80, 0.92, v))

        # 7. Left & right arms/sleeves + shoulder pivots (tightened above skirt hem to prevent pinch)
        self.w_arm_l = _gauss2d(u, v, -0.28, 0.645, 0.105, 0.062) * (1.0 - _smoothstep(0.69, 0.75, v)) * _smoothstep(0.55, 0.60, v)
        self.w_arm_r = _gauss2d(u, v, 0.25, 0.645, 0.105, 0.062) * (1.0 - _smoothstep(0.69, 0.75, v)) * _smoothstep(0.55, 0.60, v)
        self.sh_lx = self.med_x - 0.15 * self.body_w
        self.sh_ly = self.top_y + 0.58 * self.body_h
        self.sh_rx = self.med_x + 0.13 * self.body_w
        self.sh_ry = self.top_y + 0.59 * self.body_h
        self.rx_shl = xx - self.sh_lx
        self.ry_shl = yy - self.sh_ly
        self.rx_shr = xx - self.sh_rx
        self.ry_shr = yy - self.sh_ry

        # 8. Pleated skirt hem (v=0.68..0.86)
        self.w_skirt = _smoothstep(0.64, 0.75, v) * (1.0 - _smoothstep(0.84, 0.92, v)) * (1.0 - _smoothstep(0.32, 0.44, np.abs(u)))

        # 9. Cat tail (lower right by default, or lower left if mirrored)
        self.w_tail_r = _smoothstep(0.14, 0.30, u) * _smoothstep(0.76, 0.84, v) * (1.0 - _smoothstep(0.95, 1.03, v))
        self.w_tail_l = _smoothstep(0.14, 0.30, -u) * _smoothstep(0.76, 0.84, v) * (1.0 - _smoothstep(0.95, 1.03, v))
        self.tail_u_r = np.clip((u - 0.12) / 0.36, 0.0, 1.0)
        self.tail_u_l = np.clip((-u - 0.12) / 0.36, 0.0, 1.0)

    def deform(self, p: DeformParams) -> Image.Image:
        """Render a single smoothly deformed padded RGBA image via premultiplied cv2.remap."""
        s = self.scale
        dx = np.zeros((self.ph, self.pw), dtype=np.float32)
        dy = np.zeros((self.ph, self.pw), dtype=np.float32)

        # 1. Head 2.5D shift + smooth rotation around neck pivot
        if abs(p.head_dx) > 1e-4 or abs(p.head_dy) > 1e-4 or abs(p.head_rot_deg) > 1e-4:
            if abs(p.head_rot_deg) > 1e-4:
                rad = math.radians(p.head_rot_deg)
                cos_r = math.cos(rad)
                sin_r = math.sin(rad)
                # Forward rotation displacement of pixels around neck
                rot_dx = (cos_r - 1.0) * self.rx_neck - sin_r * self.ry_neck
                rot_dy = sin_r * self.rx_neck + (cos_r - 1.0) * self.ry_neck
                dx += self.w_head * (p.head_dx * s + rot_dx)
                dy += self.w_head * (p.head_dy * s + rot_dy)
            else:
                dx += self.w_head * (p.head_dx * s)
                dy += self.w_head * (p.head_dy * s)

        # 2. Ahoge bounce & spring sway
        if abs(p.ahoge_sway) > 1e-4 or abs(p.ahoge_bob) > 1e-4:
            dx += self.w_ahoge * (p.ahoge_sway * s)
            dy += self.w_ahoge * (p.ahoge_bob * s)

        # 3. Cat ears perk / independent twitch / flare
        if abs(p.ear_l_bob) > 1e-4 or abs(p.ear_spread) > 1e-4:
            dx += self.w_ear_l * ((-p.ear_spread - 0.35 * p.ear_l_bob) * s)
            dy += self.w_ear_l * (p.ear_l_bob * s)
        if abs(p.ear_r_bob) > 1e-4 or abs(p.ear_spread) > 1e-4:
            dx += self.w_ear_r * ((p.ear_spread + 0.35 * p.ear_r_bob) * s)
            dy += self.w_ear_r * (p.ear_r_bob * s)

        # 4. Long wavy hair traveling wave + lift
        if abs(p.hair_sway) > 1e-4 or abs(p.hair_lift) > 1e-4:
            # Traveling wave down the hair length so tips lag naturally behind roots
            wave = np.sin(p.hair_phase - self.hair_v_norm * 2.4)
            dx += self.w_hair * (p.hair_sway * s * (0.45 + 0.55 * wave))
            # Hair billows outward slightly as it lifts
            dy += self.w_hair * (p.hair_lift * s)
            if abs(p.hair_lift) > 1e-4:
                dx += self.w_hair * np.sign(self.u) * (-p.hair_lift * 0.45 * s)

        # 5. Torso sway & chest breath expansion
        if abs(p.torso_sway) > 1e-4:
            dx += self.w_torso * (p.torso_sway * s)
        if abs(p.chest_expand) > 1e-4:
            dx += self.w_chest * (self.u * 4.0 * p.chest_expand * s)
            dy += self.w_chest * (-0.55 * p.chest_expand * s)

        # 6. Arms/sleeves swing + shoulder-pivot rotation
        if abs(p.arm_l_dy) > 1e-4 or abs(p.arm_sway) > 1e-4:
            dy += self.w_arm_l * (p.arm_l_dy * s)
            dx += self.w_arm_l * (p.arm_sway * s)
        if abs(p.arm_r_dy) > 1e-4 or abs(p.arm_sway) > 1e-4:
            dy += self.w_arm_r * (p.arm_r_dy * s)
            dx += self.w_arm_r * (p.arm_sway * s)
        if abs(p.arm_l_rot_deg) > 1e-4:
            rad = math.radians(p.arm_l_rot_deg)
            cr, sr = math.cos(rad), math.sin(rad)
            dx += self.w_arm_l * ((cr - 1.0) * self.rx_shl - sr * self.ry_shl)
            dy += self.w_arm_l * (sr * self.rx_shl + (cr - 1.0) * self.ry_shl)
        if abs(p.arm_r_rot_deg) > 1e-4:
            rad = math.radians(p.arm_r_rot_deg)
            cr, sr = math.cos(rad), math.sin(rad)
            dx += self.w_arm_r * ((cr - 1.0) * self.rx_shr - sr * self.ry_shr)
            dy += self.w_arm_r * (sr * self.rx_shr + (cr - 1.0) * self.ry_shr)

        # 7. Skirt hem sway & flare
        if abs(p.skirt_sway) > 1e-4 or abs(p.skirt_flare) > 1e-4:
            dx += self.w_skirt * (p.skirt_sway * s + self.u * 3.5 * p.skirt_flare * s)
            dy += self.w_skirt * (-0.35 * abs(p.skirt_flare) * s)

        # 8. Cat tail S-wave wag
        if abs(p.tail_wag_y) > 1e-4 or abs(p.tail_wag_x) > 1e-4:
            w_tail = self.w_tail_l if p.mirrored else self.w_tail_r
            tu = self.tail_u_l if p.mirrored else self.tail_u_r
            twave = np.sin(p.tail_phase - tu * 2.6)
            dy += w_tail * (p.tail_wag_y * s * (0.35 + 0.65 * twave))
            sign_x = -1.0 if p.mirrored else 1.0
            dx += w_tail * (sign_x * p.tail_wag_x * s * (0.4 + 0.6 * np.cos(p.tail_phase - tu * 2.0)))

        # Inverse mapping for cv2.remap: dest(x,y) samples from src(x - dx, y - dy)
        map_x = (self.grid_x - dx).astype(np.float32)
        map_y = (self.grid_y - dy).astype(np.float32)
        warped = cv2.remap(
            self.premul,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )
        return Image.fromarray(_from_premul(warped), mode="RGBA")

    def deform_custom_premul(self, premul: np.ndarray, p: DeformParams) -> np.ndarray:
        """Apply this rig's anatomical deformation field to any aligned premultiplied RGBA canvas."""
        s = self.scale
        dx = np.zeros((self.ph, self.pw), dtype=np.float32)
        dy = np.zeros((self.ph, self.pw), dtype=np.float32)

        if abs(p.head_dx) > 1e-4 or abs(p.head_dy) > 1e-4 or abs(p.head_rot_deg) > 1e-4:
            if abs(p.head_rot_deg) > 1e-4:
                rad = math.radians(p.head_rot_deg)
                cr, sr = math.cos(rad), math.sin(rad)
                rot_dx = (cr - 1.0) * self.rx_neck - sr * self.ry_neck
                rot_dy = sr * self.rx_neck + (cr - 1.0) * self.ry_neck
                dx += self.w_head * (p.head_dx * s + rot_dx)
                dy += self.w_head * (p.head_dy * s + rot_dy)
            else:
                dx += self.w_head * (p.head_dx * s)
                dy += self.w_head * (p.head_dy * s)

        if abs(p.ahoge_sway) > 1e-4 or abs(p.ahoge_bob) > 1e-4:
            dx += self.w_ahoge * (p.ahoge_sway * s)
            dy += self.w_ahoge * (p.ahoge_bob * s)

        if abs(p.ear_l_bob) > 1e-4 or abs(p.ear_spread) > 1e-4:
            dx += self.w_ear_l * ((-p.ear_spread - 0.35 * p.ear_l_bob) * s)
            dy += self.w_ear_l * (p.ear_l_bob * s)
        if abs(p.ear_r_bob) > 1e-4 or abs(p.ear_spread) > 1e-4:
            dx += self.w_ear_r * ((p.ear_spread + 0.35 * p.ear_r_bob) * s)
            dy += self.w_ear_r * (p.ear_r_bob * s)

        if abs(p.hair_sway) > 1e-4 or abs(p.hair_lift) > 1e-4:
            wave = np.sin(p.hair_phase - self.hair_v_norm * 2.4)
            dx += self.w_hair * (p.hair_sway * s * (0.45 + 0.55 * wave))
            dy += self.w_hair * (p.hair_lift * s)
            if abs(p.hair_lift) > 1e-4:
                dx += self.w_hair * np.sign(self.u) * (-p.hair_lift * 0.45 * s)

        if abs(p.torso_sway) > 1e-4:
            dx += self.w_torso * (p.torso_sway * s)
        if abs(p.chest_expand) > 1e-4:
            dx += self.w_chest * (self.u * 4.0 * p.chest_expand * s)
            dy += self.w_chest * (-0.55 * p.chest_expand * s)

        if abs(p.arm_l_dy) > 1e-4 or abs(p.arm_sway) > 1e-4:
            dy += self.w_arm_l * (p.arm_l_dy * s)
            dx += self.w_arm_l * (p.arm_sway * s)
        if abs(p.arm_r_dy) > 1e-4 or abs(p.arm_sway) > 1e-4:
            dy += self.w_arm_r * (p.arm_r_dy * s)
            dx += self.w_arm_r * (p.arm_sway * s)
        if abs(p.arm_l_rot_deg) > 1e-4:
            rad = math.radians(p.arm_l_rot_deg)
            cr, sr = math.cos(rad), math.sin(rad)
            dx += self.w_arm_l * ((cr - 1.0) * self.rx_shl - sr * self.ry_shl)
            dy += self.w_arm_l * (sr * self.rx_shl + (cr - 1.0) * self.ry_shl)
        if abs(p.arm_r_rot_deg) > 1e-4:
            rad = math.radians(p.arm_r_rot_deg)
            cr, sr = math.cos(rad), math.sin(rad)
            dx += self.w_arm_r * ((cr - 1.0) * self.rx_shr - sr * self.ry_shr)
            dy += self.w_arm_r * (sr * self.rx_shr + (cr - 1.0) * self.ry_shr)

        if abs(p.skirt_sway) > 1e-4 or abs(p.skirt_flare) > 1e-4:
            dx += self.w_skirt * (p.skirt_sway * s + self.u * 3.5 * p.skirt_flare * s)
            dy += self.w_skirt * (-0.35 * abs(p.skirt_flare) * s)

        if abs(p.tail_wag_y) > 1e-4 or abs(p.tail_wag_x) > 1e-4:
            w_tail = self.w_tail_l if p.mirrored else self.w_tail_r
            tu = self.tail_u_l if p.mirrored else self.tail_u_r
            twave = np.sin(p.tail_phase - tu * 2.6)
            dy += w_tail * (p.tail_wag_y * s * (0.35 + 0.65 * twave))
            sign_x = -1.0 if p.mirrored else 1.0
            dx += w_tail * (sign_x * p.tail_wag_x * s * (0.4 + 0.6 * np.cos(p.tail_phase - tu * 2.0)))

        map_x = (self.grid_x - dx).astype(np.float32)
        map_y = (self.grid_y - dy).astype(np.float32)
        return cv2.remap(
            premul,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )


def make_canvas_rig(
    canvas_w: int,
    canvas_h: int,
    center_x: float,
    feet_y: float,
    stand_h: float,
    body_w: float = 210.0,
) -> RiggedSpriteCache:
    """Create a RiggedSpriteCache aligned directly in full canvas coordinates (W x H)."""
    dummy = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    rig = RiggedSpriteCache(dummy, center_x, feet_y - stand_h, feet_y, pad=0)
    rig.body_w = body_w
    rig.u = (rig.grid_x - rig.med_x) / rig.body_w
    # Recompute u-dependent smooth masks for exact walk/turn canvas proportions
    face_core = _gauss2d(rig.u, rig.v, 0.0, 0.40, 0.24, 0.16)
    rig.not_face = np.clip(1.0 - face_core * 1.25, 0.0, 1.0)
    rig.w_ahoge = _gauss2d(rig.u, rig.v, 0.0, 0.055, 0.14, 0.065) * (1.0 - _smoothstep(0.11, 0.17, rig.v))
    rig.w_ear_l = _gauss2d(rig.u, rig.v, -0.27, 0.13, 0.13, 0.095) * (1.0 - _smoothstep(0.21, 0.28, rig.v))
    rig.w_ear_r = _gauss2d(rig.u, rig.v, 0.27, 0.13, 0.13, 0.095) * (1.0 - _smoothstep(0.21, 0.28, rig.v))
    outer_x = _smoothstep(0.16, 0.33, np.abs(rig.u))
    hair_v = _smoothstep(0.24, 0.42, rig.v) * (1.0 - _smoothstep(0.76, 0.90, rig.v))
    hair_len = _smoothstep(0.26, 0.78, rig.v)
    rig.w_hair = outer_x * hair_v * (0.35 + 0.65 * hair_len) * rig.not_face
    rig.w_chest = _gauss2d(rig.u, rig.v, 0.0, 0.63, 0.22, 0.09)
    rig.w_arm_l = _gauss2d(rig.u, rig.v, -0.29, 0.645, 0.105, 0.062) * (1.0 - _smoothstep(0.69, 0.75, rig.v)) * _smoothstep(0.55, 0.60, rig.v)
    rig.w_arm_r = _gauss2d(rig.u, rig.v, 0.25, 0.645, 0.105, 0.062) * (1.0 - _smoothstep(0.69, 0.75, rig.v)) * _smoothstep(0.55, 0.60, rig.v)
    rig.sh_lx = rig.med_x - 0.15 * rig.body_w
    rig.sh_ly = rig.top_y + 0.58 * rig.body_h
    rig.sh_rx = rig.med_x + 0.12 * rig.body_w
    rig.sh_ry = rig.top_y + 0.59 * rig.body_h
    rig.rx_shl = rig.grid_x - rig.sh_lx
    rig.ry_shl = rig.grid_y - rig.sh_ly
    rig.rx_shr = rig.grid_x - rig.sh_rx
    rig.ry_shr = rig.grid_y - rig.sh_ry
    rig.w_skirt = _smoothstep(0.64, 0.75, rig.v) * (1.0 - _smoothstep(0.84, 0.92, rig.v)) * (1.0 - _smoothstep(0.32, 0.45, np.abs(rig.u)))
    rig.w_tail_r = _smoothstep(0.14, 0.30, rig.u) * _smoothstep(0.76, 0.84, rig.v) * (1.0 - _smoothstep(0.95, 1.03, rig.v))
    rig.w_tail_l = _smoothstep(0.14, 0.30, -rig.u) * _smoothstep(0.76, 0.84, rig.v) * (1.0 - _smoothstep(0.95, 1.03, rig.v))
    rig.tail_u_r = np.clip((rig.u - 0.12) / 0.36, 0.0, 1.0)
    rig.tail_u_l = np.clip((-rig.u - 0.12) / 0.36, 0.0, 1.0)
    return rig


def deform_and_transform_canvas(
    img: Image.Image,
    canvas_rig: RiggedSpriteCache,
    deform: DeformParams,
    center_x: float,
    feet_y: float,
    dx: float = 0.0,
    dy: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rot_deg: float = 0.0,
) -> Image.Image:
    """Apply Live2D multi-zone deformation + sub-pixel affine transform to a canvas-space RGBA image."""
    premul = _to_premul(np.array(img.convert("RGBA"), dtype=np.uint8))
    deformed = canvas_rig.deform_custom_premul(premul, deform)
    rad = math.radians(rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    a00, a01 = c * sx, -s * sy
    a10, a11 = s * sx, c * sy
    tx = (center_x + dx) - (a00 * center_x + a01 * feet_y)
    ty = (feet_y + dy) - (a10 * center_x + a11 * feet_y)
    M = np.array([[a00, a01, tx], [a10, a11, ty]], dtype=np.float32)
    warped = cv2.warpAffine(
        deformed,
        M,
        (canvas_rig.pw, canvas_rig.ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    return Image.fromarray(_from_premul(warped), mode="RGBA")


def _rgba_to_flow_gray(rgba: np.ndarray) -> np.ndarray:
    """Composite RGBA onto neutral mid-gray (128) for clean silhouette + interior optical flow."""
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    comp = rgb * a + 128.0 * (1.0 - a)
    gray = (0.299 * comp[:, :, 0] + 0.587 * comp[:, :, 1] + 0.114 * comp[:, :, 2]).astype(np.uint8)
    return gray


class OpticalFlowPair:
    """Precomputed bidirectional OpenCV DIS optical flow between two aligned RGBA frames."""

    def __init__(self, img_a: Image.Image, img_b: Image.Image, max_disp: float = 48.0):
        arr_a = np.array(img_a.convert("RGBA"), dtype=np.uint8)
        arr_b = np.array(img_b.convert("RGBA"), dtype=np.uint8)
        assert arr_a.shape == arr_b.shape, f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}"
        self.h, self.w, _ = arr_a.shape
        self.premul_a = _to_premul(arr_a)
        self.premul_b = _to_premul(arr_b)

        # Compute flow on tight foreground ROI for speed + accuracy
        union = (arr_a[:, :, 3] > 8) | (arr_b[:, :, 3] > 8)
        ys, xs = np.where(union)
        if len(xs) == 0:
            self.empty = True
            return
        self.empty = False
        pad = 36
        self.x1 = max(0, int(xs.min()) - pad)
        self.y1 = max(0, int(ys.min()) - pad)
        self.x2 = min(self.w, int(xs.max()) + pad + 1)
        self.y2 = min(self.h, int(ys.max()) + pad + 1)
        self.rw = self.x2 - self.x1
        self.rh = self.y2 - self.y1

        self.roi_a = self.premul_a[self.y1 : self.y2, self.x1 : self.x2]
        self.roi_b = self.premul_b[self.y1 : self.y2, self.x1 : self.x2]

        ga = _rgba_to_flow_gray(arr_a[self.y1 : self.y2, self.x1 : self.x2])
        gb = _rgba_to_flow_gray(arr_b[self.y1 : self.y2, self.x1 : self.x2])

        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(1)
        dis.setGradientDescentIterations(20)
        dis.setVariationalRefinementIterations(5)

        f_ab = dis.calc(ga, gb, None).astype(np.float32)
        f_ba = dis.calc(gb, ga, None).astype(np.float32)

        # Smooth + clamp displacement vectors to prevent occlusion tearing
        f_ab = cv2.GaussianBlur(f_ab, (5, 5), 1.2)
        f_ba = cv2.GaussianBlur(f_ba, (5, 5), 1.2)
        self.f_ab = np.clip(f_ab, -max_disp, max_disp)
        self.f_ba = np.clip(f_ba, -max_disp, max_disp)

        yy, xx = np.mgrid[0 : self.rh, 0 : self.rw].astype(np.float32)
        self.grid_x = xx
        self.grid_y = yy

    def interpolate(self, t: float) -> Image.Image:
        """Synthesize intermediate RGBA image at continuous fraction t in [0, 1]."""
        t = max(0.0, min(1.0, float(t)))
        if self.empty or t <= 0.004:
            return Image.fromarray(_from_premul(self.premul_a), mode="RGBA")
        if t >= 0.996:
            return Image.fromarray(_from_premul(self.premul_b), mode="RGBA")

        # 1-step midpoint flow refinement reduces ghosting on fast limbs/turning silhouettes:
        # Estimate flow at midpoint x by sampling f_ab along -t*f_ab and -f_ba along +(1-t)*(-f_ba)
        mx_a0 = self.grid_x - t * self.f_ab[:, :, 0]
        my_a0 = self.grid_y - t * self.f_ab[:, :, 1]
        fx_a = cv2.remap(self.f_ab[:, :, 0], mx_a0, my_a0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fy_a = cv2.remap(self.f_ab[:, :, 1], mx_a0, my_a0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        mx_b0 = self.grid_x - (1.0 - t) * self.f_ba[:, :, 0]
        my_b0 = self.grid_y - (1.0 - t) * self.f_ba[:, :, 1]
        fx_b = cv2.remap(self.f_ba[:, :, 0], mx_b0, my_b0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fy_b = cv2.remap(self.f_ba[:, :, 1], mx_b0, my_b0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Symmetrized forward motion vector at time t:
        # flow_a_to_b ≈ 0.5 * (f_ab - f_ba) weighted by proximity
        vx = (1.0 - t) * fx_a + t * (-fx_b)
        vy = (1.0 - t) * fy_a + t * (-fy_b)

        # Backward-warp A forward by t, and B backward by (1 - t)
        map_ax = (self.grid_x - t * vx).astype(np.float32)
        map_ay = (self.grid_y - t * vy).astype(np.float32)
        map_bx = (self.grid_x + (1.0 - t) * vx).astype(np.float32)
        map_by = (self.grid_y + (1.0 - t) * vy).astype(np.float32)

        wa = cv2.remap(
            self.roi_a,
            map_ax,
            map_ay,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )
        wb = cv2.remap(
            self.roi_b,
            map_bx,
            map_by,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )

        # Crisper S-curve pixel handoff minimizes double-vision on emerging/occluded features
        # while flow positions still advance strictly linearly with t!
        u_mix = t * t * (3.0 - 2.0 * t)
        blended_roi = wa * (1.0 - u_mix) + wb * u_mix
        out_premul = np.zeros_like(self.premul_a)
        out_premul[self.y1 : self.y2, self.x1 : self.x2] = blended_roi
        return Image.fromarray(_from_premul(out_premul), mode="RGBA")


def build_flow_sequence(frames: list[Image.Image], closed_loop: bool = False, max_disp: float = 48.0) -> list[OpticalFlowPair]:
    """Precompute OpticalFlowPair for every consecutive frame pair in a sprite sequence."""
    pairs: list[OpticalFlowPair] = []
    n = len(frames)
    count = n if closed_loop else max(0, n - 1)
    for i in range(count):
        j = (i + 1) % n
        pairs.append(OpticalFlowPair(frames[i], frames[j], max_disp=max_disp))
    return pairs


def sample_flow_sequence(
    frames: list[Image.Image],
    pairs: list[OpticalFlowPair],
    pos: float,
    closed_loop: bool = False,
) -> Image.Image:
    """Sample a sequence at continuous index pos (linear velocity, NO per-frame ease stutter!)."""
    n = len(frames)
    if n == 1:
        return frames[0].copy()
    if closed_loop:
        pos = pos % float(n)
        idx = int(math.floor(pos)) % n
        frac = pos - math.floor(pos)
        return pairs[idx].interpolate(frac)
    pos = max(0.0, min(float(n - 1), pos))
    idx = min(n - 2, int(math.floor(pos)))
    frac = pos - idx
    return pairs[idx].interpolate(frac)


def render_deformed_sprite_layer(
    rig: RiggedSpriteCache,
    deform: DeformParams,
    canvas_w: int,
    canvas_h: int,
    center_x: float,
    feet_y: float,
    stand_h: float,
    dx: float = 0.0,
    dy: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    rot_deg: float = 0.0,
    pivot: str = "feet",
) -> Image.Image:
    """Apply Live2D multi-zone deformation, then place on full canvas with sub-pixel affine warp."""
    deformed = rig.deform(deform)
    arr = _to_premul(np.array(deformed, dtype=np.uint8))

    anchor_x = rig.med_x
    anchor_y = rig.bottom_y if pivot == "feet" else (rig.top_y + 24.0 * rig.scale)
    target_x = center_x + dx
    target_y = (feet_y + dy) if pivot == "feet" else (feet_y - stand_h + 24.0 + dy)

    # Single combined sub-pixel 2x3 affine matrix: translate(-anchor) -> scale -> rotate -> translate(target)
    # Using cv2.warpAffine instead of PIL integer paste eliminates 1px quantization jitter at 60fps!
    rad = math.radians(rot_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    a00 = c * sx
    a01 = -s * sy
    a10 = s * sx
    a11 = c * sy
    tx = target_x - (a00 * anchor_x + a01 * anchor_y)
    ty = target_y - (a10 * anchor_x + a11 * anchor_y)
    M = np.array([[a00, a01, tx], [a10, a11, ty]], dtype=np.float32)

    warped = cv2.warpAffine(
        arr,
        M,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    return Image.fromarray(_from_premul(warped), mode="RGBA")


def warp_rgba_affine(
    img: Image.Image,
    canvas_w: int,
    canvas_h: int,
    anchor_x: float,
    anchor_y: float,
    target_x: float,
    target_y: float,
    sx: float = 1.0,
    sy: float = 1.0,
    rot_deg: float = 0.0,
) -> Image.Image:
    """Sub-pixel premultiplied affine placement (zero 1px jitter on 60fps animations)."""
    arr = _to_premul(np.array(img.convert("RGBA"), dtype=np.uint8))
    rad = math.radians(rot_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    a00 = c * sx
    a01 = -s * sy
    a10 = s * sx
    a11 = c * sy
    tx = target_x - (a00 * anchor_x + a01 * anchor_y)
    ty = target_y - (a10 * anchor_x + a11 * anchor_y)
    M = np.array([[a00, a01, tx], [a10, a11, ty]], dtype=np.float32)
    warped = cv2.warpAffine(
        arr,
        M,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    return Image.fromarray(_from_premul(warped), mode="RGBA")
