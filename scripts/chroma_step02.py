"""Step 02A: Automatic HSV green-screen matting -> transparent WebM in step02/.

默认优先读取 step01/*.mp4（如有去水印产物），否则直接读取 video/*.mp4（无水印源视频直出）。
相比 ffmpeg chromakey，HSV 色相区间 [70°, 170°] 只抠纯绿背景，对紫蓝发/白衣/异色瞳极度安全。

用法:
  python scripts/chroma_step02.py
  python scripts/chroma_step02.py --src video
  python scripts/chroma_step02.py --force
"""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _common import STEP01_DIR, STEP02_DIR, VIDEO_DIR, get_ffmpeg, is_fresh_video

PARALLEL = 4
WORK_W, WORK_H, FPS = 1280, 720, 24

# HSV 绿幕判定参数（针对 #00FF00 绿幕）
GREEN_HUE_MIN = 70.0
GREEN_HUE_MAX = 170.0
SAT_MIN = 0.15
VAL_MIN = 0.15
HUE_FEATHER = 6.0

SAMPLE_W, SAMPLE_H = 320, 180
SAMPLE_FRAMES = 10
QUANTIZE = 8


def _rgb_to_hsv_scalar(r: int, g: int, b: int) -> tuple[float, float, float]:
    rn, gn, bn = r / 255.0, g / 255.0, b / 255.0
    mx = max(rn, gn, bn)
    mn = min(rn, gn, bn)
    delta = mx - mn
    if delta == 0:
        return 0.0, 0.0, mx
    if mx == rn:
        hue = 60.0 * (((gn - bn) / delta) % 6.0)
    elif mx == gn:
        hue = 60.0 * (((bn - rn) / delta) + 2.0)
    else:
        hue = 60.0 * (((rn - gn) / delta) + 4.0)
    sat = delta / mx if mx else 0.0
    return hue, sat, mx


def sample_background_color(video: Path) -> str:
    ffmpeg = get_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-an",
        "-vf",
        f"fps=1,scale={SAMPLE_W}:{SAMPLE_H}",
        "-frames:v",
        str(SAMPLE_FRAMES),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_size = SAMPLE_W * SAMPLE_H * 3
    margin_x, margin_y = SAMPLE_W // 10, SAMPLE_H // 10
    counter: Counter = Counter()

    for offset in range(0, len(res.stdout) - frame_size + 1, frame_size):
        frame = res.stdout[offset : offset + frame_size]
        for y in range(SAMPLE_H):
            for x in range(SAMPLE_W):
                if margin_x <= x < SAMPLE_W - margin_x and margin_y <= y < SAMPLE_H - margin_y:
                    continue
                idx = (y * SAMPLE_W + x) * 3
                r, g, b = frame[idx], frame[idx + 1], frame[idx + 2]
                hue, sat, val = _rgb_to_hsv_scalar(r, g, b)
                if GREEN_HUE_MIN <= hue <= GREEN_HUE_MAX and sat >= SAT_MIN and val >= VAL_MIN:
                    counter[(r // QUANTIZE * QUANTIZE, g // QUANTIZE * QUANTIZE, b // QUANTIZE * QUANTIZE)] += 1

    if not counter:
        raise RuntimeError(f"画面边缘未检测到绿幕像素: {video.name}")
    (r, g, b), _ = counter.most_common(1)[0]
    return f"#{r:02X}{g:02X}{b:02X}"


def _read_exact(stream, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return buf


def _rgb_to_yuv(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = frame[..., 0].astype(np.float32)
    g = frame[..., 1].astype(np.float32)
    b = frame[..., 2].astype(np.float32)
    y = np.clip(16 + 0.257 * r + 0.504 * g + 0.098 * b, 16, 235).astype(np.uint8)
    u = np.clip(128 - 0.148 * r - 0.291 * g + 0.439 * b, 16, 240)
    v = np.clip(128 + 0.439 * r - 0.368 * g - 0.071 * b, 16, 240)
    u = u.reshape(WORK_H // 2, 2, WORK_W // 2, 2).mean(axis=(1, 3)).astype(np.uint8)
    v = v.reshape(WORK_H // 2, 2, WORK_W // 2, 2).mean(axis=(1, 3)).astype(np.uint8)
    return y, u, v


def _rgb_to_hsv(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = frame[..., 0].astype(np.float32) / 255.0
    g = frame[..., 1].astype(np.float32) / 255.0
    b = frame[..., 2].astype(np.float32) / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn
    nz = delta > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        hr = 60.0 * (((g - b) / np.where(nz, delta, 1)) % 6.0)
        hg = 60.0 * (((b - r) / np.where(nz, delta, 1)) + 2.0)
        hb = 60.0 * (((r - g) / np.where(nz, delta, 1)) + 4.0)
    hue = np.where((mx == r) & nz, hr, np.where((mx == g) & nz, hg, np.where((mx == b) & nz, hb, 0.0)))
    sat = np.where(mx > 0, delta / np.maximum(mx, 1e-6), 0.0)
    return hue, sat, mx


def convert_video(src: Path, dst: Path) -> None:
    ffmpeg = get_ffmpeg()
    # 解码阶段统一缩放到 1280x720@24fps，兼容任意分辨率/帧率的 AI 源视频
    p1 = subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            f"fps={FPS},scale={WORK_W}:{WORK_H}:force_original_aspect_ratio=decrease,pad={WORK_W}:{WORK_H}:(ow-iw)/2:(oh-ih)/2:color=#00FF00",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
    p2 = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuva420p",
            "-s",
            f"{WORK_W}x{WORK_H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-crf",
            "30",
            "-b:v",
            "0",
            "-auto-alt-ref",
            "0",
            "-deadline",
            "good",
            "-cpu-used",
            "4",
            "-an",
            str(dst),
        ],
        stdin=subprocess.PIPE,
    )

    assert p1.stdout is not None and p2.stdin is not None
    frame_size = WORK_W * WORK_H * 3
    lo = GREEN_HUE_MIN - HUE_FEATHER
    hi = GREEN_HUE_MAX + HUE_FEATHER

    while True:
        buf = _read_exact(p1.stdout, frame_size)
        if len(buf) < frame_size:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(WORK_H, WORK_W, 3)
        hue, sat, val = _rgb_to_hsv(frame)
        in_hue = np.clip((hue - lo) / HUE_FEATHER, 0, 1) * np.clip((hi - hue) / HUE_FEATHER, 0, 1)
        bg_mask = (sat >= SAT_MIN) & (val >= VAL_MIN) & (hue >= lo) & (hue <= hi)
        alpha = np.where(bg_mask, (1.0 - in_hue) * 255, 255).astype(np.uint8)
        y, u, v = _rgb_to_yuv(frame)
        p2.stdin.write(y.tobytes() + u.tobytes() + v.tobytes() + alpha.tobytes())

    p1.stdout.close()
    p2.stdin.close()
    rc = p1.wait() + p2.wait()
    if rc != 0:
        raise RuntimeError(f"抠像转码失败 rc={rc}: {src.name}")


def _process_one(args: tuple[Path, bool]) -> tuple[str, str]:
    video, force = args
    dst = STEP02_DIR / (video.stem + ".webm")
    if not force and is_fresh_video(dst, video, min_size=50_000):
        return video.name, "SKIP"
    color = sample_background_color(video)
    convert_video(video, dst)
    return video.name, f"OK (bg={color})"


def main() -> int:
    parser = argparse.ArgumentParser(description="HSV green-screen matting -> step02/*.webm")
    parser.add_argument("--src", choices=["auto", "step01", "video"], default="auto", help="输入目录（默认优先 step01，空则读 video）")
    parser.add_argument("--force", action="store_true", help="忽略缓存强制重跑")
    args = parser.parse_args()

    # 先验证 ffmpeg 可用
    get_ffmpeg()
    STEP02_DIR.mkdir(parents=True, exist_ok=True)

    if args.src == "step01":
        src_dir = STEP01_DIR
    elif args.src == "video":
        src_dir = VIDEO_DIR
    else:
        src_dir = STEP01_DIR if any(STEP01_DIR.glob("*.mp4")) else VIDEO_DIR

    videos = sorted(src_dir.glob("*.mp4"))
    if not videos:
        print(f"未在 {src_dir} 找到 .mp4 文件。请先把 16:9 绿幕源视频放入 {VIDEO_DIR}。")
        return 1

    print(f"输入目录: {src_dir} ({len(videos)} 个视频)")
    with ProcessPoolExecutor(max_workers=PARALLEL) as ex:
        for idx, (name, status) in enumerate(ex.map(_process_one, [(v, args.force) for v in videos]), start=1):
            print(f"[{idx}/{len(videos)}] {name} -> {status}", flush=True)

    print(f"完成 -> {STEP02_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
