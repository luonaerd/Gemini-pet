"""Step 03: Normalize character standing height & horizontal center across step02/*.webm -> step03/*.webm.

整帧等比缩放并平移到 2160x1215（16:9）透明母版画布：
- 站立高度统一到 900px（按首尾站立帧平均高度计算缩放比）
- 水平中心采用首尾站立帧非透明像素 x 中位数（防止单侧手臂/猫尾拉偏居中）
- 脚底对齐 y = 1115（距底 100px）
- 动态探测每个源视频分辨率，兼容 1280x720 / 1920x1080 等任意 16:9 源。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _common import STEP02_DIR, STEP03_DIR, get_ffmpeg, is_fresh_video, probe_video

PARALLEL = 4
CANVAS_W = 2160
CANVAS_H = 1215
TARGET_HEIGHT = 900
FEET_Y = CANVAS_H - 100  # 1115
FPS = 24
HEAD_FRAMES = 5
TAIL_SEEK = -0.2

_BBOX_RE = re.compile(r"x1:(\d+) x2:(\d+) y1:(\d+) y2:(\d+)")


def scan_bbox(video: Path) -> list[tuple[int, int, int, int]]:
    ffmpeg = get_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "info", "-c:v", "libvpx-vp9", "-i", str(video), "-vf", "alphaextract,bbox", "-f", "null", "-"]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip())
    return [tuple(int(g) for g in m.groups()) for m in _BBOX_RE.finditer(res.stderr)]


def read_alpha_frames(video: Path, width: int, height: int, seek: float | None = None, frames: int | None = None) -> list[np.ndarray]:
    ffmpeg = get_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-c:v", "libvpx-vp9"]
    if seek is not None:
        cmd += ["-sseof", str(seek)]
    cmd += ["-i", str(video)]
    if frames is not None:
        cmd += ["-frames:v", str(frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgba", "-"]

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert p.stdout is not None
    frame_size = width * height * 4
    out: list[np.ndarray] = []
    while True:
        buf = b""
        while len(buf) < frame_size:
            chunk = p.stdout.read(frame_size - len(buf))
            if not chunk:
                break
            buf += chunk
        if len(buf) < frame_size:
            break
        out.append(np.frombuffer(buf, np.uint8).reshape(height, width, 4)[..., 3])
    p.stdout.close()
    p.wait()
    return out


def measure_standing(video: Path, width: int, height: int) -> dict:
    alphas = read_alpha_frames(video, width, height, frames=HEAD_FRAMES) + read_alpha_frames(video, width, height, seek=TAIL_SEEK, frames=HEAD_FRAMES)
    med_xs, heights, max_ys = [], [], []
    for a in alphas:
        ys, xs = np.where(a > 10)
        if len(xs) == 0:
            continue
        med_xs.append(float(np.median(xs)))
        heights.append(int(ys.max() - ys.min() + 1))
        max_ys.append(int(ys.max()))
    if not med_xs:
        raise RuntimeError(f"未检测到不透明前景像素: {video.name}")
    return {
        "height": sum(heights) / len(heights),
        "max_y": sum(max_ys) / len(max_ys),
        "center_x": sum(med_xs) / len(med_xs),
    }


def measure_content_union(video: Path) -> tuple[int, int, int, int]:
    boxes = scan_bbox(video)
    if not boxes:
        raise RuntimeError(f"未扫描到前景边界: {video.name}")
    return (
        min(b[0] for b in boxes),
        min(b[2] for b in boxes),
        max(b[1] for b in boxes),
        max(b[3] for b in boxes),
    )


def build_filter(src_w: int, src_h: int, scale: float, standing: dict) -> str:
    scaled_w = max(2, int(src_w * scale) // 2 * 2)
    scaled_h = max(2, int(src_h * scale) // 2 * 2)
    overlay_x = CANVAS_W / 2 - standing["center_x"] * scale
    overlay_y = FEET_Y - standing["max_y"] * scale
    return (
        f"color=c=black@0:s={CANVAS_W}x{CANVAS_H}:r={FPS}[bg];"
        f"[0:v]scale={scaled_w}:{scaled_h}[sc];"
        f"[bg][sc]overlay={overlay_x:.1f}:{overlay_y:.1f}:shortest=1,format=yuva420p[v]"
    )


def convert_video(src: Path, dst: Path, filter_complex: str) -> None:
    ffmpeg = get_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-c:v",
        "libvpx-vp9",
        "-i",
        str(src),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-c:v",
        "libvpx-vp9",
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
    ]
    res = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip())


def _process_one(args: tuple[Path, bool]) -> tuple[dict, bool]:
    video, force = args
    dst = STEP03_DIR / (video.stem + ".webm")
    skip = (not force) and is_fresh_video(dst, video, min_size=50_000)
    info = probe_video(video)
    src_w, src_h = info["width"], info["height"]
    standing = measure_standing(video, src_w, src_h)
    union = measure_content_union(video)
    scale = TARGET_HEIGHT / standing["height"]
    entry = {
        "file": video.name,
        "source_size": f"{src_w}x{src_h}",
        "standing": {k: round(v, 1) for k, v in standing.items()},
        "content_union": {"x1": union[0], "y1": union[1], "x2": union[2], "y2": union[3]},
        "scale": round(scale, 6),
    }
    if not skip:
        convert_video(video, dst, build_filter(src_w, src_h, scale, standing))
    return entry, skip


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize step02/*.webm -> step03/*.webm (2160x1215)")
    parser.add_argument("--force", action="store_true", help="忽略缓存强制重跑")
    args = parser.parse_args()

    get_ffmpeg()
    STEP03_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(STEP02_DIR.glob("*.webm"))
    if not videos:
        print(f"未在 {STEP02_DIR} 找到 .webm 文件。")
        return 1

    payload = {"canvas": f"{CANVAS_W}x{CANVAS_H}", "target_height": TARGET_HEIGHT, "feet_y": FEET_Y, "videos": []}
    with ProcessPoolExecutor(max_workers=PARALLEL) as ex:
        for idx, (entry, skip) in enumerate(ex.map(_process_one, [(v, args.force) for v in videos]), start=1):
            payload["videos"].append(entry)
            print(f"[{idx}/{len(videos)}] {entry['file']} {'SKIP' if skip else 'OK'} (scale={entry['scale']})", flush=True)

    (STEP03_DIR / "params.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成 -> {STEP03_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
