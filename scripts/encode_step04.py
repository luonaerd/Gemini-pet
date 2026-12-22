"""Step 04: Transcode normalized step03/*.webm masters into 640x360 24fps VP9-alpha playback files in step04/."""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from _common import STEP03_DIR, STEP04_DIR, get_ffmpeg, is_fresh_video

PARALLEL = 4
TARGET_W = 640
TARGET_H = 360
CRF = 40
FPS = 24


def convert_video(src: Path, dst: Path) -> None:
    ffmpeg = get_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-c:v",
        "libvpx-vp9",  # 解码端必须显式指定 libvpx-vp9 才能保留 VP9 alpha
        "-i",
        str(src),
        "-vf",
        f"scale={TARGET_W}:{TARGET_H},format=yuva420p",
        "-c:v",
        "libvpx-vp9",
        "-crf",
        str(CRF),
        "-b:v",
        "0",
        "-row-mt",
        "1",
        "-r",
        str(FPS),
        "-an",
        str(dst),
    ]
    res = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip())


def _process_one(args: tuple[Path, bool]) -> tuple[str, int, int, bool]:
    video, force = args
    src_size = video.stat().st_size
    dst = STEP04_DIR / video.name
    if not force and is_fresh_video(dst, video, min_size=15_000):
        return video.name, src_size, 0, True
    convert_video(video, dst)
    return video.name, src_size, dst.stat().st_size, False


def main() -> int:
    parser = argparse.ArgumentParser(description="Encode step03/*.webm -> step04/*.webm (640x360 VP9-alpha)")
    parser.add_argument("--force", action="store_true", help="忽略缓存强制重跑")
    args = parser.parse_args()

    get_ffmpeg()
    STEP04_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(STEP03_DIR.glob("*.webm"))
    if not videos:
        print(f"未在 {STEP03_DIR} 找到 .webm 文件。")
        return 1

    src_total, out_total = 0, 0
    with ProcessPoolExecutor(max_workers=PARALLEL) as ex:
        for idx, (name, src_size, out_size, skipped) in enumerate(ex.map(_process_one, [(v, args.force) for v in videos]), start=1):
            src_total += src_size
            out_total += out_size
            if skipped:
                print(f"[{idx}/{len(videos)}] SKIP {name}", flush=True)
            else:
                print(f"[{idx}/{len(videos)}] {name}  {src_size / 1e6:.2f}MB -> {out_size / 1e3:.0f}KB", flush=True)

    print(f"完成 -> {STEP04_DIR} (source={src_total / 1e6:.1f}MB, encoded={out_total / 1e6:.2f}MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
