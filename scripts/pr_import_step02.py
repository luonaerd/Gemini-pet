"""Step 02B (Optional): Import hand-keyed ProRes 4444 .mov files from pr/ into step02/*.webm.

当某些带复杂道具的动作自动绿幕抠像有残边时，可在 PR/AE 手工抠像并导出带 Alpha 的 .mov，
放进 pr/<动作名>.mov 后运行本脚本覆盖 step02/<动作名>.webm。
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from _common import PR_DIR, STEP02_DIR, get_ffmpeg, is_fresh_video

PARALLEL = 4
CRF = 32


def convert_video(src: Path, dst: Path) -> None:
    ffmpeg = get_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuva420p",
        "-b:v",
        "0",
        "-crf",
        str(CRF),
        "-row-mt",
        "1",
        "-an",
        str(dst),
    ]
    res = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip())


def _process_one(args: tuple[Path, bool]) -> tuple[str, int, int, bool]:
    video, force = args
    src_size = video.stat().st_size
    dst = STEP02_DIR / (video.stem + ".webm")
    if not force and is_fresh_video(dst, video, min_size=20_000):
        return video.name, src_size, 0, True
    convert_video(video, dst)
    return video.name, src_size, dst.stat().st_size, False


def main() -> int:
    parser = argparse.ArgumentParser(description="Import alpha .mov from pr/ -> step02/*.webm")
    parser.add_argument("--force", action="store_true", help="忽略缓存强制重跑")
    args = parser.parse_args()

    get_ffmpeg()
    STEP02_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in PR_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".mov") if PR_DIR.is_dir() else []
    if not videos:
        print(f"未在 {PR_DIR} 找到 .mov 文件。")
        return 1

    with ProcessPoolExecutor(max_workers=PARALLEL) as ex:
        for idx, (name, src_size, out_size, skipped) in enumerate(ex.map(_process_one, [(v, args.force) for v in videos]), start=1):
            if skipped:
                print(f"[{idx}/{len(videos)}] SKIP {name}", flush=True)
            else:
                print(f"[{idx}/{len(videos)}] {name}  {src_size / 1e6:.1f}MB -> {out_size / 1e6:.1f}MB", flush=True)

    print(f"完成 -> {STEP02_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
