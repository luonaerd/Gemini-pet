"""Shared paths, ffmpeg/ffprobe discovery, and video probing helpers for gemini-neko-pet."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "video"
PR_DIR = ROOT / "pr"
STEP01_DIR = ROOT / "step01"
STEP02_DIR = ROOT / "step02"
STEP03_DIR = ROOT / "step03"
STEP04_DIR = ROOT / "step04"
CHARACTER_DIR = ROOT / "character"
PACK_DIR = ROOT / "pack"
PACK_ANIM_DIR = PACK_DIR / "gemini-neko-animation"
PACK_CONFIG = PACK_DIR / "gemini-neko-config.json"


def _find_binary(name: str, env_var: str) -> str:
    """Resolve binary from env var -> .tools/ -> PATH."""
    from_env = os.environ.get(env_var, "").strip()
    if from_env and Path(from_env).is_file():
        return from_env

    tools_dir = ROOT / ".tools"
    if tools_dir.is_dir():
        exe = f"{name}.exe" if os.name == "nt" else name
        for hit in sorted(tools_dir.rglob(exe)):
            if hit.is_file():
                return str(hit)

    found = shutil.which(name)
    if found:
        return found

    raise FileNotFoundError(
        f"未找到 {name}。请任选一种方式安装：\n"
        f"  1) 终端运行: winget install Gyan.FFmpeg（安装后重开终端）\n"
        f"  2) 或下载 ffmpeg essentials 解压到 {tools_dir}\\ffmpeg\\\n"
        f"  3) 或设置环境变量 {env_var} 指向 {name}.exe"
    )


def get_ffmpeg() -> str:
    return _find_binary("ffmpeg", "FFMPEG_BIN")


def get_ffprobe() -> str:
    return _find_binary("ffprobe", "FFPROBE_BIN")


def probe_video(path: Path) -> dict:
    """Return {'width': int, 'height': int, 'fps': float, 'codec': str}."""
    ffprobe = get_ffprobe()
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,codec_name",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe 失败 ({path.name}): {res.stderr.strip()}")
    data = json.loads(res.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"未检测到视频流: {path.name}")
    s = streams[0]
    num, _, den = str(s.get("r_frame_rate", "24/1")).partition("/")
    fps = float(num) / float(den) if den and float(den) > 0 else float(num or 24)
    return {
        "width": int(s["width"]),
        "height": int(s["height"]),
        "fps": fps,
        "codec": str(s.get("codec_name", "")),
    }


def is_fresh_video(dst: Path, src: Path, min_size: int = 20_000) -> bool:
    """Checkpoint helper: dst exists, larger than min_size, newer than src, and readable by ffprobe."""
    if not dst.exists() or dst.stat().st_size <= min_size:
        return False
    if dst.stat().st_mtime < src.stat().st_mtime:
        return False
    try:
        ffprobe = get_ffprobe()
    except FileNotFoundError:
        return False
    r = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(dst)],
        capture_output=True,
    )
    return bool(r.stdout.strip())
