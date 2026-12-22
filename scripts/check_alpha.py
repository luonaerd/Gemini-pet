"""Verify that transparent .webm or .mov animations genuinely retain an alpha channel.

用法:
  python scripts/check_alpha.py step04/*.webm
  python scripts/check_alpha.py              # 默认检查 step04/ 全部 .webm
"""

from __future__ import annotations

import glob
import subprocess
import sys
import tempfile
from pathlib import Path

from _common import STEP04_DIR, get_ffmpeg


def check_one(path: Path) -> bool:
    ffmpeg = get_ffmpeg()
    with tempfile.TemporaryDirectory() as tmp:
        rgba = Path(tmp) / "frame.rgba"
        cmd = [ffmpeg, "-y", "-v", "error"]
        if path.suffix.lower() == ".webm":
            cmd += ["-c:v", "libvpx-vp9"]
        cmd += ["-i", str(path), "-ss", "0.5", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", str(rgba)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0 or not rgba.exists() or rgba.stat().st_size < 16:
            print(f"  [FAIL] {path.name}: 无法提取透明帧 ({r.stderr.strip()})")
            return False
        data = rgba.read_bytes()
        alpha = data[3::4]
        a_min, a_max = min(alpha), max(alpha)
        a_mean = sum(alpha) / len(alpha)
        ok = a_max > 200 and a_min < 100
        print(f"  [{'OK' if ok else 'LOST'}] {path.name}: alpha min={a_min} max={a_max} mean={a_mean:.1f}")
        return ok


def main() -> int:
    get_ffmpeg()
    raw_args = sys.argv[1:]
    paths: list[Path] = []
    if not raw_args:
        paths = sorted(STEP04_DIR.glob("*.webm"))
    else:
        for arg in raw_args:
            expanded = glob.glob(arg)
            paths.extend(Path(p) for p in (expanded or [arg]))

    if not paths:
        print(f"未找到待检文件（默认目录: {STEP04_DIR}）。")
        return 1

    failed = sum(1 for p in paths if not check_one(p))
    print(f"汇总: {len(paths) - failed}/{len(paths)} 保留有效透明通道")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
