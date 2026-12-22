"""Sync step04/*.webm & character images into pack/, validate config references, and optionally install to ~/.dsh/dsh-pet/pet/.

用法:
  python scripts/sync_pack.py                # 同步到本工作区 pack/ 并校验缺失动画
  python scripts/sync_pack.py --install      # 同步并安装到 $DSH_HOME/dsh-pet/pet/
  python scripts/sync_pack.py --install --reload  # 安装后自动触发本机 dsh-pet 重载
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

from _common import CHARACTER_DIR, PACK_ANIM_DIR, PACK_CONFIG, PACK_DIR, STEP04_DIR

PET_PREFIX = "gemini-neko"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")


def _dsh_home() -> Path:
    env = os.environ.get("DSH_HOME", "").strip()
    return Path(env) if env else Path.home() / ".dsh"


def _collect_referenced_anims(cfg: dict) -> set[str]:
    anims = cfg.get("animations") or {}
    names: set[str] = set()

    def add_any(val) -> None:
        if isinstance(val, str) and val.strip():
            names.add(val.strip())
        elif isinstance(val, list):
            for item in val:
                add_any(item)

    for key in ("idle", "turn", "drag", "clicks", "impacts", "baifan"):
        add_any(anims.get(key))

    moves = anims.get("moves") or {}
    for act in moves.get("actions") or []:
        if isinstance(act, dict):
            add_any(act.get("name"))

    for cat in anims.get("categories") or []:
        if isinstance(cat, dict):
            add_any(cat.get("actions"))

    events = anims.get("events") or {}
    for ev_vals in events.values():
        add_any(ev_vals)

    for sleep_set in anims.get("sleep") or []:
        if isinstance(sleep_set, dict):
            for part in ("start", "loop", "end"):
                add_any(sleep_set.get(part))

    return names


def _validate_weights(cfg: dict) -> list[str]:
    errs: list[str] = []
    w = cfg.get("animationWeights") or {}
    top = sum(float(w.get(k, 0)) for k in ("idle", "turn", "move"))
    cats = sum(float(c.get("weight", 0)) for c in (cfg.get("animations") or {}).get("categories") or [] if isinstance(c, dict))
    total = top + cats
    if abs(total - 100.0) > 1e-6:
        errs.append(f"权重总和必须等于 100（当前 idle+turn+move={top}, categories={cats}, total={total}）")
    return errs


def _sync_local() -> tuple[int, int]:
    PACK_ANIM_DIR.mkdir(parents=True, exist_ok=True)
    copied_webm = 0
    for src in sorted(STEP04_DIR.glob("*.webm")):
        shutil.copy2(src, PACK_ANIM_DIR / src.name)
        copied_webm += 1

    copied_img = 0
    if CHARACTER_DIR.is_dir():
        for role in ("avatar", "character"):
            for ext in IMAGE_EXTS:
                cand = CHARACTER_DIR / f"{PET_PREFIX}-{role}{ext}"
                if cand.is_file():
                    shutil.copy2(cand, PACK_DIR / cand.name)
                    copied_img += 1
                    break
    return copied_webm, copied_img


def _install_to_dsh() -> Path:
    data_root = _dsh_home() / "dsh-pet"
    main_anim = data_root / "main-animation" / "webm"
    main_anim.mkdir(parents=True, exist_ok=True)

    # Load Gemini Neko pack config and install directly as the sole `main` pet
    # so the built-in blue maid is completely replaced (no duplicate or hidden maid entry).
    cfg = json.loads(PACK_CONFIG.read_text(encoding="utf-8"))
    if cfg.get("pets"):
        cfg["pets"][0]["id"] = "main"
    cfg.setdefault("memes", {})
    cfg.setdefault("notificationsEnabled", False)
    cfg.setdefault("notifyWhenFocused", False)
    cfg.setdefault("clickSoundEnabled", True)
    cfg.setdefault("nameTooltipEnabled", True)
    cfg.setdefault("automationSilent", False)
    cfg.setdefault("confineToScreen", False)
    cfg.setdefault("trayEnabled", True)
    cfg.setdefault("whisperImageEnabled", False)
    cfg.setdefault("chatImageEnabled", False)

    (data_root / "main-config.jsonc").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for src in sorted(PACK_ANIM_DIR.glob("*.webm")):
        shutil.copy2(src, main_anim / src.name)

    # Clean up old pet/gemini-neko-* duplicate if present
    old_pet_root = data_root / "pet"
    if old_pet_root.is_dir():
        for name in (f"{PET_PREFIX}-config.json", f"{PET_PREFIX}-config.jsonc"):
            p = old_pet_root / name
            if p.is_file():
                p.unlink()
        old_anim = old_pet_root / f"{PET_PREFIX}-animation"
        if old_anim.is_dir():
            shutil.rmtree(old_anim)
        for role in ("avatar", "character"):
            for ext in IMAGE_EXTS:
                p = old_pet_root / f"{PET_PREFIX}-{role}{ext}"
                if p.is_file():
                    p.unlink()
        if not any(old_pet_root.iterdir()):
            old_pet_root.rmdir()

    # Replace built-in runtime logo/character preview images with Gemini Neko assets when present
    pkg_assets = Path(__file__).resolve().parent.parent / "runtime" / "node_modules" / "dsh-pet" / "assets"
    if pkg_assets.is_dir():
        avatar_src = PACK_DIR / f"{PET_PREFIX}-avatar.png"
        char_src = PACK_DIR / f"{PET_PREFIX}-character.png"
        if avatar_src.is_file():
            shutil.copy2(avatar_src, pkg_assets / "logo.png")
        if char_src.is_file():
            shutil.copy2(char_src, pkg_assets / "main-character.png")

    return data_root


def _read_standalone_runtime() -> tuple[int | None, str | None]:
    rt_file = _dsh_home() / "dsh-pet" / "standalone-runtime.json"
    if not rt_file.is_file():
        return None, None
    try:
        data = json.loads(rt_file.read_text(encoding="utf-8"))
        return int(data["port"]), str(data["token"])
    except Exception:
        return None, None


def _trigger_reload(port: int) -> None:
    rt_port, rt_token = _read_standalone_runtime()
    use_port = rt_port or port
    url = f"http://127.0.0.1:{use_port}/dsh-pet-7340/reload"
    headers = {"x-dsh-pet-token": rt_token} if rt_token else {}
    req = urllib.request.Request(url, method="POST", data=b"", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"已触发重载 ({url}) -> HTTP {resp.status}")
    except urllib.error.URLError as exc:
        print(f"未触发重载（{url} 不可达，可能尚未启动 dsh-pet）：{exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync & validate gemini-neko pet pack")
    parser.add_argument("--install", action="store_true", help="同步到 $DSH_HOME/dsh-pet/pet/")
    parser.add_argument("--reload", action="store_true", help="安装后调用本机 /dsh-pet-7340/reload")
    parser.add_argument("--port", type=int, default=3080, help="dsh-pet 本机端口（独立模式默认 3080）")
    args = parser.parse_args()

    if not PACK_CONFIG.is_file():
        print(f"缺少配置文件: {PACK_CONFIG}")
        return 1

    cfg = json.loads(PACK_CONFIG.read_text(encoding="utf-8"))
    copied_webm, copied_img = _sync_local()
    print(f"已同步到 pack/: {copied_webm} 个 .webm 动画, {copied_img} 张角色图/头像")

    weight_errs = _validate_weights(cfg)
    for e in weight_errs:
        print(f"[ERROR] {e}")

    refs = _collect_referenced_anims(cfg)
    existing = {p.stem for p in PACK_ANIM_DIR.glob("*.webm")}
    missing = sorted(refs - existing)
    print(f"配置引用动画数: {len(refs)} | 已就绪: {len(refs) - len(missing)} | 待制作: {len(missing)}")
    if missing:
        print("待补齐的 .webm 文件（放入 step04/ 或走管线生成后重跑本脚本）：")
        for m in missing:
            print(f"  - {m}.webm")

    if args.install:
        pet_root = _install_to_dsh()
        print(f"已安装到: {pet_root}")
        if args.reload:
            _trigger_reload(args.port)

    return 1 if weight_errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
