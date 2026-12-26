"""Bidirectional desktop companion daemon for Gemini Neko <-> Antigravity (P2).

Registers custom items in dsh-pet's right-click "更多" menu via
POST /dsh-pet-7340/menu/item, long-polls /dsh-pet-7340/menu/events, and executes
local desktop actions (focus Antigravity window, read last Antigravity status,
toggle pause/resume hook sync, trigger fun animations, open bridge log).

Zero external dependencies (Python 3 stdlib + Win32 ctypes). Auto-exits cleanly
when dsh-pet shuts down so no orphan process lingers.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

OWNER = "antigravity"
TARGET = "desktop"
WAIT_MS = 10000
HTTP_TIMEOUT_SEC = 15.0
SHORT_TIMEOUT_SEC = 2.0
STARTUP_WAIT_SEC = 20.0
MAX_CONSECUTIVE_MISSES = 3
LOG_MAX_BYTES = 64 * 1024
LOG_KEEP_LINES = 120

LABEL_FOCUS = "呼出 Antigravity"
LABEL_STATUS = "查看最近状态"
LABEL_PAUSE = "暂停同步状态"
LABEL_RESUME = "恢复同步状态"
LABEL_PLAY = "来个小动作"
LABEL_LOG = "打开同步日志"

FUN_ANIMS: list[tuple[str, str]] = [
    ("星光轻快宅舞", "星光节拍响起来啦，看我跳一段喵~"),
    ("星光魔球玩耍", "嘿咻~ 玩会儿星光魔球放松一下喵！"),
    ("喝星光奶茶", "咕噜咕噜~ 喝口星光奶茶补充能量喵~"),
    ("偷吃星光小饼干", "咔嚓咔嚓~ 偷吃一块小饼干别被发现喵！"),
    ("超大伸懒腰", "嗯啊——伸个大懒腰，干劲满满喵~"),
    ("原地360度展示", "转个圈圈给你看，星光闪不闪喵？"),
    ("点击-开心跃动", "耶！今天也要开开心心写代码喵~"),
    ("点击-元气挥手", "嗨嗨~ Gemini 猫娘随时待命喵！"),
]

STATE_LABELS = {
    "thinking": "思考中",
    "working": "干活中",
    "result": "整理结果",
    "waiting": "等你确认",
    "success": "已完成",
    "error": "遇到报错",
}

_STOP = False


def _handle_signal(_signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True


def _dsh_home() -> Path:
    env = os.environ.get("DSH_HOME", "").strip()
    return Path(env) if env else Path.home() / ".dsh"


def _pet_dir() -> Path:
    return _dsh_home() / "dsh-pet"


def _pause_flag() -> Path:
    return _pet_dir() / "antigravity-sync.paused"


def _exe_cache_file() -> Path:
    return _pet_dir() / "antigravity-exe-path.txt"


def _save_exe_path(exe_path: str) -> None:
    try:
        p = Path(exe_path)
        if p.is_file():
            cache = _exe_cache_file()
            if not cache.is_file() or cache.read_text(encoding="utf-8", errors="ignore").strip() != str(p):
                cache.write_text(str(p) + "\n", encoding="utf-8")
    except Exception:
        pass


def _find_antigravity_exe() -> Path | None:
    candidates: list[Path] = []
    env_exe = os.environ.get("ANTIGRAVITY_EXE", "").strip()
    if env_exe:
        candidates.append(Path(env_exe))

    cache = _exe_cache_file()
    if cache.is_file():
        try:
            cached = cache.read_text(encoding="utf-8", errors="ignore").strip()
            if cached:
                candidates.append(Path(cached))
        except Exception:
            pass

    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "antigravity" / "Antigravity.exe")
        candidates.append(Path(local_app) / "Programs" / "Antigravity" / "Antigravity.exe")

    for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
        base = os.environ.get(env_key, "").strip()
        if base:
            candidates.append(Path(base) / "Antigravity" / "Antigravity.exe")
            candidates.append(Path(base) / "antigravity" / "Antigravity.exe")

    for p in candidates:
        try:
            if p.is_file():
                return p
        except Exception:
            continue

    for cmd in ("Antigravity.exe", "antigravity"):
        found = shutil.which(cmd)
        if found and Path(found).is_file():
            return Path(found)
    return None


def _launch_antigravity() -> tuple[bool, str]:
    exe = _find_antigravity_exe()
    if exe is None:
        _log("launch_antigravity failed: executable not found")
        return False, "没找到 Antigravity 安装路径，可以手动打开一次喵~"

    base_flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    breakaway_flags = base_flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)

    for flags in (breakaway_flags, base_flags):
        try:
            subprocess.Popen(
                [str(exe)],
                cwd=str(exe.parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
                close_fds=True,
            )
            _log(f"launch_antigravity started exe={exe}")
            return True, "Antigravity 没开，正在帮你启动程序啦，稍等几秒喵~"
        except PermissionError:
            continue
        except Exception as exc:
            _log(f"launch_antigravity err={type(exc).__name__}")
            return False, "启动 Antigravity 失败了，可以手动点图标打开喵~"

    return False, "启动 Antigravity 失败了，可以手动点图标打开喵~"


def _is_paused() -> bool:
    return _pause_flag().exists()


def _log(msg: str) -> None:
    try:
        pdir = _pet_dir()
        if not pdir.is_dir():
            return
        log_file = pdir / "companion.log"
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{stamp}] {msg}\n"
        if log_file.is_file() and log_file.stat().st_size > LOG_MAX_BYTES:
            lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            log_file.write_text("\n".join(lines[-LOG_KEEP_LINES:]) + "\n" + entry, encoding="utf-8")
        else:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(entry)
    except Exception:
        pass


def _read_runtime() -> tuple[int, str, int] | None:
    rt_file = _pet_dir() / "standalone-runtime.json"
    if not rt_file.is_file():
        return None
    try:
        data = json.loads(rt_file.read_text(encoding="utf-8"))
        port = int(data["port"])
        token = str(data["token"])
        pid = int(data.get("pid") or 0)
        if port > 0 and token:
            return port, token, pid
    except Exception:
        return None
    return None


def _resolve_pet_id(default: str = "main") -> str:
    env_id = os.environ.get("GEMINI_NEKO_PET_ID", "").strip()
    if env_id:
        return env_id
    cfg_file = _pet_dir() / "main-config.jsonc"
    if cfg_file.is_file():
        try:
            raw = cfg_file.read_text(encoding="utf-8")
            cleaned = re.sub(r"(?m)^\s*//.*$", "", raw)
            data = json.loads(cleaned)
            pets = data.get("pets")
            if isinstance(pets, list) and pets:
                pid = str(pets[0].get("id") or "").strip()
                if pid:
                    return pid
        except Exception:
            pass
    return default


def _http_json(
    rt: tuple[int, str, int],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = SHORT_TIMEOUT_SEC,
) -> tuple[int, dict[str, Any]]:
    port, token, _ = rt
    url = f"http://127.0.0.1:{port}/dsh-pet-7340/{path}"
    headers = {"x-dsh-pet-token": token}
    body: bytes | None = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, method=method, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            raw = resp.read().decode("utf-8", errors="replace").strip()
            parsed = json.loads(raw) if raw else {}
            return status, parsed if isinstance(parsed, dict) else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(raw) if raw else {}
        except Exception:
            parsed = {"message": raw}
        return exc.code, parsed if isinstance(parsed, dict) else {}


def _current_labels() -> list[str]:
    toggle_label = LABEL_RESUME if _is_paused() else LABEL_PAUSE
    return [LABEL_FOCUS, LABEL_STATUS, toggle_label, LABEL_PLAY, LABEL_LOG]


def _register_menu(rt: tuple[int, str, int]) -> bool:
    labels = _current_labels()
    status, data = _http_json(
        rt,
        "POST",
        "menu/item",
        {"owner": OWNER, "labels": labels, "target": TARGET},
    )
    ok = status == 200 and data.get("ok") is True
    _log(f"register_menu ok={ok} status={status} labels={len(labels)}")
    return ok


def _clear_menu(rt: tuple[int, str, int]) -> None:
    try:
        q = urllib.parse.urlencode({"owner": OWNER})
        _http_json(rt, "DELETE", f"menu/item?{q}", timeout=1.0)
    except Exception:
        pass


def _broadcast(
    rt: tuple[int, str, int],
    pet_id: str,
    text: str,
    duration_ms: int = 4500,
    anim: bool = False,
) -> bool:
    try:
        q = urllib.parse.urlencode({"pet": pet_id, "surface": "any"})
        status, data = _http_json(
            rt,
            "POST",
            f"broadcast?{q}",
            {"text": text, "duration": duration_ms, "anim": anim},
        )
        ok = status == 200 and data.get("ok") is True
        if not ok:
            _log(f"broadcast failed status={status} reason={data.get('reason')} msg={data.get('message')}")
        return ok
    except Exception as exc:
        _log(f"broadcast err={type(exc).__name__}")
        return False


def _play_anim(rt: tuple[int, str, int], pet_id: str, name: str) -> bool:
    try:
        q = urllib.parse.urlencode({"pet": pet_id, "surface": "any"})
        status, data = _http_json(rt, "POST", f"anim?{q}", {"name": name})
        ok = status == 200 and data.get("ok") is True
        if not ok:
            _log(f"anim failed name={name} status={status} reason={data.get('reason')} msg={data.get('message')}")
        return ok
    except Exception as exc:
        _log(f"anim err={type(exc).__name__}")
        return False


def _focus_antigravity_window() -> tuple[bool, str]:
    """Find a visible Antigravity desktop top-level window and bring it to front."""
    if os.name != "nt":
        return False, "当前系统不支持窗口置顶"

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    SW_RESTORE = 9
    SW_SHOW = 5

    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    candidates: list[tuple[int, str, str]] = []

    def _get_exe_path(pid: int) -> str:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(len(buf))
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return buf.value
            return ""
        finally:
            kernel32.CloseHandle(handle)

    def _cb(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        exe_path = _get_exe_path(pid.value)
        if exe_path and Path(exe_path).name.lower() == "antigravity.exe":
            title_buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title_buf, length + 1)
            candidates.append((hwnd, title_buf.value.strip(), exe_path))
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    if not candidates:
        return _launch_antigravity()

    hwnd, title, exe_path = candidates[0]
    _save_exe_path(exe_path)
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    else:
        user32.ShowWindow(hwnd, SW_SHOW)

    # Bypass Windows foreground lock cleanly via AttachThreadInput when needed.
    fg_hwnd = user32.GetForegroundWindow()
    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    cur_tid = kernel32.GetCurrentThreadId()
    target_tid = user32.GetWindowThreadProcessId(hwnd, None)

    attached_fg = False
    attached_target = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        if target_tid and target_tid != cur_tid:
            attached_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        if attached_target:
            user32.AttachThreadInput(cur_tid, target_tid, False)
        if attached_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)

    short_title = title[:18] + ("…" if len(title) > 18 else "")
    return True, f"把 Antigravity（{short_title}）叫出来啦喵~"


def _format_last_status() -> str:
    if _is_paused():
        return "同步现在暂停中哦，点「恢复同步状态」就能继续喵~"
    path = _pet_dir() / "antigravity-last-state.json"
    if not path.is_file():
        return "还没收到 Antigravity 的状态记录喵~"
    try:
        snap = json.loads(path.read_text(encoding="utf-8"))
        state = STATE_LABELS.get(str(snap.get("state") or ""), "空闲")
        task = str(snap.get("task") or "").strip()
        ts = float(snap.get("ts") or 0.0)
        ago = ""
        if ts > 0:
            sec = max(0, int(time.time() - ts))
            if sec < 60:
                ago = f"{sec}秒前"
            elif sec < 3600:
                ago = f"{sec // 60}分钟前"
            else:
                ago = f"{sec // 3600}小时前"
        parts = [f"最近状态：{state}"]
        if ago:
            parts[0] += f"（{ago}）"
        if task:
            parts.append(task[:24])
        return " · ".join(parts)
    except Exception:
        return "状态文件有点看不懂，稍后再试喵~"


def _open_bridge_log() -> tuple[bool, str]:
    log_file = _pet_dir() / "bridge.log"
    if not log_file.is_file():
        return False, "还没有同步日志呢，先和 Antigravity 聊一句喵~"
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(log_file))  # type: ignore[attr-defined]
            return True, "帮你打开同步日志啦喵~"
        return False, f"日志路径：{log_file}"
    except Exception as exc:
        _log(f"open_log err={type(exc).__name__}")
        return False, "打开日志失败了，可以手动看 ~/.dsh/dsh-pet/bridge.log"


def _handle_click(
    rt: tuple[int, str, int],
    label: str,
    pet_id: str,
    last_anim_box: list[str],
) -> None:
    _log(f"click label={label} pet={pet_id}")
    if label == LABEL_FOCUS:
        _ok, msg = _focus_antigravity_window()
        _broadcast(rt, pet_id, msg, duration_ms=3500, anim=False)
        return

    if label == LABEL_STATUS:
        _broadcast(rt, pet_id, _format_last_status(), duration_ms=6000, anim=False)
        return

    if label == LABEL_PAUSE:
        try:
            _pause_flag().write_text("paused\n", encoding="utf-8")
        except Exception:
            pass
        try:
            _http_json(rt, "DELETE", "work-status")
        except Exception:
            pass
        _register_menu(rt)
        _broadcast(rt, pet_id, "好哒，先暂停状态同步，专心陪你摸鱼喵~", duration_ms=4200, anim=False)
        return

    if label == LABEL_RESUME:
        try:
            _pause_flag().unlink(missing_ok=True)
        except Exception:
            pass
        _register_menu(rt)
        _broadcast(rt, pet_id, "状态同步恢复啦，继续盯紧 Antigravity 喵~", duration_ms=4200, anim=False)
        return

    if label == LABEL_PLAY:
        pool = [item for item in FUN_ANIMS if item[0] != (last_anim_box[0] if last_anim_box else "")]
        anim_name, line = random.choice(pool or FUN_ANIMS)
        last_anim_box[:] = [anim_name]
        _play_anim(rt, pet_id, anim_name)
        _broadcast(rt, pet_id, line, duration_ms=4200, anim=False)
        return

    if label == LABEL_LOG:
        _ok, msg = _open_bridge_log()
        _broadcast(rt, pet_id, msg, duration_ms=3500, anim=False)
        return


def _wait_for_runtime() -> tuple[int, str, int] | None:
    deadline = time.time() + STARTUP_WAIT_SEC
    while not _STOP and time.time() < deadline:
        rt = _read_runtime()
        if rt is not None:
            try:
                # Probe an authenticated endpoint (/state) so stale tokens from
                # a previous dsh-pet session (which return 403) are rejected
                # until standalone.js finishes writing the fresh runtime.json.
                status, data = _http_json(rt, "GET", "state", timeout=1.5)
                if status == 200 and data.get("ok") is not False:
                    return rt
            except Exception:
                pass
        time.sleep(0.5)
    return None


def _register_menu_with_retry(
    rt: tuple[int, str, int],
) -> tuple[bool, tuple[int, str, int]]:
    """Register menu items, retrying briefly if standalone.js just rotated its token."""
    deadline = time.time() + STARTUP_WAIT_SEC
    cur_rt = rt
    while not _STOP and time.time() < deadline:
        if _register_menu(cur_rt):
            return True, cur_rt
        time.sleep(0.6)
        fresh = _read_runtime()
        if fresh is not None:
            cur_rt = fresh
    return False, cur_rt


def main() -> int:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    _log("companion starting")
    rt = _wait_for_runtime()
    if rt is None:
        _log("dsh-pet runtime not found within startup timeout; exiting")
        return 0

    default_pet = _resolve_pet_id()
    last_anim: list[str] = []
    ok, rt = _register_menu_with_retry(rt)
    if not ok:
        _log("initial register_menu failed; exiting")
        return 1

    misses = 0
    try:
        while not _STOP:
            fresh_rt = _read_runtime()
            if fresh_rt is None:
                misses += 1
                if misses >= MAX_CONSECUTIVE_MISSES:
                    _log("runtime file gone; exiting")
                    break
                time.sleep(1.0)
                continue
            if fresh_rt != rt:
                rt = fresh_rt
                _log("runtime rotated; re-registering menu")
                _register_menu(rt)

            q = urllib.parse.urlencode({"owner": OWNER, "wait": str(WAIT_MS)})
            try:
                status, data = _http_json(rt, "GET", f"menu/events?{q}", timeout=HTTP_TIMEOUT_SEC)
                misses = 0
            except Exception as exc:
                misses += 1
                _log(f"poll error ({misses}/{MAX_CONSECUTIVE_MISSES}): {type(exc).__name__}")
                if misses >= MAX_CONSECUTIVE_MISSES:
                    _log("dsh-pet unreachable; exiting")
                    break
                time.sleep(1.5)
                continue

            if status == 403:
                _log("auth 403 (token rotated?); refreshing runtime and re-registering")
                time.sleep(0.5)
                fresh_rt = _read_runtime()
                if fresh_rt is not None:
                    rt = fresh_rt
                    _register_menu(rt)
                continue

            if status == 404 or data.get("reason") == "unknown-owner":
                _log("menu owner reset (reload?); re-registering")
                _register_menu(rt)
                continue

            if status != 200 or not data.get("ok"):
                time.sleep(1.0)
                continue

            events = data.get("events")
            if isinstance(events, dict):
                for label, clicked_pet in events.items():
                    if isinstance(clicked_pet, str) and clicked_pet:
                        _handle_click(rt, str(label), clicked_pet or default_pet, last_anim)
    finally:
        _clear_menu(rt)
        _log("companion stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
