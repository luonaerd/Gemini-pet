"""Antigravity lifecycle hook -> local dsh-pet standalone bridge (P0 + P1).

Reads Antigravity hook JSON on stdin, pushes work-status, proactive bubbles
(broadcast), and greeting/waiting animations to the local dsh-pet standalone
HTTP server (discovered via ~/.dsh/dsh-pet/standalone-runtime.json), logs a
bounded diagnostic trace without secrets, and always emits valid protojson on
stdout and exits 0 (fail-open).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

TIMEOUT_SEC = 0.30
TASK_MAX_LEN = 38
LOG_MAX_BYTES = 64 * 1024
LOG_KEEP_LINES = 120
ERROR_BROADCAST_COOLDOWN_SEC = 4.0

QUIET_TOOLS = {"update_focus", "update_steps"}

TOOL_TASKS = {
    "read_file": "翻翻文件看看喵~",
    "write_file": "正在认真写文件喵~",
    "edit_file": "细心修改代码中喵~",
    "run_command": "跑一下终端命令喵~",
    "search_web": "上网查查资料喵~",
    "search_marketplace": "逛逛插件市场找宝贝喵~",
    "ask_question": "这里要等你选一下哦~",
    "invoke_subagent": "派小分身帮忙去啦~",
    "send_message": "给小分身传句话喵~",
    "manage_subagents": "瞅瞅小分身进度喵~",
    "manage_task": "看看后台任务进度喵~",
    "schedule": "定好小闹钟提醒啦~",
    "run_workflow": "启动自动化流水线喵~",
    "swarm": "招呼小伙伴们协作啦~",
    "call_mcp_tool": "调用外部插件工具喵~",
    "list_resources": "翻翻外部资源列表喵~",
    "read_resource": "读取外部资源内容喵~",
    "list_plugin_accounts": "检查已连接账号喵~",
}


def _dsh_home() -> Path:
    env = os.environ.get("DSH_HOME", "").strip()
    return Path(env) if env else Path.home() / ".dsh"


def _pet_dir() -> Path:
    return _dsh_home() / "dsh-pet"


def _is_paused() -> bool:
    return (_pet_dir() / "antigravity-sync.paused").exists()


def _truncate(text: str, limit: int = TASK_MAX_LEN) -> str:
    clean = " ".join(text.strip().split())
    return clean[:limit] if len(clean) > limit else clean


def _read_runtime() -> tuple[int, str] | None:
    rt_file = _pet_dir() / "standalone-runtime.json"
    if not rt_file.is_file():
        return None
    try:
        data = json.loads(rt_file.read_text(encoding="utf-8"))
        port = int(data["port"])
        token = str(data["token"])
        if port > 0 and token:
            return port, token
    except Exception:
        return None
    return None


def _resolve_pet_id() -> str:
    env_id = os.environ.get("GEMINI_NEKO_PET_ID", "").strip()
    if env_id:
        return env_id
    cfg_file = _pet_dir() / "main-config.jsonc"
    if cfg_file.is_file():
        try:
            raw = cfg_file.read_text(encoding="utf-8")
            # Strip // line comments safely enough for simple id extraction.
            cleaned = re.sub(r"(?m)^\s*//.*$", "", raw)
            data = json.loads(cleaned)
            pets = data.get("pets")
            if isinstance(pets, list) and pets:
                pid = str(pets[0].get("id") or "").strip()
                if pid:
                    return pid
        except Exception:
            pass
    return "main"


def _load_last_state() -> dict[str, Any]:
    path = _pet_dir() / "antigravity-last-state.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_last_state(snapshot: dict[str, Any]) -> None:
    try:
        pdir = _pet_dir()
        if not pdir.is_dir():
            return
        (pdir / "antigravity-last-state.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _append_log(line: str) -> None:
    try:
        pdir = _pet_dir()
        if not pdir.is_dir():
            return
        log_file = pdir / "bridge.log"
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{stamp}] {line}\n"
        if log_file.is_file() and log_file.stat().st_size > LOG_MAX_BYTES:
            lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            trimmed = "\n".join(lines[-LOG_KEEP_LINES:]) + "\n"
            log_file.write_text(trimmed + entry, encoding="utf-8")
        else:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(entry)
    except Exception:
        pass


def _http_json(
    rt: tuple[int, str],
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    port, token = rt
    url = f"http://127.0.0.1:{port}/dsh-pet-7340/{path}"
    headers = {"x-dsh-pet-token": token}
    body: bytes | None = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, method=method, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
            status = getattr(resp, "status", 200)
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and parsed.get("ok") is False:
                        reason = parsed.get("reason") or "error"
                        return False, f"ERR:{reason}"
                except Exception:
                    pass
            return 200 <= status < 300, f"HTTP {status}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _send_work_status(
    rt: tuple[int, str], state: str | None, task: str | None = None
) -> tuple[bool, str]:
    if state is None:
        return _http_json(rt, "DELETE", "work-status")
    payload: dict[str, str | None] = {
        "state": state,
        "task": _truncate(task) if task else None,
    }
    return _http_json(rt, "POST", "work-status", payload)


def _send_broadcast(
    rt: tuple[int, str],
    pet_id: str,
    text: str,
    duration_ms: int = 4500,
    anim: bool = False,
) -> tuple[bool, str]:
    q = urllib.parse.urlencode({"pet": pet_id, "surface": "any"})
    return _http_json(
        rt,
        "POST",
        f"broadcast?{q}",
        {"text": text, "duration": duration_ms, "anim": anim},
    )


def _send_anim(rt: tuple[int, str], pet_id: str, name: str) -> tuple[bool, str]:
    q = urllib.parse.urlencode({"pet": pet_id, "surface": "any"})
    return _http_json(rt, "POST", f"anim?{q}", {"name": name})


def _short_task(tool_name: str, args: dict[str, Any]) -> str:
    if tool_name in ("read_file", "write_file", "edit_file"):
        p = str(args.get("Path") or "").strip()
        if p:
            base = Path(p).name
            if tool_name == "read_file":
                return _truncate(f"翻翻 {base} 看看喵")
            if tool_name == "edit_file":
                return _truncate(f"改一下 {base} 喵")
            return _truncate(f"写一下 {base} 喵")
    if tool_name == "run_command":
        summary = str(args.get("toolSummary") or "").strip()
        if summary:
            return _truncate(f"执行：{summary}")
    if tool_name == "invoke_subagent":
        role = str(args.get("Role") or "").strip()
        if role:
            return _truncate(f"派「{role}」帮忙去啦~")
    if tool_name == "search_web":
        query = str(args.get("query") or "").strip()
        if query:
            return _truncate(f"查资料：{query}")
    if tool_name.startswith("mcp_cad_"):
        return "折腾 CAD 模型/仿真中喵~"
    if tool_name.startswith("mcp_gemini-api_"):
        return "翻查 Gemini 文档喵~"
    if tool_name.startswith("mcp_hindsight_") or "hindsight" in tool_name:
        return "翻翻记忆小本本喵~"
    if tool_name.startswith("mcp_scientific-literature_"):
        return "整理文献数据中喵~"
    if tool_name.startswith("mcp_"):
        return "调用外部插件工具喵~"
    return TOOL_TASKS.get(tool_name, "正在认真处理任务喵~")


def _proto_output(event_name: str) -> str:
    if event_name in ("PreToolUse", "Stop"):
        return '{"decision": "allow"}\n'
    return "{}\n"


def _read_stdin_utf8() -> str:
    try:
        raw_bytes = sys.stdin.buffer.read()
        return raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff")
    except Exception:
        return sys.stdin.read().lstrip("\ufeff")


def main() -> int:
    raw = _read_stdin_utf8()
    event_name = ""
    data: dict[str, Any] = {}
    parse_err = ""
    try:
        if raw.strip():
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
                event_name = str(
                    data.get("hookEventName")
                    or data.get("hook_event_name")
                    or ""
                )
    except Exception as exc:
        parse_err = f"{type(exc).__name__}:{str(exc)[:60]}"

    out = _proto_output(event_name)
    if not event_name:
        keys = ",".join(sorted(data.keys())[:8]) if data else "-"
        _append_log(f"event=<empty> raw_len={len(raw)} keys={keys} err={parse_err or '-'}")
        sys.stdout.write(out)
        return 0

    if _is_paused():
        _append_log(f"event={event_name} skipped=paused")
        sys.stdout.write(out)
        return 0

    rt = _read_runtime()
    if rt is None:
        _append_log(f"event={event_name} skipped=no-runtime")
        sys.stdout.write(out)
        return 0

    now = time.time()
    prev = _load_last_state()
    pet_id = _resolve_pet_id()
    conv_id = str(data.get("conversationId") or "")[:36]
    tc = data.get("toolCall") if isinstance(data.get("toolCall"), dict) else {}
    tool_name = str(tc.get("name") or "")
    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}

    ok = True
    detail = "noop"
    next_state: str | None = prev.get("state")
    next_task: str | None = prev.get("task")
    last_err_bc = float(prev.get("lastErrorBroadcastTs") or 0.0)
    last_bc_text = str(prev.get("lastBroadcast") or "")
    actions: list[str] = []

    if event_name == "SessionStart":
        ok_a, det_a = _send_anim(rt, pet_id, "点击-元气挥手")
        bc_text = "新会话开始啦，今天一起折腾什么喵~"
        ok_b, det_b = _send_broadcast(rt, pet_id, bc_text, duration_ms=4200, anim=False)
        ok = ok_a and ok_b
        detail = f"anim={det_a}, bc={det_b}"
        actions.append("greeting")
        last_bc_text = bc_text
        next_state = None
        next_task = None

    elif event_name == "PreInvocation":
        inv_num = data.get("invocationNum")
        if inv_num == 0:
            task = "收到新任务，我想想怎么搞喵"
            ok, detail = _send_work_status(rt, "thinking", task)
            next_state, next_task = "thinking", task
        else:
            ok, detail = _send_work_status(rt, "thinking")
            next_state, next_task = "thinking", None
        actions.append(f"work-status:thinking(inv={inv_num})")

    elif event_name == "PostInvocation":
        # Avoid noisy flicker when a turn is already concluding or waiting.
        if prev.get("state") == "working":
            task = "这一轮工具跑完啦，整理下喵~"
            ok, detail = _send_work_status(rt, "result", task)
            next_state, next_task = "result", task
            actions.append("work-status:result")

    elif event_name == "PreToolUse":
        if tool_name in QUIET_TOOLS:
            detail = f"quiet:{tool_name}"
        elif tool_name == "ask_question":
            task = "这里要等你选一下哦~"
            bc_text = "主人~ 这里要等你点个头选一下哦！"
            ok_s, det_s = _send_work_status(rt, "waiting", task)
            ok_b, det_b = _send_broadcast(rt, pet_id, bc_text, duration_ms=7000, anim=False)
            ok = ok_s and ok_b
            detail = f"ws={det_s}, bc={det_b}"
            next_state, next_task = "waiting", task
            last_bc_text = bc_text
            actions.append("waiting+broadcast")
        else:
            task = _short_task(tool_name, args)
            ok, detail = _send_work_status(rt, "working", task)
            next_state, next_task = "working", task
            actions.append(f"work-status:working({tool_name})")

    elif event_name == "PostToolUse":
        if data.get("error"):
            task = _truncate(f"{tool_name or '刚才这步'}遇到点小状况喵")
            ok_s, det_s = _send_work_status(rt, "error", task)
            ok = ok_s
            detail = f"ws={det_s}"
            next_state, next_task = "error", task
            actions.append(f"work-status:error({tool_name})")
            if now - last_err_bc >= ERROR_BROADCAST_COOLDOWN_SEC:
                bc_text = "哎呀，刚才这步卡了一下，我来看看怎么修喵~"
                ok_b, det_b = _send_broadcast(rt, pet_id, bc_text, duration_ms=5000, anim=False)
                ok = ok and ok_b
                detail += f", bc={det_b}"
                last_err_bc = now
                last_bc_text = bc_text
                actions.append("error-broadcast")
        elif tool_name in QUIET_TOOLS:
            detail = f"quiet:{tool_name}"
        else:
            ok, detail = _send_work_status(rt, "result")
            next_state, next_task = "result", None
            actions.append(f"work-status:result({tool_name})")

    elif event_name == "Stop":
        reason = str(data.get("terminationReason") or "")
        has_err = bool(data.get("error"))
        if (
            reason
            in (
                "ERROR",
                "MAX_TOKEN_BUDGET_EXCEEDED",
                "MAX_INVOCATIONS",
                "MAX_FORCED_INVOCATIONS",
            )
            or has_err
        ):
            task = "这轮遇到点问题停下了喵"
            bc_text = "这轮任务遇到点问题停下了喵，快来看看~"
            ok_s, det_s = _send_work_status(rt, "error", task)
            ok_b, det_b = _send_broadcast(rt, pet_id, bc_text, duration_ms=6000, anim=False)
            ok = ok_s and ok_b
            detail = f"ws={det_s}, bc={det_b}"
            next_state, next_task = "error", task
            last_err_bc = now
            last_bc_text = bc_text
            actions.append(f"stop-error({reason or 'error'})")
        elif reason == "USER_CANCELED":
            ok_s, det_s = _send_work_status(rt, None)
            bc_text = "好嘞，先停手休息一下喵~"
            ok_b, det_b = _send_broadcast(rt, pet_id, bc_text, duration_ms=3000, anim=False)
            ok = ok_s and ok_b
            detail = f"ws={det_s}, bc={det_b}"
            next_state, next_task = None, None
            last_bc_text = bc_text
            actions.append("stop-cancel")
        else:
            bc_text = "大功告成！这一轮搞定啦喵~"
            ok_s, det_s = _send_work_status(rt, "success", None)
            ok_b, det_b = _send_broadcast(rt, pet_id, bc_text, duration_ms=4500, anim=False)
            ok = ok_s and ok_b
            detail = f"ws={det_s}, bc={det_b}"
            next_state, next_task = "success", None
            last_bc_text = bc_text
            actions.append(f"stop-success({reason or 'ok'})")

    snapshot = {
        "ts": round(now, 3),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "event": event_name,
        "conversationId": conv_id,
        "petId": pet_id,
        "tool": tool_name or None,
        "state": next_state,
        "task": next_task,
        "actions": actions,
        "ok": ok,
        "detail": detail,
        "lastBroadcast": last_bc_text,
        "lastErrorBroadcastTs": last_err_bc,
    }
    if detail != f"quiet:{tool_name}":
        _save_last_state(snapshot)
        _append_log(
            f"event={event_name} tool={tool_name or '-'} state={next_state or '-'} "
            f"ok={ok} {detail}"
        )

    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
