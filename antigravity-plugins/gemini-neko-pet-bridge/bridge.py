"""Antigravity lifecycle hook -> local dsh-pet standalone work-status bridge.

Reads Antigravity hook JSON on stdin, pushes matching work-status to the local
dsh-pet standalone HTTP server (discovered via ~/.dsh/dsh-pet/standalone-runtime.json),
and always emits valid protojson on stdout and exits 0 (fail-open, <350ms).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

TIMEOUT_SEC = 0.35

TOOL_TASKS = {
    "read_file": "翻翻文件看看喵~",
    "write_file": "正在认真写文件喵~",
    "edit_file": "细心修改代码中喵~",
    "run_command": "跑一下终端命令喵~",
    "search_web": "上网查查资料喵~",
    "ask_question": "这里要等你选一下哦~",
    "invoke_subagent": "派小分身帮忙去啦~",
}


def _dsh_home() -> Path:
    env = os.environ.get("DSH_HOME", "").strip()
    return Path(env) if env else Path.home() / ".dsh"


def _read_runtime() -> tuple[int, str] | None:
    rt_file = _dsh_home() / "dsh-pet" / "standalone-runtime.json"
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


def _send_work_status(state: str | None, task: str | None = None) -> None:
    rt = _read_runtime()
    if rt is None:
        return
    port, token = rt
    url = f"http://127.0.0.1:{port}/dsh-pet-7340/work-status"
    headers = {"x-dsh-pet-token": token}
    try:
        if state is None:
            req = urllib.request.Request(url, method="DELETE", headers=headers)
        else:
            payload: dict[str, str | None] = {"state": state, "task": task[:38] if task else None}
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
            req = urllib.request.Request(url, method="POST", data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC):
            pass
    except Exception:
        pass


def _short_task(tool_name: str, args: dict) -> str:
    if tool_name in ("read_file", "write_file", "edit_file"):
        p = str(args.get("Path") or "").strip()
        if p:
            base = Path(p).name
            if tool_name == "read_file":
                return f"翻翻 {base} 看看喵"
            if tool_name == "edit_file":
                return f"改一下 {base} 喵"
            return f"写一下 {base} 喵"
    if tool_name == "run_command":
        summary = str(args.get("toolSummary") or "").strip()
        if summary:
            return f"执行：{summary}"
    return TOOL_TASKS.get(tool_name, "正在认真处理任务喵~")


def main() -> int:
    raw = sys.stdin.read()
    event_name = ""
    data: dict = {}
    try:
        if raw.strip():
            data = json.loads(raw)
            event_name = str(data.get("hookEventName") or "")
    except Exception:
        pass

    if event_name == "PreInvocation":
        _send_work_status("thinking")
        sys.stdout.write("{}\n")
        return 0

    if event_name == "PreToolUse":
        tc = data.get("toolCall") or {}
        name = str(tc.get("name") or "")
        args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
        if name == "ask_question":
            _send_work_status("waiting", "这里要等你选一下哦~")
        elif name not in ("update_focus", "update_steps"):
            _send_work_status("working", _short_task(name, args))
        sys.stdout.write('{"decision": "allow"}\n')
        return 0

    if event_name == "PostToolUse":
        if data.get("error"):
            _send_work_status("error", "刚才这步遇到点小问题喵")
        else:
            tc = data.get("toolCall") or {}
            if str(tc.get("name") or "") not in ("update_focus", "update_steps"):
                _send_work_status("result")
        sys.stdout.write("{}\n")
        return 0

    if event_name == "Stop":
        reason = str(data.get("terminationReason") or "")
        if reason in ("ERROR", "MAX_TOKEN_BUDGET_EXCEEDED", "MAX_INVOCATIONS") or data.get("error"):
            _send_work_status("error")
        elif reason == "USER_CANCELED":
            _send_work_status(None)
        else:
            _send_work_status("success")
        sys.stdout.write('{"decision": "allow"}\n')
        return 0

    sys.stdout.write("{}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
