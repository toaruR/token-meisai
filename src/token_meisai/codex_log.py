"""Codex の rollout ログを読み、応答の記録を作る。ログには書き込まない。

会話の本文とツールの出力は、台帳に渡さない(設計書 13章)。
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from compression import zstd
from pathlib import Path

from . import rules
from .claude_log import REBUILD_MIN_CREATION, REBUILD_READ_RATIO, LogFile, Response, Stamp

COMPRESSED = ".zst"
# 自動承認の確認(guardian)は、呼び出し元のログにも残る。元の記録があれば台帳から除くため、IDを分ける。
COPY_PREFIX = "guardian:"
GUARDIAN = "guardian"
# 行の種類は先頭に書かれる。本文が長い行を、調べずに飛ばすため。
HEAD = 400
# 先頭にこの文字列がない行は、集計に使わないので解釈しない。
_WANTED = (b'"token_usage_record"', b'"token_count"', b'"raw_response_completed"', b'"turn_context"',
           b'"session_meta"', b'"CommandExecution"', b'"FileChange"', b'"McpToolCall"', b'"Extension"',
           b'"ImageView"', b'"function_call"', b'"custom_tool_call"')
# 中で動いた操作が item_completed に残る入れ物と、待つだけの呼び出し。それ自体は動作に数えない。
_CONTAINERS = {"exec", "wait", "sleep", "clock.sleep"}
_PATCHED = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: (.+?)\s*$", re.M)


def default_root() -> Path:
    base = os.environ.get("CODEX_HOME")
    return Path(base) if base else Path.home() / ".codex"


def name(path: Path | str) -> str:
    """圧縮や保管で場所が変わっても同じになる名前。"""
    return Path(path).name.removesuffix(COMPRESSED)


def find_logs(root: Path) -> list[Path]:
    found: dict[str, Path] = {}
    for folder in ("archived_sessions", "sessions"):
        for suffix in (COMPRESSED, ""):  # 圧縮の途中で両方あれば、元のファイルを読む
            for path in sorted((root / folder).rglob(f"rollout-*.jsonl{suffix}")):
                found[name(path)] = path
    return sorted(found.values())


def stamp(path: Path) -> Stamp:
    st = path.stat()
    return Stamp(st.st_size, st.st_mtime_ns, 0)


def titles(root: Path) -> dict[str, str]:
    """スレッドID -> 名前。同じIDが複数あれば、最後の行を採る。"""
    found = {}
    try:
        lines = (root / "session_index.jsonl").read_bytes().splitlines()
    except FileNotFoundError:
        return {}
    for raw in lines:
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict) and _text(row.get("id")) and _text(row.get("thread_name")):
            found[row["id"]] = row["thread_name"]
    return found


def read(path: Path) -> LogFile:
    log = LogFile()
    meta: dict = {}
    contexts: dict[str | None, dict] = {}  # ターンID -> turn_context
    turn: str | None = None
    total: object = None
    records: list[Response] = []
    counts: list[Response] = []  # 使用量の記録がない古い版で使う
    copies: list[Response] = []
    clues: dict[int, list[rules.Label | None]] = {}  # id(応答) -> 操作ごとの分類
    waiting: list[_Call] = []  # 呼び出しの行は、その応答の使用量の行より前にある

    def attach(response: Response, calls: list[_Call]) -> None:
        for call_id, tool, data in calls:
            response.tools[call_id or f"{line_no}:{len(response.tools)}"] = tool
            clues.setdefault(id(response), []).append(rules.classify_tool(tool, data))

    def add(target: list[Response], response_id: str, own: str | None, root: str | None, model: str,
            usage: object, agent: str | None) -> None:
        tokens = _tokens(usage)
        if tokens is None or not response_id:
            log.bad_lines += 1
            return
        context = contexts.get(own, {})
        target.append(Response(
            id=response_id, ts=ts, cwd=_text(context.get("cwd")) or _text(meta.get("cwd")),
            # サブエージェントなどは、元の会話のIDを持つ。
            session_id=_text(meta.get("session_id")) or _text(meta.get("id")) or name(path),
            turn_id=root or _text(context.get("root_turn_id")) or own,
            model=model or _text(context.get("model")), agent=agent, skill=None,
            line_no=line_no, usage=tokens))
        if target is not copies:
            attach(target[-1], waiting)

    for line_no, raw in enumerate(lines(path), 1):
        head = raw[:HEAD]
        if not any(word in head for word in _WANTED):
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            log.bad_lines += raw.endswith(b"\n")  # 改行のない最終行は書きかけ
            continue
        data = row.get("payload") if isinstance(row, dict) else None
        if not isinstance(data, dict):
            log.bad_lines += 1
            continue
        ts, kind = _text(row.get("timestamp")), row.get("type")
        event = data.get("type") if kind == "event_msg" else None
        if kind == "session_meta":
            if not meta:  # 2つ目以降は分岐元のもの
                meta, log.first_ts = data, ts
        elif kind == "turn_context":
            turn = _text(data.get("turn_id")) or None
            contexts[turn] = data
        elif kind == "token_usage_record":
            add(records, _text(data.get("response_id")), _text(data.get("turn_id")) or None,
                _text(data.get("root_turn_id")) or None, _text(data.get("model")), data.get("usage"),
                _agent(meta))
            waiting.clear()
        elif event == "token_count" and isinstance(info := data.get("info"), dict):
            before, total = total, info.get("total_token_usage")
            last = info.get("last_token_usage")
            # 同じ累計なら同じ応答の再送。最初から累計のほうが多ければ、分岐元から引き継いだ値。
            if total != before and (before is not None or total == last):
                add(counts, f"codex:{name(path)}:{line_no}", turn, None, "", last, _agent(meta))
                if not records:
                    waiting.clear()
        elif event == "raw_response_completed" and isinstance(guardian := data.get("guardian"), dict):
            add(copies, COPY_PREFIX + _text(data.get("response_id")), _text(guardian.get("parent_turn_id")) or None,
                None, _text(guardian.get("model")), data.get("token_usage"), GUARDIAN)
        elif kind == "response_item":
            waiting += called(data)
        elif event == "item_completed":
            # 操作の結果は、それを呼び出した応答の使用量の行より後にある。
            if responses := records or counts:
                attach(responses[-1], done(data.get("item")))
    main = records or counts
    for responses in (main, copies):
        set_states(responses)
    labeler = rules.TurnLabeler()
    for response in (*main, *copies):
        response.label = labeler.label(response.turn_id, clues.get(id(response), []), response.agent)
    log.responses = [*main, *copies]
    if main and _text(meta.get("originator")):
        log.entrypoints[main[0].session_id] = meta["originator"]
    return log


def lines(path: Path) -> Iterator[bytes]:
    try:
        with (zstd.open(path) if path.suffix == COMPRESSED else open(path, "rb")) as handle:
            yield from handle
    except (zstd.ZstdError, EOFError) as error:
        raise OSError(f"展開できません: {error}") from error


type _Call = tuple[str, str, object]  # 呼び出しID、ツール名、規則に渡す入力


def called(data: dict) -> list[_Call]:
    """モデルが直接呼び出したツール。"""
    tool, call_id = _text(data.get("name")), _text(data.get("call_id"))
    if not tool or tool in _CONTAINERS or data.get("type") not in ("function_call", "custom_tool_call"):
        return []
    if tool == "apply_patch":
        return _patched(call_id, _PATCHED.findall(_text(data.get("input"))))
    try:
        given = json.loads(_text(data.get("arguments")) or "{}")
    except ValueError:
        given = {}
    return [(call_id, "PowerShell" if tool == "shell_command" else tool, given)]


def done(item: object) -> list[_Call]:
    """実行された操作。exec の中で動いたものは、ここにしか残らない。"""
    if not isinstance(item, dict):
        return []
    kind, call_id = item.get("type"), _text(item.get("id"))
    if kind == "CommandExecution":
        parsed, command = item.get("parsed_cmd"), item.get("command")
        parts = [_text(p.get("cmd")) for p in parsed if isinstance(p, dict)] if isinstance(parsed, list) else []
        words = [w for w in command if isinstance(w, str)] if isinstance(command, list) else []
        shell = words[0].replace("\\", "/").rsplit("/", 1)[-1].lower() if words else ""
        tool = "PowerShell" if shell.startswith(("pwsh", "powershell")) else "Bash"
        return [(call_id, tool, {"command": "\n".join(filter(None, parts)) or " ".join(words)})]
    if kind == "FileChange":
        changes = item.get("changes")
        return _patched(call_id, list(changes) if isinstance(changes, dict) else [])
    if kind == "McpToolCall":
        return [(call_id, f"mcp__{_text(item.get('server'))}__{_text(item.get('tool'))}", item.get("arguments"))]
    if kind == "Extension":
        tool = _text(item.get("kind"))
        return [] if tool in _CONTAINERS else [(call_id, tool, {})]
    return [(call_id, "view_image", {})] if kind == "ImageView" else []


def _patched(call_id: str, paths: list[str]) -> list[_Call]:
    return [(f"{call_id}:{index}", "apply_patch", {"file_path": path}) for index, path in enumerate(paths)]


def _tokens(usage: object) -> tuple[int, int, int, int] | None:
    """通常入力、キャッシュ作成、キャッシュ読込、出力。元の input_tokens はキャッシュの分を含む。"""
    if not isinstance(usage, dict):
        return None
    whole, cached, written, output = (
        usage.get(key) or 0
        for key in ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens"))
    if any(type(value) is not int or value < 0 for value in (whole, cached, written, output)):
        return None
    plain = whole - cached - written
    return (plain, written, cached, output) if plain >= 0 else None


def set_states(responses: list[Response]) -> None:
    """キャッシュ作成が記録されないので、キャッシュに載っていない入力で決める(設計書 13.4)。"""
    previous: int | None = None
    for response in responses:
        plain, written, cached, _ = response.usage
        if previous is None:
            response.state = "start"
        elif plain + written > REBUILD_MIN_CREATION and cached < previous * REBUILD_READ_RATIO:
            response.state = "rebuild"
        previous = plain + written + cached


def _agent(meta: dict) -> str | None:
    source = meta.get("thread_source")
    if source == "guardian_review":
        return GUARDIAN
    return (_text(meta.get("agent_role")) or "subagent") if source == "subagent" else None


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""
