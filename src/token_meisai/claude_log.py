"""Claude Code の JSONL を読み、応答の記録を作る。ログには書き込まない。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from . import rules

# 再構築とみなす条件(設計書 5章)。
REBUILD_MIN_CREATION = 20_000
REBUILD_READ_RATIO = 0.5

USAGE_KEYS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)
# 巨大で、集計に使わない行。解釈せずに飛ばす。
SKIP_PREFIX = b'{"type":"api-request-blob"'
TITLE_KEYS = {
    "custom-title": "customTitle",
    "ai-title": "aiTitle",
    "agent-name": "agentName",
}


@dataclass
class Response:
    id: str
    ts: str
    cwd: str
    session_id: str
    turn_id: str | None
    model: str
    agent: str | None
    skill: str | None
    line_no: int
    usage: tuple[int, int, int, int] = (0, 0, 0, 0)
    state: str = "normal"
    tools: dict[str, str] = field(default_factory=dict)  # 呼び出しID -> ツール名
    label: rules.Label | None = None


@dataclass
class LogFile:
    first_ts: str = ""
    spawn_tool_id: str | None = None
    bad_lines: int = 0
    unmetered: int = 0  # 使用量の記録がない応答
    responses: list[Response] = field(default_factory=list)
    titles: dict[str, dict[str, str]] = field(default_factory=dict)
    entrypoints: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Stamp:
    size: int
    mtime_ns: int
    meta_mtime_ns: int


def default_root() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(base) if base else Path.home() / ".claude") / "projects"


def find_logs(root: Path) -> list[Path]:
    return sorted(root.rglob("*.jsonl"))


def is_subagent(path: Path) -> bool:
    return path.name.startswith("agent-") and "subagents" in path.parts


def stamp(path: Path) -> Stamp:
    st = path.stat()
    try:
        meta = path.with_suffix(".meta.json").stat().st_mtime_ns if is_subagent(path) else 0
    except FileNotFoundError:
        meta = 0
    return Stamp(st.st_size, st.st_mtime_ns, meta)


def read_stable(path: Path, reader: ModuleType | None = None) -> tuple[Stamp, LogFile]:
    """reader は stamp と read を持つモジュール(省けば Claude Code)。

    読む前の印を返す。読む間に変わり続けたファイルは、次回の収集で印が合わず読み直される。
    """
    find_stamp, parse = (reader.stamp, reader.read) if reader else (stamp, read)
    for attempt in range(2):
        before = find_stamp(path)
        log = parse(path)
        if attempt or find_stamp(path) == before:
            break
    return before, log


def read(path: Path) -> LogFile:
    log = LogFile(spawn_tool_id=_spawn_tool_id(path))
    subagent = is_subagent(path)
    by_id: dict[str, Response] = {}
    clues: dict[str, dict[str, rules.Label | None]] = {}
    turn: str | None = None
    with open(path, "rb") as handle:
        for line_no, raw in enumerate(handle, 1):
            if raw.startswith(SKIP_PREFIX) or not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                # 改行のない最終行は書きかけなので、壊れた行に数えない。
                log.bad_lines += raw.endswith(b"\n")
                continue
            if not isinstance(row, dict):
                log.bad_lines += 1
                continue
            ts = _text(row.get("timestamp"))
            if ts and not log.first_ts:
                log.first_ts = ts
            kind = row.get("type")
            if kind == "assistant":
                if not _add_response(log, by_id, clues, row, ts, turn, line_no):
                    log.bad_lines += 1
            elif kind == "user":
                if not subagent and _starts_turn(row):
                    turn = turn_id(row)
            elif isinstance(kind, str) and kind in TITLE_KEYS:
                session, title = _text(row.get("sessionId")), _text(row.get(TITLE_KEYS[kind]))
                if session and title:
                    log.titles.setdefault(session, {})[kind] = title
    log.responses = list(by_id.values())
    _set_states(log.responses)
    labeler = rules.TurnLabeler()
    for response in log.responses:
        found = list(clues.get(response.id, {}).values())
        response.label = labeler.label(response.turn_id, found, response.agent)
    return log


def _add_response(
    log: LogFile,
    by_id: dict[str, Response],
    clues: dict[str, dict[str, rules.Label | None]],
    row: dict,
    ts: str,
    turn: str | None,
    line_no: int,
) -> bool:
    """形式が分からない行なら False を返す。"""
    message = row.get("message")
    if not isinstance(message, dict):
        return False
    if message.get("model") == "<synthetic>":  # APIエラーなどの代替行
        return True
    usage = message.get("usage")
    response_id = _text(message.get("id")) or _text(row.get("uuid"))
    if not isinstance(usage, dict) or not response_id:
        return False
    counts = tuple(usage.get(key) or 0 for key in USAGE_KEYS)
    if any(type(value) is not int or value < 0 for value in counts):
        return False
    response = by_id.get(response_id)
    if response is None:
        response = by_id[response_id] = Response(
            id=response_id,
            ts=ts,
            cwd=_text(row.get("cwd")),
            session_id=_text(row.get("sessionId")),
            turn_id=turn,
            model=_text(message.get("model")),
            agent=_text(row.get("attributionAgent")) or None,
            skill=_text(row.get("attributionSkill")) or None,
            line_no=line_no,
        )
        entrypoint = _text(row.get("entrypoint"))
        if response.session_id and entrypoint:
            log.entrypoints.setdefault(response.session_id, entrypoint)
    response.usage = counts  # 同じ応答は最後の行の値を採る
    content = message.get("content")
    for block in content if isinstance(content, list) else ():
        if isinstance(block, dict) and block.get("type") == "tool_use":
            tool_id = _text(block.get("id")) or f"{line_no}:{len(response.tools)}"
            name = response.tools[tool_id] = _text(block.get("name"))
            # 入力は保存せず、動作の判定だけに使う。
            clues.setdefault(response_id, {})[tool_id] = rules.classify_tool(name, block.get("input"))
    return True


def _set_states(responses: list[Response]) -> None:
    previous: int | None = None
    for response in responses:
        _, creation, cached, _ = response.usage
        if previous is None:
            response.state = "start"
        elif creation > REBUILD_MIN_CREATION and cached < previous * REBUILD_READ_RATIO:
            response.state = "rebuild"
        previous = creation + cached


def turn_id(row: dict) -> str | None:
    """人の依頼なら、その識別子を返す。"""
    return (_text(row.get("promptId")) or _text(row.get("uuid")) or None) if _starts_turn(row) else None


def _starts_turn(row: dict) -> bool:
    origin = row.get("origin")
    if isinstance(origin, dict):
        return origin.get("kind") == "human"
    if row.get("isMeta") or row.get("isCompactSummary"):
        return False
    message = row.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        return not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    return bool(content)


def _spawn_tool_id(path: Path) -> str | None:
    if not is_subagent(path):
        return None
    try:
        meta = json.loads(path.with_suffix(".meta.json").read_bytes())
    except (OSError, ValueError):
        return None
    return (_text(meta.get("toolUseId")) or None) if isinstance(meta, dict) else None


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""
