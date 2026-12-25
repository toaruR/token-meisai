"""Antigravity の会話DB(SQLite)を読み、応答の記録を作る。元のDBには書き込まない。

中身は protobuf で、仕様は公開されていない。項目番号は実データから読み解いた(設計書 14章)。
会話の本文は、台帳に渡さない。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

from . import rules
from .claude_log import LogFile, Response, Stamp
from .codex_log import set_states

FOLDERS = ("antigravity", "antigravity-cli", "antigravity-ide")
USER, REPLY = 14, 15  # 段階の種類: 利用者の発言、モデルの応答
_DRIVE = re.compile(r"/[A-Za-z]:")

type _Fields = dict[int, list[int | bytes]]  # 項目番号 -> 値


def default_root() -> Path:
    base = os.environ.get("ANTIGRAVITY_HOME")
    return Path(base) if base else Path.home() / ".gemini"


def find_logs(root: Path) -> list[Path]:
    return sorted(path for folder in FOLDERS for path in (root / folder / "conversations").glob("*.db"))


def stamp(path: Path) -> Stamp:
    """書き込み途中の内容は -wal に入るので、合わせて調べる。"""
    parts = [path.stat()]
    if wal := _wal(path):
        parts.append(wal.stat())
    return Stamp(sum(st.st_size for st in parts), max(st.st_mtime_ns for st in parts), 0)


def read(path: Path) -> LogFile:
    log = LogFile()
    with _open(path) as db:
        described = db.execute("SELECT data FROM trajectory_metadata_blob LIMIT 1").fetchone()
        steps = db.execute(
            "SELECT idx, step_type, step_format, metadata FROM steps ORDER BY idx").fetchall()
        generated = db.execute("SELECT data FROM gen_metadata WHERE data IS NOT NULL").fetchall()
    about = _message(described and described[0]) or {}
    log.first_ts = _time(_child(about, 2))
    cwd = _folder(_text(about, 7) or _text(_child(about, 1), 1))
    models = _models(row[0] for row in generated)
    turn: str | None = None
    replies: list[Response] = []
    clues: dict[str, list[rules.Label | None]] = {}  # 応答ID -> 操作ごとの分類
    for index, kind, form, blob in steps:
        if kind == USER:
            turn = f"{path.stem}:{index}"
        data = _message(blob)
        if data is None or form != 0:  # 知らない形式は、黙って飛ばさずに数える
            log.bad_lines += 1
            continue
        if 4 in data and replies:  # 操作の段階は、それを呼び出した応答のすぐ後に並ぶ
            call_id, tool, given = _called(_child(data, 4))
            replies[-1].tools[call_id or f"step:{index}"] = tool
            clues.setdefault(replies[-1].id, []).append(rules.classify_tool(tool, given))
        if 9 not in data:
            log.unmetered += kind == REPLY
            continue
        usage = _child(data, 9)
        tokens, response_id = _tokens(usage), _text(usage, 11) or _text(usage, 7)
        ts = _time(_child(data, 1))
        if tokens is None or not response_id or not ts:
            log.bad_lines += 1
            continue
        response = Response(
            id=response_id, ts=ts, cwd=cwd, session_id=path.stem, turn_id=turn,
            model=models.get(response_id) or f"antigravity-{_number(usage, 1)}", agent=None, skill=None,
            line_no=index, usage=tokens)
        log.responses.append(response)
        if kind == REPLY:  # 要約などは会話本体と別の呼び出しなので、キャッシュの流れに入れない
            replies.append(response)
    set_states(replies)
    labeler = rules.TurnLabeler()
    for response in log.responses:
        response.label = labeler.label(response.turn_id, clues.get(response.id, []), response.agent)
    return log


def _called(call: _Fields) -> tuple[str, str, dict]:
    """呼び出しID、ツール名、規則に渡す入力。シェルとMCPは、ほかの道具と同じ名前にそろえる。"""
    tool = _text(call, 2)
    try:
        given = json.loads(_text(call, 3) or "{}")
    except ValueError:
        given = {}
    given = given if isinstance(given, dict) else {}
    if tool == "run_command":
        shell = "Bash" if str(given.get("Cwd", "")).startswith("/") else "PowerShell"
        return _text(call, 1), shell, {"command": given.get("CommandLine")}
    if tool == "call_mcp_tool":
        return _text(call, 1), f"mcp__{given.get('ServerName')}__{given.get('ToolName')}", {}
    return _text(call, 1), tool, {"file_path": given.get("TargetFile") or given.get("Path")}


def summaries(root: Path) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """会話ID -> 題名 と、サブエージェントの会話ID -> (親の会話ID, 名前)。"""
    titles: dict[str, str] = {}
    parents: dict[str, tuple[str, str]] = {}
    for folder in FOLDERS:
        path = root / folder / "conversation_summaries.db"
        if not path.exists():
            continue
        with _open(path) as db:
            for key, title, parent, agent in db.execute(
                "SELECT conversation_id, title, parent_conversation_id, agent_name FROM conversation_summaries"
            ):
                if title:
                    titles[key] = title
                if parent:
                    parents[key] = (parent, agent or "subagent")
    return titles, parents


# --- SQLite ---

def _wal(path: Path) -> Path | None:
    wal = path.with_name(path.name + "-wal")
    try:
        return wal if wal.stat().st_size else None
    except FileNotFoundError:
        return None


@contextmanager
def _open(path: Path) -> Iterator[sqlite3.Connection]:
    """元のフォルダに -shm などを作らないように開く。書き込み途中なら、写しを読む。"""
    try:
        if wal := _wal(path):
            with tempfile.TemporaryDirectory() as folder:
                copy = Path(folder) / path.name
                shutil.copyfile(path, copy)
                shutil.copyfile(wal, copy.with_name(wal.name))
                with closing(sqlite3.connect(copy)) as db:
                    yield db
        else:
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?immutable=1", uri=True)) as db:
                yield db
    except sqlite3.Error as error:
        raise OSError(f"DBを読めません: {error}") from error


# --- protobuf ---

def _message(data: object) -> _Fields | None:
    """1階層だけ解釈する。形が合わなければ None。"""
    if not isinstance(data, bytes):
        return None
    fields: _Fields = {}
    at = 0
    try:
        while at < len(data):
            tag, at = _varint(data, at)
            number, wire = tag >> 3, tag & 7
            if wire == 0:
                value, at = _varint(data, at)
            elif wire in (1, 2, 5):
                size = 8 if wire == 1 else 4
                if wire == 2:
                    size, at = _varint(data, at)
                value, at = data[at:at + size], at + size
            else:
                return None
            if not number or at > len(data):
                return None
            fields.setdefault(number, []).append(value)
    except IndexError:
        return None
    return fields


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7


def _child(fields: _Fields, number: int) -> _Fields:
    return _message(fields.get(number, [None])[0]) or {}


def _number(fields: _Fields, number: int) -> int:
    value = fields.get(number, [0])[0]
    return value if isinstance(value, int) else -1


def _text(fields: _Fields, number: int) -> str:
    value = fields.get(number, [b""])[0]
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else ""


def _time(fields: _Fields) -> str:
    seconds, nanos = _number(fields, 1), _number(fields, 2)
    if not 0 < seconds < 1 << 33 or not 0 <= nanos < 10**9:
        return ""
    moment = datetime.fromtimestamp(seconds, timezone.utc)
    return f"{moment:%Y-%m-%dT%H:%M:%S}.{nanos // 10**6:03}Z"


def _tokens(usage: _Fields) -> tuple[int, int, int, int] | None:
    """通常入力、キャッシュ作成、キャッシュ読込、出力。通常入力はキャッシュの分を含まない。"""
    values = tuple(_number(usage, number) for number in (2, 4, 5, 3))
    return values if min(values) >= 0 and any(values) else None


def _models(rows: Iterator[bytes]) -> dict[str, str]:
    """応答ID -> モデル名。再試行した応答では、試行ごとにIDが分かれる。"""
    found = {}
    for data in rows:
        call = _child(_message(data) or {}, 1)
        attempts = [_child(_message(value) or {}, 2) for value in call.get(17, [])]
        for usage in (_child(call, 4), *attempts):
            for number in (7, 11):
                found[_text(usage, number)] = _text(call, 19)
    return found


def _folder(uri: str) -> str:
    """file URI をパスにする。ほかの形は場所として扱わない。"""
    if not uri.startswith("file://"):
        return ""
    path = unquote(uri[len("file://"):])
    if _DRIVE.match(path):
        return path[1:]
    return path if path.startswith("/") else f"//{path}"
