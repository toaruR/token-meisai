"""LLM分類に渡す抜粋を、元ログから作る。返す文字列は、秘密情報を伏せて短く切ってある。"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from . import claude_log, codex_log

REQUEST_CHARS = 300
REPORT_CHARS = 250
COMMIT_CHARS = 260
NAME_CHARS = 120
MAX_FILES = 8
MAX_COMMITS = 3
MAX_AGENTS = 5

_HIDDEN = re.compile(
    r"<(system-reminder|browser_instructions?|ide_\w+|local-command-\w+)\b[^>]*>.*?</\1>", re.S)
_RELAYED = re.compile(r"<message\b[^>]*\bfrom=\"human\"[^>]*>(.*?)</message>", re.S)
_AMBIENT = re.compile(r"<(in-app-browser-context)\b[^>]*>.*?</\1>", re.S)
_DELEGATED = re.compile(r"<(?:realtime|codex)_delegation>.*?<input>(.*?)</input>", re.S)
_SKILL_LINK = re.compile(r"\[(\$[\w:-]+)\]\([^)]*\)")
_CODEX_ROWS = (b'"session_meta"', b'"turn_context"', b'"UserMessage"', b'"AgentMessage"', b'"CommandExecution"',
               b'"FileChange"', b'"function_call"', b'"custom_tool_call"')
_COMMAND_TAG = re.compile(r"</?command-(?:message|name|args)>")
_COMMIT = re.compile(r"\bgit\b[^\n|;&]*?\bcommit\b.*", re.S)
_SECRETS = re.compile(
    r"sk-[\w-]{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|xox[abprs]-[\w-]{10,}"
    r"|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]+|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*-----|$)", re.S)
_NAMED_SECRET = re.compile(
    r"(?i)\b([\w-]*(?:password|passwd|secret|api[_-]?key|access[_-]?token|bearer))"
    r"(['\"]?\s*[:= ]\s*['\"]?)([\w+/.~-]{12,})")
# 値だと分かる書き方なら、短くても伏せる。
_PASSWORD = re.compile(r"(?i)(password|passwd|pwd|パスワード|passphrase)(['\"`]?\s*[:=：＝]\s*)([^\s,、。|]{4,})")
_IP = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\w|\.\d)|\bip(?:-\d{1,3}){4}\b"
                 r"|(?<![\w:])(?:[0-9a-fA-F]{1,4}:){4,7}[0-9a-fA-F]{1,4}(?![\w:])")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_HOME = re.compile(r"(?i)([\\/](?:Users|home)[\\/]+)[^\\/\s\"'`]+")
_USER = Path.home().name


@dataclass
class Excerpt:
    request: str = ""
    report: str = ""
    files: list[str] = field(default_factory=list)
    commits: list[str] = field(default_factory=list)
    agents: list[str] = field(default_factory=list)


def redact(text: str) -> str:
    text = _NAMED_SECRET.sub(r"\1\2[伏せ字]", _SECRETS.sub("[伏せ字]", text))
    text = _PASSWORD.sub(r"\1\2[伏せ字]", text)
    if len(_USER) >= 4:  # リポジトリの持ち主など、フォルダ以外に出る名前
        text = re.sub(re.escape(_USER), "me", text, flags=re.I)
    return _HOME.sub(r"\1me", _IP.sub("[IP]", _EMAIL.sub("[メール]", text)))


def cut(text: object, limit: int) -> str:
    # 切り詰める前に伏せる。先に切ると、途中で切れた秘密情報が残るため。
    text = redact(str(text).strip())
    return text if len(text) <= limit else text[:limit] + "…"


def read(path: Path, flows: Mapping[str, str], found: dict[str, Excerpt]) -> None:
    """flows は 応答ID -> 流れ。流れごとの抜粋を found に足す。"""
    subagent = claude_log.is_subagent(path)
    wanted = set(flows.values())
    with open(path, "rb") as handle:
        for raw in handle:
            if raw.startswith(claude_log.SKIP_PREFIX):
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            message = row.get("message") if isinstance(row, dict) else None
            if not isinstance(message, dict):
                continue
            if row.get("type") == "user" and not subagent:
                key = claude_log.turn_id(row)
                if key in wanted:
                    excerpt = found.setdefault(key, Excerpt())
                    excerpt.request = excerpt.request or cut(_visible(message.get("content")), REQUEST_CHARS)
            elif row.get("type") == "assistant":
                key = flows.get(message.get("id") or row.get("uuid"))
                if key:
                    _add(found.setdefault(key, Excerpt()), message.get("content"), subagent)


def read_codex(path: Path, wanted: Collection[str], found: dict[str, Excerpt]) -> None:
    """Codex の依頼は、ターンIDで見分ける。サブエージェントなどの発言は使わない。"""
    roots: dict[str, str] = {}
    source = turn = None
    for raw in codex_log.lines(path):
        head = raw[:codex_log.HEAD]
        if not any(word in head for word in _CODEX_ROWS):
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        data = row.get("payload") if isinstance(row, dict) else None
        if not isinstance(data, dict):
            continue
        kind = row.get("type")
        if kind == "session_meta":
            source = source or data.get("thread_source") or "user"
            if source == "guardian_review":
                return
        elif kind == "turn_context":
            turn = data.get("turn_id")
            roots[turn] = data.get("root_turn_id") or turn
        elif kind == "response_item" or data.get("type") == "item_completed":
            own = data.get("turn_id") or turn
            key = roots.get(own, own)
            if key not in wanted:
                continue
            excerpt = found.setdefault(key, Excerpt())
            item = data.get("item") if kind != "response_item" else None
            if isinstance(item, dict) and item.get("type") in ("UserMessage", "AgentMessage"):
                if key == own and source != "subagent":
                    text = _joined(item.get("content"))
                    if item["type"] == "AgentMessage":
                        excerpt.report = cut(text, REPORT_CHARS) or excerpt.report
                    else:
                        excerpt.request = excerpt.request or cut(_codex_request(text), REQUEST_CHARS)
                continue
            for _, tool, given in codex_log.called(data) if item is None else codex_log.done(item):
                given = given if isinstance(given, dict) else {}
                if tool == "apply_patch":
                    _append(excerpt.files, given.get("file_path"), NAME_CHARS, MAX_FILES)
                elif tool == "spawn_agent":
                    _append(excerpt.agents, given.get("task_name"), NAME_CHARS, MAX_AGENTS)
                elif commit := _COMMIT.search(str(given.get("command") or "")):
                    _append(excerpt.commits, commit[0], COMMIT_CHARS, MAX_COMMITS)


def _codex_request(text: str) -> str:
    """アプリが添えた前置きを外し、人の書いた部分を残す。"""
    text = _AMBIENT.sub("", text)
    if match := _DELEGATED.search(text):
        text = match[1]
    before, marker, after = text.rpartition("\n## My request")
    if marker:
        after = after.partition("\n")[2].strip()
        # 貼り付けた文章だけなら、その見出しを使う。
        text = after or "\n".join(re.findall(r'^## "(.+?)":', before, re.M)) or before
    return _SKILL_LINK.sub(r"\1", text).strip()


def _add(excerpt: Excerpt, content: object, subagent: bool) -> None:
    for block in content if isinstance(content, list) else ():
        if not isinstance(block, dict):
            continue
        text, data = block.get("text"), block.get("input")
        if block.get("type") == "text" and isinstance(text, str) and text.strip() and not subagent:
            excerpt.report = cut(text, REPORT_CHARS)
        if block.get("type") != "tool_use" or not isinstance(data, dict):
            continue
        name, command = block.get("name"), data.get("command")
        if name in {"Edit", "Write", "MultiEdit", "NotebookEdit"}:
            _append(excerpt.files, data.get("file_path") or data.get("notebook_path"), NAME_CHARS, MAX_FILES)
        elif name in {"Agent", "Task"}:
            _append(excerpt.agents, data.get("description"), NAME_CHARS, MAX_AGENTS)
        elif isinstance(command, str) and (commit := _COMMIT.search(command)):
            _append(excerpt.commits, commit[0], COMMIT_CHARS, MAX_COMMITS)


def _append(items: list[str], value: object, chars: int, limit: int) -> None:
    if isinstance(value, str) and value and len(items) < limit:
        text = cut(value, chars)
        if text not in items:
            items.append(text)


def _joined(content: object) -> str:
    if isinstance(content, list):
        content = "\n".join(
            b["text"] for b in content if isinstance(b, dict) and isinstance(b.get("text"), str))
    return content if isinstance(content, str) else ""


def _visible(content: object) -> str:
    text = _HIDDEN.sub("", _joined(content)).strip()
    if text.startswith(("<wake", "<relay")):  # 中継された発言は、人の書いた部分だけを使う
        text = "\n".join(m.strip() for m in _RELAYED.findall(text)) or text
    return _COMMAND_TAG.sub(" ", text).strip()
