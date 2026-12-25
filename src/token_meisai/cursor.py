"""Cursor のセッション数を数える。使用量はログに残らないため「不明」として件数だけを示す。"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from . import project


def default_db() -> Path | None:
    base = os.environ.get("APPDATA")
    return Path(base) / "Cursor/User/globalStorage/state.vscdb" if base else None


def count_sessions(db_path: Path | None, root: str, since_ms: int | None, until_ms: int | None) -> int | None:
    """期間と重なるセッションの数。DB はあるのに読めなければ None。"""
    if db_path is None or not db_path.is_file():
        return 0
    try:
        db = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1)
        try:
            db.execute("PRAGMA query_only = ON")
            rows = db.execute(
                """SELECT value FROM composerHeaders
                   WHERE COALESCE(isSubagent, 0) = 0
                     AND (?1 IS NULL OR COALESCE(lastUpdatedAt, createdAt) >= ?1)
                     AND (?2 IS NULL OR createdAt < ?2)""",
                (since_ms, until_ms),
            ).fetchall()
        finally:
            db.close()
    except sqlite3.Error:
        return None
    folders = [folder for (value,) in rows if (folder := _folder(value))]
    target = project.key(root)
    return sum(project.key(project.resolve(folder, [root])) == target for folder in folders)


def _folder(value: str | bytes) -> str | None:
    try:
        header = json.loads(value)
        if header.get("isDraft") or header.get("isEphemeral"):
            return None
        if (header.get("agentLocation") or {}).get("type", "local") != "local":
            return None
        uri = (header.get("workspaceIdentifier") or {}).get("uri") or {}
        folder = uri.get("fsPath") if uri.get("scheme", "file") == "file" else None
    except (ValueError, TypeError, AttributeError):
        return None
    return folder if isinstance(folder, str) and folder else None
