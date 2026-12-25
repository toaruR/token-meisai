"""作業フォルダからプロジェクトのルートを決める。"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

_DRIVE = re.compile(r"^[A-Za-z]:")


def clean(raw: str) -> str:
    """区切り文字をそろえる。大文字と小文字は残す。"""
    path = raw
    if path.startswith("\\\\?\\"):
        path = path[4:]
    if _DRIVE.match(path) or path.startswith("\\\\"):
        path = path.replace("\\", "/")
    stripped = path.rstrip("/")
    if _DRIVE.fullmatch(stripped):
        return stripped + "/"
    return stripped or ("/" if path else "")


def key(raw: str) -> str:
    """比較用の表記。Windows のパスだけ大文字と小文字を区別しない。"""
    path = clean(raw)
    return path.casefold() if _DRIVE.match(path) or path.startswith("//") else path


def resolve(cwd: str, known_roots: Iterable[str]) -> str:
    """プロジェクトのルートを返す。known_roots はフォルダが消えた場合の候補。"""
    path = clean(cwd)
    if not path:
        return ""
    local = _is_local(path)
    found = _git_root(path) if local else None
    if local and exists(path):
        return found or path
    # 消えたフォルダ。既知のプロジェクトと、残っている上位の Git のうち、深いほうを採る。
    target = key(path)
    candidates = [r for r in known_roots if r and _contains(key(r), target)]
    if found:
        candidates.append(found)
    return max(candidates, key=lambda r: len(key(r)), default=path)


def _contains(parent: str, child: str) -> bool:
    return child == parent or child.startswith(parent.rstrip("/") + "/")


def _is_local(path: str) -> bool:
    # WSL などのパスは調べない。Windows では別の場所を指し、停止中の WSL を起動するおそれもある。
    if path.startswith("//"):
        return False
    return Path(path).is_absolute()


def exists(path: str) -> bool:
    try:
        return Path(path).is_dir()
    except OSError:
        return False


def _git_root(path: str) -> str | None:
    start = Path(path)
    for folder in (start, *start.parents):
        git = folder / ".git"
        try:
            if git.is_dir():
                return clean(str(folder))
            if git.is_file():
                return clean(str(_worktree_main(git) or folder))
        except OSError:
            continue
    return None


def _worktree_main(git_file: Path) -> Path | None:
    """linked worktree なら元のリポジトリを返す。submodule なら None。"""
    text = git_file.read_text(encoding="utf-8", errors="replace").strip()
    if not text.startswith("gitdir:"):
        return None
    git_dir = (git_file.parent / text[len("gitdir:"):].strip()).resolve()
    if git_dir.parent.name != "worktrees":
        return None
    common = git_dir.parent.parent
    return common.parent if common.name == ".git" else common
