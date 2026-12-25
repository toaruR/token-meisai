"""ブラウザで見る画面を、1つのHTMLファイルに書き出す。サーバーは使わず、外部にも接続しない。"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import report, rules
from .ledger import Ledger

_TEMPLATE = Path(__file__).with_name("gui.html")
_SOURCES = tuple(report.SOURCES)
_METHODS = ("rule", "llm", "manual")


def collect(ledger: Ledger) -> dict[str, object]:
    """日、プロジェクト、目的、動作、作業、道具ごとの量。絞り込みは画面で行う。"""
    projects: dict[str | None, int] = {}
    sessions: dict[str, int] = {}
    titles: list[str] = []
    cells: dict[tuple[object, ...], list[int]] = {}
    for ts, root, purpose, action, method, source, session, title, *numbers in ledger.db.execute(
        f"""SELECT r.ts, p.root, o.purpose, r.action, o.method, f.source, r.session_id, {report._TITLE},
                   {", ".join(report._USAGE)}
            {report._FROM} LEFT JOIN project p ON p.id = d.project_id ORDER BY r.ts, r.id"""
    ):
        moment = report._local(ts)
        if session not in sessions:
            sessions[session] = len(titles)
            titles.append(report._one_line(title or f"無題({moment})"))
        usage = report.Usage(1, *numbers)
        key = (moment[:10], projects.setdefault(root, len(projects)), rules.PURPOSES.index(purpose),
               rules.ACTIONS.index(action), sessions[session], _METHODS.index(method), _SOURCES.index(source))
        cell = cells.setdefault(key, [0, 0, 0, 0])
        for index, value in enumerate((1, usage.work, usage.reload, usage.reread)):
            cell[index] += value
    return {
        "created": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
        "purposes": rules.PURPOSES, "actions": rules.ACTIONS, "unknown": rules.UNKNOWN,
        "sources": list(report.SOURCES.values()), "accuracy": [report.ACCURACY.get(name) for name in _SOURCES],
        "projects": _names(list(projects)), "works": titles,
        "rows": [[*key, *cell] for key, cell in cells.items()],
    }


def _names(roots: list[str | None]) -> list[dict[str, str]]:
    """末尾のフォルダ名で表し、同じ名前があれば親のフォルダも付ける。"""
    parts = [(root or "").replace("\\", "/").strip("/").split("/") for root in roots]
    count = Counter(part[-1].lower() for part in parts)
    return [{"name": ("/".join(part[-2:]) if count[part[-1].lower()] > 1 else part[-1]) or "(フォルダ不明)",
             "root": root or ""} for part, root in zip(parts, roots)]


def write(ledger: Ledger, path: Path) -> None:
    # 「</script>」を含む作業名などで、データの外に出られないようにする。
    data = json.dumps(collect(ledger), ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data), encoding="utf-8")
