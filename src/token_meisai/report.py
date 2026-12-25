"""台帳の集計と、ツリー・JSON・明細の表示。"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field, fields
from datetime import date, datetime, timedelta, timezone

from . import flow, project, rules
from .ledger import Ledger

FILTERS = {
    "skill": "r.skill",
    "model": "r.model",
    "agent": "r.agent",
    "session": "r.session_id",
}
SOURCES = {"claude": "Claude Code", "codex": "Codex", "antigravity": "Antigravity"}
# 人が付けた目的との一致: 道具 -> (LLMの一致, 規則の一致, 採点した依頼, LLMの一致率の95%信頼区間)。
# 採点し直したら書き換える(設計書の10.1と13.8)。ない道具は「未測定」と出す。
ACCURACY = {"claude": (19, 10, 20, (75, 100)), "codex": (14, 8, 19, (49, 91))}
MAX_SESSIONS = 10  # ツリーの1つの枝に並べる作業の数。残りは1行にまとめる


class ReportError(Exception):
    pass


@dataclass
class Usage:
    responses: int = 0
    input: int = 0
    creation: int = 0  # 通常時のキャッシュ作成
    reload_input: int = 0  # 開始時と再構築時の通常入力(キャッシュ作成が記録されない道具だけ)
    reload_creation: int = 0  # 開始時と再構築時のキャッシュ作成
    reread: int = 0  # キャッシュ読込
    output: int = 0

    @property
    def work(self) -> int:
        return self.input + self.creation + self.output

    @property
    def reload(self) -> int:
        return self.reload_input + self.reload_creation

    @property
    def total(self) -> int:
        return self.work + self.reload + self.reread

    def __iadd__(self, other: Usage) -> Usage:
        for item in fields(self):
            setattr(self, item.name, getattr(self, item.name) + getattr(other, item.name))
        return self

    def as_json(self) -> dict[str, int]:
        return {
            "responses": self.responses,
            "work_tokens": self.work,
            "reload_tokens": self.reload,
            "reread_tokens": self.reread,
            "total_tokens": self.total,
            "input_tokens": self.input + self.reload_input,
            "cache_creation_tokens": self.creation + self.reload_creation,
            "cache_read_tokens": self.reread,
            "output_tokens": self.output,
        }


@dataclass
class Node:
    name: str
    usage: Usage = field(default_factory=Usage)
    children: dict[str, Node] = field(default_factory=dict)
    session: str | None = None

    def child(self, key: str, name: str | None = None) -> Node:
        return self.children.setdefault(key, Node(name if name is not None else key))

    def sorted(self) -> list[Node]:
        """作業分の多い順。第1階層の未分類は最後に置く。"""
        return sorted(
            self.children.values(),
            key=lambda n: (n.name == rules.UNKNOWN, -n.usage.work, -n.usage.total, n.name, n.session or ""),
        )


@dataclass
class Scope:
    root: str
    project_id: int
    since: date | None = None
    until: date | None = None
    filters: dict[str, str] = field(default_factory=dict)
    where: str = ""
    params: list[object] = field(default_factory=list)

    @property
    def period(self) -> tuple[datetime | None, datetime | None]:
        """端末の時間帯で両端の日を含む。終わりは翌日の0時(含まない)。"""
        return (
            _midnight(self.since) if self.since else None,
            _midnight(self.until + timedelta(days=1)) if self.until else None,
        )


@dataclass
class Report:
    scope: Scope
    tree: Node
    methods: dict[str, Usage]
    sources: dict[str, Usage]
    first: str | None
    last: str | None
    stale: int
    classify_tokens: int  # これまでのLLM分類で、このプロジェクトのために使った量
    cursor_sessions: int | None = 0


def make_scope(
    ledger: Ledger, path: str, since: date | None, until: date | None, filters: dict[str, str | None]
) -> Scope:
    if since and until and since > until:
        raise ReportError("--since が --until より後になっています")
    roots = [row[0] for row in ledger.db.execute("SELECT root FROM project")]
    root = project.resolve(path, roots)
    row = ledger.db.execute(
        "SELECT id, root FROM project WHERE key = ?", (project.key(root),)).fetchone()
    if row is None:
        raise ReportError(f"台帳に記録のないプロジェクトです: {root}\n一覧は meisai projects で確認できます")
    scope = Scope(row[1], row[0], since, until, {k: v for k, v in filters.items() if v})
    conditions, scope.params = ["d.project_id = ?"], [row[0]]
    start, end = scope.period
    if start:
        conditions.append("r.ts >= ?")
        scope.params.append(_utc(start))
    if end:
        conditions.append("r.ts < ?")
        scope.params.append(_utc(end))
    for name, value in scope.filters.items():
        if name == "tool":
            conditions.append(
                "EXISTS (SELECT 1 FROM response_tool t WHERE t.response_id = r.id AND t.name GLOB ?)")
        elif name == "source":
            conditions.append("f.source = ?")
        else:
            conditions.append(f"{FILTERS[name]} GLOB ?")
        scope.params.append(value)
    scope.where = " AND ".join(conditions)
    return scope


_FROM = f"""FROM response r
  JOIN folder d ON d.id = r.folder_id
  JOIN source_file f ON f.id = r.file_id
  LEFT JOIN session s ON s.id = r.session_id
  LEFT JOIN outcome o ON o.flow = {flow.KEY} AND o.method = (
    SELECT method FROM outcome WHERE flow = {flow.KEY}
    ORDER BY CASE method WHEN 'manual' THEN 0 WHEN 'llm' THEN 1 ELSE 2 END LIMIT 1)"""
_TITLE = "COALESCE(s.custom_title, s.ai_title, s.agent_name)"
# Codex と Antigravity はキャッシュ作成を記録しないので、通常入力を積み直しに数える(設計書 13.4)。
_RELOADS = "f.source <> 'claude' AND r.state <> 'normal'"
# Usage の列の順(responses を除く)
_USAGE = (
    f"CASE WHEN {_RELOADS} THEN 0 ELSE r.input_tokens END",
    "CASE r.state WHEN 'normal' THEN r.cache_creation_tokens ELSE 0 END",
    f"CASE WHEN {_RELOADS} THEN r.input_tokens ELSE 0 END",
    "CASE r.state WHEN 'normal' THEN 0 ELSE r.cache_creation_tokens END",
    "r.cache_read_tokens",
    "r.output_tokens",
)


def build(ledger: Ledger, scope: Scope) -> Report:
    sums = ", ".join(f"SUM({part})" for part in _USAGE)
    rows = ledger.db.execute(
        f"""SELECT o.purpose, r.action, o.method, f.source, r.session_id, {_TITLE}, COUNT(*), {sums}, MIN(r.ts), MAX(r.ts),
                   SUM(r.rules_version <> ?)
            {_FROM} WHERE {scope.where}
            GROUP BY o.purpose, r.action, o.method, f.source, r.session_id""",
        [rules.VERSION, *scope.params],
    ).fetchall()
    spent = ledger.db.execute(
        """SELECT COALESCE(SUM(input_tokens + cache_creation_tokens + cache_read_tokens + output_tokens), 0)
           FROM llm_run JOIN project p ON p.id = project_id WHERE p.root = ?""", (scope.root,)).fetchone()[0]
    report = Report(scope, Node("合計"), {}, {}, None, None, 0, spent)
    untitled = _untitled_names(ledger, {r[4] for r in rows if not r[5]})
    for purpose, action, method, source, session, title, *numbers, first, last, stale in rows:
        usage = Usage(*numbers)
        branch = report.tree.child(purpose)
        action_node = branch.child(action)
        work = action_node.child(session, title or untitled[session])
        work.session = session
        for node in (report.tree, branch, action_node, work):
            node.usage += usage
        by_method = report.methods.setdefault("none" if purpose == rules.UNKNOWN else method, Usage())
        by_method += usage
        by_source = report.sources.setdefault(source, Usage())
        by_source += usage
        report.first = min(report.first or first, first)
        report.last = max(report.last or last, last)
        report.stale += stale
    return report


def _untitled_names(ledger: Ledger, sessions: set[str]) -> dict[str, str]:
    names = {}
    for session in sessions:
        first = ledger.db.execute(
            "SELECT MIN(ts) FROM response WHERE session_id = ?", (session,)).fetchone()[0]
        names[session] = f"無題({_local(first)})"
    return names


# --- 明細 ---

def parse_branch(text: str) -> tuple[str | None, str | None]:
    """「実装・修正」「実装・修正/書く」のほか、「書く」だけなら、どの目的のものも含む。"""
    top, _, leaf = text.strip("/").partition("/")
    if top in rules.PURPOSES and (not leaf or leaf in rules.ACTIONS):
        return top, leaf or None
    if not leaf and top in rules.ACTIONS:
        return None, top
    raise ReportError(f"枝がありません: {text}\n「実装・修正」「実装・修正/書く」「書く」のように指定します"
                      f"\n  目的: {'、'.join(rules.PURPOSES)}\n  したこと: {'、'.join(rules.ACTIONS)}")


def details(ledger: Ledger, scope: Scope, branch: tuple[str | None, str | None]) -> list[dict[str, object]]:
    """枝に含まれる応答を、作業分の多い順に返す。"""
    chosen = [(column, value) for column, value in zip(("o.purpose", "r.action"), branch) if value]
    condition = "".join(f" AND {column} = ?" for column, _ in chosen)
    rows = ledger.db.execute(
        f"""SELECT r.id, r.ts, o.purpose, o.method, o.reason, r.action, r.rule, r.session_id, {_TITLE}, r.turn_id,
                   r.model, r.agent, r.skill, r.state, f.source, f.path, r.line_no, f.present,
                   (SELECT group_concat(name, char(10)) FROM
                     (SELECT DISTINCT name FROM response_tool WHERE response_id = r.id ORDER BY name)),
                   {", ".join(_USAGE)}
            {_FROM} WHERE {scope.where}{condition}""",
        [*scope.params, *(value for _, value in chosen)],
    ).fetchall()
    result = []
    for row in rows:
        usage = Usage(1, *row[19:])
        result.append({
            "id": row[0], "timestamp": row[1], "purpose": row[2], "method": row[3], "reason": row[4],
            "action": row[5], "rule": row[6],
            "session_id": row[7], "work": row[8], "turn_id": row[9], "model": row[10],
            "agent": row[11], "skill": row[12], "state": row[13], "source": row[14],
            "file": row[15], "line": row[16],
            "file_exists": bool(row[17]), "tools": row[18].split("\n") if row[18] else [],
            **{k: v for k, v in usage.as_json().items() if k != "responses"},
        })
    return sorted(result, key=lambda r: (-r["work_tokens"], r["timestamp"], r["id"]))


# --- 表示 ---

def as_json(report: Report, depth: int) -> dict[str, object]:
    def convert(node: Node, level: int) -> dict[str, object]:
        data: dict[str, object] = {"name": node.name, **node.usage.as_json()}
        if node.session is not None:
            data["session_id"] = node.session
        if level < depth:
            data["children"] = [convert(child, level + 1) for child in node.sorted()]
        return data

    scope = report.scope
    return {
        "project": scope.root,
        "since": scope.since.isoformat() if scope.since else None,
        "until": scope.until.isoformat() if scope.until else None,
        "filters": scope.filters,
        "first_response": report.first,
        "last_response": report.last,
        "measured": convert(report.tree, 0),
        "methods": {name: usage.as_json() for name, usage in sorted(report.methods.items())},
        "sources": {name: usage.as_json() for name, usage in sorted(report.sources.items())},
        "outdated_rule_responses": report.stale,
        "classify_tokens": report.classify_tokens,
        "unknown": {"cursor_sessions": report.cursor_sessions},
    }


def as_text(report: Report, depth: int) -> str:
    scope, total = report.scope, report.tree.usage
    lines: list[tuple[str, Usage | None]] = []

    def walk(node: Node, prefix: str, level: int) -> None:
        children: list[Node] = node.sorted()
        if level == 3 and len(children) > MAX_SESSIONS + 1:
            rest = Node(f"ほか{len(children) - MAX_SESSIONS}件")
            for child in children[MAX_SESSIONS:]:
                rest.usage += child.usage
            children = [*children[:MAX_SESSIONS], rest]
        for index, child in enumerate(children):
            last = index == len(children) - 1
            lines.append((prefix + ("└─ " if last else "├─ ") + _one_line(child.name), child.usage))
            if level < depth:
                walk(child, prefix + ("   " if last else "│  "), level + 1)

    walk(report.tree, "", 1)
    lines.append(("合計(実測)", total))
    width = min(max(_width(text) for text, _ in lines), 60)
    start = scope.since.isoformat() if scope.since else _local(report.first)[:10]
    end = scope.until.isoformat() if scope.until else _local(report.last)[:10]
    out = [f"{scope.root}  {start}..{end}"]
    if scope.filters:
        out.append("絞り込み: " + "、".join(f"{k}={v}" for k, v in scope.filters.items()))
    out += ["", f"{_pad('', width)}  {_left('作業分', 9)}  {'':>4}  {_left('積み直し', 9)}  {_left('再読込', 9)}"]
    for text, usage in lines:
        share = f"{usage.work / total.work:.0%}" if total.work else "-"
        out.append(f"{_pad(text, width)}  {short(usage.work):>9}  {share:>4}"
                   f"  {short(usage.reload):>9}  {short(usage.reread):>9}")
    out += ["", f"総計 {total.total:,}トークン / {total.responses:,}応答"]
    if total.work:
        shares = [(label, report.methods.get(key, Usage()).work) for key, label in
                  (("llm", "LLM"), ("manual", "手動"), ("rule", "規則で推測"), ("none", "未分類"))]
        out.append("目的の決め方(作業分): " + "・".join(
            f"{label} {value / total.work:.1%}" for label, value in shares if value))
        if report.sources.keys() != {"claude"}:
            out.append("使った道具(作業分): " + "・".join(
                f"{title} {report.sources[key].work / total.work:.1%}"
                for key, title in SOURCES.items() if key in report.sources))
    if report.stale:
        out.append(f"古い規則で分類: {report.stale:,}応答(元ログが残っていないため更新できません)")
    if report.classify_tokens:
        out.append(f"分類に使った量: {report.classify_tokens:,}トークン(合計に含みません)")
    if report.cursor_sessions is None:
        out.append("不明: Cursor のデータを読めませんでした(合計に含みません)")
    elif report.cursor_sessions:
        out.append(f"不明: Cursor {report.cursor_sessions:,}セッション(合計に含みません)")
    return "\n".join(out)


_METHODS = {"rule": "規則", "llm": "LLM", "manual": "手動"}
_REASONS = {"written": "書いたもの", "decided": "設計や計画の操作", "previous": "前の依頼から引き継ぎ",
            "activity": "したこと", "none": "手がかりなし"}


def details_text(rows: list[dict[str, object]], limit: int) -> str:
    out = []
    for row in rows[:limit] if limit else rows:
        source = f"{row['file']}:{row['line']}" + ("" if row["file_exists"] else "(削除済み)")
        out += [
            f"{_local(row['timestamp'])}  {row['purpose']}/{row['action']}",
            f"  目的の根拠: {_one_line(_REASONS.get(row['reason'], row['reason']))}({_METHODS[row['method']]})",
            f"  作業分 {row['work_tokens']:,} / 積み直し {row['reload_tokens']:,} / 再読込 {row['reread_tokens']:,}",
            f"  作業: {_one_line(row['work'] or '無題')}",
            f"  ツール: {', '.join(row['tools']) or 'なし'}",
            f"  {source}",
        ]
    shown = min(limit or len(rows), len(rows))
    out.append(f"{len(rows):,}応答のうち、作業分の多い{shown:,}件を表示" if shown < len(rows)
               else f"{len(rows):,}応答")
    return "\n".join(out)


def short(value: int) -> str:
    # 四捨五入で 1000K にならないよう、境目は少し手前に置く。
    if value >= 999_950:
        return f"{value / 1_000_000:,.1f}M"
    return f"{value / 1_000:.1f}K" if value >= 1_000 else str(value)


def _midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day).astimezone()


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _local(ts: str | None) -> str:
    try:
        return datetime.fromisoformat(ts or "").astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return "日時不明"


def _one_line(text: str) -> str:
    # 端末の制御文字を含むタイトルで表示を乱されないようにする。
    return "".join(c if c.isprintable() else " " for c in text)


def _width(text: str) -> int:
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1
               for c in text)


def _pad(text: str, width: int) -> str:
    if _width(text) > width:
        while _width(text) > width - 1:
            text = text[:-1]
        text += "…"
    return text + " " * (width - _width(text))


def _left(text: str, width: int) -> str:
    return " " * (width - _width(text)) + text
