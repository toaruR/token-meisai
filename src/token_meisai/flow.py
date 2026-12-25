"""依頼の流れから、何の成果のための作業かを規則で推測する。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from . import rules

# 成果物を書いた依頼で、数が並んだときの優先順。どちらも手がかりの名前で、成果の名前には infer で直す。
_PRODUCTS = ("実装", "文書", "仕様・設計")
_ACTIVITIES = ("運用", "検証・修正", "調査")

# 前の依頼で作ったものを届ける操作。それだけでは何の成果か分からない。
_DELIVERY = {"shell.git", "shell.release"}

# 依頼IDのない応答は、セッションごとに1つの流れとして扱う。SQL の応答の別名は r。
KEY = "COALESCE(r.turn_id, 'session:' || r.session_id)"


@dataclass
class Flow:
    key: str
    session: str
    steps: list[tuple[str | None, str, str | None]] = field(default_factory=list)  # 手がかり、動作、規則


@dataclass(frozen=True)
class Outcome:
    purpose: str
    reason: str


def group(rows: Iterable[tuple[str, str, str | None, str, str | None]]) -> list[Flow]:
    """日時順の (流れ, セッション, 手がかり, 動作, 規則) をまとめる。並びは流れの開始順。"""
    flows: dict[str, Flow] = {}
    for key, session, *step in rows:
        flows.setdefault(key, Flow(key, session)).steps.append(tuple(step))
    return list(flows.values())


def infer(flows: Iterable[Flow], decided: Mapping[str, str]) -> dict[str, Outcome]:
    """decided は LLM や人が決めた成果。規則の結果より優先して、次の依頼に引き継ぐ。"""
    result: dict[str, Outcome] = {}
    previous: dict[str, str] = {}
    for flow in flows:
        found = _judge(flow, previous.get(flow.session))
        found = result[flow.key] = replace(found, purpose=rules.MERGED.get(found.purpose, found.purpose))
        purpose = decided.get(flow.key, found.purpose)
        if purpose not in (rules.UNKNOWN, "管理"):
            previous[flow.session] = purpose
    return result


def _judge(flow: Flow, previous: str | None) -> Outcome:
    # 引き継いだ動作は、手がかりとして二重に数えない。
    steps = [s for s in flow.steps if s[0] and s[2] != "inherit"]
    written = _most((clue for clue, action, _ in steps if action == rules.WRITE), _PRODUCTS)
    if written:
        return Outcome(written, "written")
    clues = {clue for clue, _, _ in steps}
    if "仕様・設計" in clues:
        return Outcome("仕様・設計", "decided")
    names = {rule for _, _, rule in steps}
    delivers = bool(names & _DELIVERY) and "shell.setup" not in names
    if previous and (delivers or clues <= {"管理"}):
        return Outcome(previous, "previous")
    activity = _most((clue for clue, _, rule in steps if rule not in _DELIVERY), _ACTIVITIES)
    if activity:
        return Outcome(activity, "activity")
    if delivers:
        return Outcome("運用", "activity")
    return Outcome("管理", "activity") if clues else Outcome(rules.UNKNOWN, "none")


def _most(clues: Iterable[str | None], allowed: tuple[str, ...]) -> str | None:
    counts = Counter(clue for clue in clues if clue in allowed)
    return max(counts, key=lambda c: (counts[c], -allowed.index(c)), default=None)
