# /// script
# requires-python = ">=3.14"
# dependencies = ["openpyxl>=3.1"]
# ///
"""分類の評価に使う依頼を抜き出し、人が目的を付ける表を作る。外部には何も送らない。

使い方: uv run tools/evaluation_sample.py [--name NAME] [--count N] [--source codex] [--exclude PATH ...]

--name は出力の名前(既定は requests)、--count は抜き出す件数(既定は50)。
--source codex は、普段の台帳にあるCodexの依頼から選ぶ。LLMで判定済みの依頼だけを母数にするので、
採点のときに新しく送らずに済む。
--exclude は、決め方の調整に使ったプロジェクト。何度でも指定できる。
出力(会話の抜粋を含むので Git に入れない):
  evaluation/NAME.xlsx      人が目的を付ける表。判定結果は載せない
  evaluation/NAME-key.json  抜き出した依頼と重み。採点に使う
  evaluation/used.json      一度使った依頼。次の抜き出しから外す
"""

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from token_meisai import claude_log, codex_log, excerpt, llm, project, report  # noqa: E402
from token_meisai.ledger import Ledger, default_path  # noqa: E402

OUT = ROOT / "evaluation"
USED = OUT / "used.json"
NAME = "requests"
SHEET = "評価"
SEED = 20261226
BEFORE = 3
SKIP = "判断できない"
WORK = f"{report._USAGE[0]} + {report._USAGE[1]} + {report._USAGE[5]}"  # 作業分


def paths(name: str) -> tuple[Path, Path]:
    return OUT / f"{name}.xlsx", OUT / f"{name}-key.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--count", type=int, default=50, metavar="N")
    parser.add_argument("--source", choices=llm.SOURCES, default="claude")
    parser.add_argument("--exclude", action="append", default=[], metavar="PATH")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    table, key_file = paths(args.name)
    if table.exists() or key_file.exists():
        print(f"すでにあります。付けた目的を消さないため、上書きしません: {table}", file=sys.stderr)
        return 2
    used = json.loads(USED.read_text(encoding="utf-8")) if USED.exists() else []
    excluded = {project.key(str(Path(path).resolve())) for path in args.exclude}
    codex = args.source == "codex"
    with Ledger(default_path() if codex else ":memory:") as ledger:
        ledger.collect(claude_log.default_root(), codex=codex_log.default_root() if codex else None)
        known = {row[0] for row in ledger.db.execute("SELECT key FROM project")}
        if excluded - known:
            raise SystemExit(f"記録のないプロジェクト: {sorted(excluded - known)}")
        rows = ledger.db.execute(
            f"""SELECT r.turn_id, SUM({WORK}), p.key FROM response r
                JOIN folder d ON d.id = r.folder_id JOIN project p ON p.id = d.project_id
                JOIN source_file f ON f.id = r.file_id
                WHERE r.turn_id IS NOT NULL AND f.source = ?
                  AND (NOT ? OR r.turn_id IN (SELECT flow FROM outcome WHERE method = 'llm'))
                GROUP BY r.turn_id ORDER BY r.turn_id""", (args.source, codex)).fetchall()
        sizes = {flow: work for flow, work, key in rows if work and key not in excluded and flow not in used}
        weights = pick(sizes, args.count, random.Random(SEED))
        records = describe(ledger, list(weights), args.source)
    OUT.mkdir(exist_ok=True)
    write_book(table, records)
    key_file.write_text(json.dumps({
        "created": datetime.now().astimezone().isoformat(timespec="seconds"), "seed": SEED, "source": args.source,
        "population": len(sizes), "population_work": sum(sizes.values()),
        "excluded_projects": sorted(excluded), "excluded_used": len(used),
        "requests": [{"no": n, "flow": flow, "work": sizes[flow], "weight": weight}
                     for n, (flow, weight) in enumerate(weights.items(), 1)],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    USED.write_text(json.dumps([*used, *weights], indent=1), encoding="utf-8")
    print(f"{len(weights)}依頼を抜き出しました(母数 {len(sizes):,}依頼): {table}")
    return 0


def pick(sizes: dict[str, int], count: int, rng: random.Random) -> dict[str, float]:
    """作業分に比例した確率で選び、依頼 -> 代表する作業分 を返す。

    1つで1件分の間隔を超える大きな依頼は必ず選び、自分の分だけを代表させる。
    """
    rest, certain = dict(sizes), {}
    while True:
        step = sum(rest.values()) / (count - len(certain))
        large = [flow for flow, work in rest.items() if work >= step]
        if not large:
            break
        for flow in large:
            certain[flow] = float(rest.pop(flow))
    order = list(rest)
    rng.shuffle(order)
    chosen, position, target = {}, 0.0, rng.random() * step
    for flow in order:
        position += rest[flow]
        if position > target:
            chosen[flow] = step
            target += step
    result = list({**certain, **chosen}.items())
    rng.shuffle(result)  # 並びから依頼の大きさが分からないようにする
    return dict(result)


# --- 表の中身 ---

def describe(ledger: Ledger, flows: list[str], source: str) -> list[list[object]]:
    """LLM に渡すものと同じ抜粋を使う。"""
    names = dict(ledger.db.execute(
        """SELECT r.turn_id, COALESCE(s.custom_title, s.ai_title, s.agent_name, '無題') || char(10) || p.root
           FROM response r JOIN folder d ON d.id = r.folder_id JOIN project p ON p.id = d.project_id
           LEFT JOIN session s ON s.id = r.session_id
           WHERE r.turn_id IS NOT NULL GROUP BY r.turn_id"""))
    found: dict[str, list[object]] = {}
    for requests in llm._sessions(ledger, False, source):
        for index, request in enumerate(requests):
            if request.key not in flows:
                continue
            near = requests[max(0, index - BEFORE):index + 2]
            excerpts: dict[str, excerpt.Excerpt] = {}
            llm._read(near, excerpts)
            blank = excerpt.Excerpt()
            before = [short(excerpts.get(r.key, blank)) for r in requests[max(0, index - BEFORE):index]]
            after = [short(excerpts.get(r.key, blank)) for r in requests[index + 1:index + 2]]
            here = excerpts.get(request.key, blank)
            did = [f"{label}: {value}" for label, value in (
                ("書いた", "\n".join(here.files)), ("コミット", "\n".join(here.commits)),
                ("サブエージェント", "\n".join(here.agents)),
                ("動作", "、".join(f"{k} {v}" for k, v in request.actions.most_common(5)))) if value]
            found[request.key] = [
                here.request or "(依頼文なし)", "\n――\n".join(before) or "(最初の依頼)", "\n".join(did),
                here.report or "(報告なし)", "\n".join(after) or "(最後の依頼)", excerpt.cut(names[request.key], 200)]
    return [[number, None, None, None, *found[flow]] for number, flow in enumerate(flows, 1)]


def short(found: excerpt.Excerpt) -> str:
    lines = [f"「{excerpt.cut(found.request or '依頼文なし', 120)}」"]
    if found.files:
        lines.append("書いた: " + "、".join(f.replace("\\", "/").rsplit("/", 1)[-1] for f in found.files[:4]))
    if found.report:
        lines.append("→ " + excerpt.cut(found.report, 90).replace("\n", " "))
    return "\n".join(lines)


# --- 表の形 ---

FONT = "Yu Gothic"
HEADER = PatternFill("solid", fgColor="1F3A5F")
INPUT = PatternFill("solid", fgColor="FFF9DB")
DONE = PatternFill("solid", bgColor="DDF3E0")
LINE = Border(bottom=Side(style="thin", color="C9CED6"))
COLUMNS = [("No", 5), ("目的", 14), ("第2候補", 13), ("メモ", 18), ("この依頼", 44), ("前の流れ(古い順)", 48),
           ("この依頼でしたこと", 46), ("最後の報告", 42), ("次の依頼", 30), ("作業 / プロジェクト", 26)]


def write_book(path: Path, records: list[list[object]]) -> None:
    book = Workbook()
    write_guide(book.active, len(records))
    sheet = book.create_sheet(SHEET)
    for index, (title, width) in enumerate(COLUMNS, 1):
        cell = sheet.cell(1, index, title)
        cell.font, cell.fill = Font(name=FONT, size=10, bold=True, color="FFFFFF"), HEADER
        cell.alignment = Alignment(vertical="center")
        sheet.column_dimensions[cell.column_letter].width = width
    for row, values in enumerate(records, 2):
        for index, value in enumerate(values, 1):
            cell = sheet.cell(row, index)
            if isinstance(value, str):
                cell.value = ILLEGAL_CHARACTERS_RE.sub("", value)
                cell.data_type = "s"  # 「=」で始まる本文を数式にしない
            else:
                cell.value = value
            cell.font = Font(name=FONT, size=11 if index in (2, 5) else 9, bold=index == 2)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = LINE
            if index in (2, 3, 4):
                cell.fill = INPUT
        height = max(line_count(values[i], COLUMNS[i][1], 1.05 if i == 4 else 1.3) * (15 if i == 4 else 12.5)
                     for i in range(4, len(COLUMNS))) + 6
        sheet.row_dimensions[row].height = min(max(height, 45), 400)
    last = len(records) + 1
    for column, names in (("B", [*llm.MEANING, SKIP]), ("C", llm.MEANING)):
        choices = DataValidation(type="list", formula1='"' + ",".join(names) + '"', allow_blank=True,
                                 showErrorMessage=True, errorTitle="目的", error="一覧から選んでください")
        sheet.add_data_validation(choices)
        choices.add(f"{column}2:{column}{last}")
    sheet.conditional_formatting.add(f"A2:D{last}", FormulaRule(formula=['$B2<>""'], fill=DONE))
    sheet.freeze_panes = "F2"
    sheet.auto_filter.ref = f"A1:J{last}"
    book.save(path)


def line_count(text: object, width: int, rate: float) -> int:
    return sum(max(1, -(-sum(2 if ord(c) > 0x2E7F else 1 for c in line) // int(width * rate)))
               for line in str(text).split("\n"))


def write_guide(sheet, count: int) -> None:
    sheet.title = "はじめに"
    sheet.sheet_view.showGridLines = False
    for column, width in zip("ABC", (18, 60, 60)):
        sheet.column_dimensions[column].width = width
    rows = [
        ("title", "依頼の目的を付ける表"),
        ("text", "「評価」シートの黄色い列に記入します。必須は「目的」だけです。付けた行は緑になります。"),
        ("progress", "記入済み", f"=COUNTA({SHEET}!B2:B{count + 1})"),
        ("progress", "残り", f"={count}-B3"),
        ("blank",),
        ("head", "目的", "選ぶ場合", ""),
        *[("row", name, meaning, "") for name, meaning in llm.MEANING.items()],
        ("row", SKIP, "内容を思い出せない、材料が足りない。採点から外し、件数だけ数える", ""),
        ("blank",),
        ("head", "決め方", "", ""),
        ("text", "・「この依頼」が、何の成果のための作業だったかを、一連の流れから選びます。"),
        ("text", "・成果のための読解、テスト、コミット、テスト環境への反映は、その成果に含めます。"),
        ("text", "・「コミットして」「進めて」のような依頼は、前の流れの成果で選びます。"),
        ("text", "・機能の追加、不具合や性能の修正、動作の確認、試して測ることは、どれも「実装・修正」です。"),
        ("text", "・端末やツールの使い方、状態、不調の原因を調べるだけなら「調査」、設定や復旧まで行えば「運用」です。"),
        ("text", "・1つの依頼に複数の成果があれば、主なものを選び、もう1つを「第2候補」に書きます。"),
        ("blank",),
        ("head", "記入例", "", ""),
        ("row", "実装・修正", "「コミットして」 前の流れ: 検索機能を追加した", "第2候補: なし / メモ: なし"),
        ("blank",),
        ("head", "注意", "", ""),
        ("text", "・付け終わるまで、meisai の表示や判定結果は見ないでください。答えが引きずられます。"),
        ("text", "・会話の抜粋が入っています。人に渡したり、Gitに入れたりしないでください。"),
    ]
    for number, (kind, *values) in enumerate(rows, 1):
        for index, value in enumerate(values, 1):
            cell = sheet.cell(number, index, value)
            cell.font = Font(name=FONT, size=16 if kind == "title" else 10,
                             bold=kind in ("title", "head") or kind in ("row", "progress") and index == 1,
                             color="FFFFFF" if kind == "head" else "000000")
            cell.alignment = Alignment(vertical="center", horizontal="left" if kind == "progress" else None)
            if kind == "head":
                cell.fill = HEADER
            elif kind == "row":
                cell.border = LINE
        sheet.row_dimensions[number].height = 34 if kind == "title" else 20


if __name__ == "__main__":
    sys.exit(main())
