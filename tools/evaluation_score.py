# /// script
# requires-python = ">=3.14"
# dependencies = ["openpyxl>=3.1"]
# ///
"""人が付けた目的と、台帳の分類を比べる。

使い方: uv run tools/evaluation_score.py [--name NAME] [--judge]

--judge は、評価する依頼のうち未判定の分を LLM に送る。量を示し、確認してから送る。
"""

import argparse
import json
import sys
from collections import Counter

from openpyxl import load_workbook

from evaluation_sample import NAME, SHEET, SKIP, llm, paths
from token_meisai import claude_log, codex_log, rules
from token_meisai.ledger import Ledger, default_path

GOAL = 0.8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    table, key_file = paths(args.name)
    key = json.loads(key_file.read_text(encoding="utf-8"))
    requests, source = key["requests"], key.get("source", "claude")
    sheet = load_workbook(table, read_only=True)[SHEET]
    human = {row[0]: [rules.MERGED.get(name, name) for name in row[1:3]] for row in sheet.iter_rows(min_row=2, values_only=True) if row[1]}
    left = len(requests) - len(human)
    if left:  # 判定を見てから付けることがないよう、付け終わるまで結果を出さない
        print(f"目的を付けていない依頼が{left}件あります")
        return 1
    with Ledger(default_path()) as ledger:
        ledger.collect(claude_log.default_root(), codex=codex_log.default_root() if source == "codex" else None)
        if args.judge and not judge(ledger, {r["flow"] for r in requests}, source):
            return 1
        for method, title in (("rule", "規則"), ("llm", "LLM")):
            found = dict(ledger.db.execute("SELECT flow, purpose FROM outcome WHERE method = ?", (method,)))
            report(title, [(r, *human[r["no"]], found.get(r["flow"])) for r in requests])
    return 0


def judge(ledger: Ledger, flows: set[str], source: str) -> bool:
    batches = llm.plan(ledger, only=flows, source=source)
    count = sum(len(b.targets) for b in batches)
    if not count:
        return True
    print(f"未判定の{count}依頼を Anthropic に送ります(消費の目安 約{llm.estimate(batches):,}トークン)")
    try:
        answer = input("送りますか? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() not in {"y", "yes"}:
        print("送っていません")
        return False
    result = llm.send(ledger, batches)
    print(f"判定した依頼: {result.judged}件(消費 {result.tokens:,}トークン)")
    for reason in result.failed:
        print(f"判定できず: {reason}", file=sys.stderr)
    return not result.failed


def score(rows) -> tuple[float, float, int, float]:
    """(作業分で重み付けした一致率, 第2候補も認めた一致率, 一致した件数, 標準誤差)"""
    total = sum(r["weight"] for r, *_ in rows)
    first = sum(r["weight"] for r, one, _, got in rows if got == one) / total
    second = sum(r["weight"] for r, one, two, got in rows if got in (one, two)) / total
    error = sum((r["weight"] * ((got == one) - first)) ** 2 for r, one, _, got in rows) ** 0.5 / total
    return first, second, sum(got == one for _, one, _, got in rows), error


def report(title: str, rows) -> None:
    skipped = [row for row in rows if row[1] == SKIP]
    rows = [row for row in rows if row[1] != SKIP]
    missing = sum(row[3] is None for row in rows)
    print(f"\n## {title}")
    if missing or not rows:
        print(f"未判定の依頼が{missing}件あるため、採点しません" if missing else "採点できる依頼がありません")
        return
    first, second, matched, error = score(rows)
    print(f"一致率: {first:.1%}(誤差の目安 ±{1.96 * error:.1%}) → 目標 {GOAL:.0%} に"
          f"{'届いた' if first >= GOAL else '届かない'}")
    print(f"件数では {matched}/{len(rows)}、第2候補も認めると {second:.1%}、{SKIP} {len(skipped)}件")
    misses = Counter()
    numbers: dict[tuple[str, str], list[int]] = {}
    total = sum(r["weight"] for r, *_ in rows)
    for request, one, _, got in rows:
        if got != one:
            misses[one, got] += request["weight"] / total
            numbers.setdefault((one, got), []).append(request["no"])
    for (one, got), share in misses.most_common():
        print(f"  人 {one} → {got}: {share:.1%}(No. {'、'.join(map(str, numbers[one, got]))})")


if __name__ == "__main__":
    sys.exit(main())
