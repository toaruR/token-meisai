"""製品コードを使わない検算。ログを直接集計し、台帳と応答ごとに比べる。

使い方: python tests/oracle.py LOGS LEDGER
実行中のログは増え続けるので、LOGS には写しを渡す。
"""

import json
import sqlite3
import sys
from pathlib import Path

FIELDS = (
    ("input_tokens", "input_tokens"),
    ("cache_creation_input_tokens", "cache_creation_tokens"),
    ("cache_read_input_tokens", "cache_read_tokens"),
    ("output_tokens", "output_tokens"),
)


def from_logs(root):
    """応答ID -> 使用量。写しどうしで値が食い違う応答IDも返す。"""
    usage, conflicts, rows = {}, set(), 0
    for path in Path(root).rglob("*.jsonl"):
        in_file = {}
        for line in path.read_bytes().split(b"\n"):
            if b'"usage"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            message = row.get("message")
            if row.get("type") != "assistant" or not message.get("usage"):
                continue
            if message.get("model") == "<synthetic>":
                continue
            rows += 1
            in_file[message.get("id") or row["uuid"]] = tuple(
                message["usage"].get(source) or 0 for source, _ in FIELDS
            )
        for key, value in in_file.items():
            if usage.setdefault(key, value) != value:
                conflicts.add(key)
    return usage, conflicts, rows


def from_ledger(path):
    columns = ", ".join(column for _, column in FIELDS)
    db = sqlite3.connect(path)
    try:
        return {row[0]: row[1:] for row in db.execute(f"SELECT id, {columns} FROM response")}
    finally:
        db.close()


def main(logs, ledger):
    expected, conflicts, rows = from_logs(logs)
    actual = from_ledger(ledger)
    print(f"使用量のある行 {rows:,} / 応答 {len(expected):,} / 写しの食い違い {len(conflicts):,}")
    for index, (name, _) in enumerate(FIELDS):
        a = sum(v[index] for v in expected.values())
        b = sum(v[index] for v in actual.values())
        print(f"{name}: ログ {a:,} / 台帳 {b:,} / 差 {b - a:,}")
    a, b = (sum(map(sum, d.values())) for d in (expected, actual))
    print(f"総計: ログ {a:,} / 台帳 {b:,} / 差 {b - a:,}")
    wrong = [k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)]
    print(f"一致しない応答: {len(wrong):,}")
    return 1 if wrong or conflicts else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
