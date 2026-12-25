"""製品コードを使わない Antigravity の検算。DBを直接集計し、台帳と応答ごとに比べる。

使い方: python tests/oracle_antigravity.py GEMINI_HOME LEDGER
使用量は steps から数え、gen_metadata に残る試行ごとの値とも比べる。
"""

import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

COLUMNS = ("input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens")


def number(data, at):
    value = shift = 0
    while data[at] & 0x80:
        value |= (data[at] & 0x7F) << shift
        shift, at = shift + 7, at + 1
    return value | data[at] << shift, at + 1


def pairs(data):
    """(項目番号, 値) を順に返す。"""
    at = 0
    while at < len(data):
        tag, at = number(data, at)
        if tag & 7 == 0:
            value, at = number(data, at)
        else:
            size, at = {1: (8, at), 5: (4, at)}.get(tag & 7) or number(data, at)
            value, at = data[at:at + size], at + size
        yield tag >> 3, value


def pick(data, *path):
    """path の順にたどった、最初の値。"""
    for wanted in path:
        data = next((value for key, value in pairs(data) if key == wanted), None)
        if data is None:
            return None
    return data


def split(usage):
    return tuple(pick(usage, key) or 0 for key in (2, 4, 5, 3))


def scan(path):
    """(steps の 応答ID -> 使用量, 重複, gen_metadata の 応答ID -> 使用量, 使用量のない応答)"""
    steps, attempts, repeated, unmetered = {}, {}, 0, 0
    with tempfile.TemporaryDirectory() as folder:
        wal = Path(f"{path}-wal")
        if wal.exists() and wal.stat().st_size:
            copy = Path(folder) / path.name
            shutil.copyfile(path, copy)
            shutil.copyfile(wal, f"{copy}-wal")
            db = sqlite3.connect(copy)
        else:
            db = sqlite3.connect(f"{path.as_uri()}?immutable=1", uri=True)
        try:
            for kind, data in db.execute("SELECT step_type, metadata FROM steps"):
                usage = pick(data, 9) if data else None
                if usage is None:
                    unmetered += kind == 15 and data is not None
                    continue
                key = (pick(usage, 11) or pick(usage, 7)).decode()
                repeated += key in steps
                steps[key] = split(usage)
            for (data,) in db.execute("SELECT data FROM gen_metadata WHERE data IS NOT NULL"):
                for key, attempt in pairs(pick(data, 1) or b""):
                    usage = pick(attempt, 2) if key == 17 else None
                    response = usage and (pick(usage, 11) or pick(usage, 7))
                    if response:
                        attempts[response.decode()] = split(usage)
        finally:
            db.close()
    return steps, repeated, attempts, unmetered


def from_logs(root):
    usage, attempts, repeated, unmetered = {}, {}, 0, 0
    for folder in ("antigravity", "antigravity-cli", "antigravity-ide"):
        for path in (Path(root).resolve() / folder / "conversations").glob("*.db"):
            found, twice, tried, missing = scan(path)
            repeated += twice + len(found.keys() & usage.keys())
            unmetered += missing
            usage.update(found)
            attempts.update(tried)
    return usage, repeated, attempts, unmetered


def from_ledger(path):
    db = sqlite3.connect(path)
    try:
        return {row[0]: row[1:] for row in db.execute(
            f"""SELECT r.id, {", ".join(COLUMNS)} FROM response r JOIN source_file f ON f.id = r.file_id
                WHERE f.source = 'antigravity'""")}
    finally:
        db.close()


def main(root, ledger):
    expected, repeated, attempts, unmetered = from_logs(root)
    actual = from_ledger(ledger)
    print(f"応答 {len(expected):,} / 重複 {repeated:,} / 使用量のない応答 {unmetered:,}")
    for index, name in enumerate(COLUMNS):
        a, b = (sum(v[index] for v in d.values()) for d in (expected, actual))
        print(f"{name}: DB {a:,} / 台帳 {b:,} / 差 {b - a:,}")
    wrong = [k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)]
    print(f"一致しない応答: {len(wrong):,}")
    odd = [k for k, value in attempts.items() if actual.get(k) != value]
    print(f"gen_metadata の試行: 照合 {len(attempts):,} / 一致しない {len(odd):,}")
    return 1 if wrong or odd else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
