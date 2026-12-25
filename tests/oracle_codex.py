"""製品コードを使わない Codex の検算。ログを直接集計し、台帳と応答ごとに比べる。

使い方: python tests/oracle_codex.py CODEX_HOME LEDGER
CODEX_HOME に state_5.sqlite があれば、Codex 自身のスレッドごとの集計とも比べる。
"""

import json
import sqlite3
import sys
from collections import Counter
from compression import zstd
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

COLUMNS = ("input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens")


def split(usage):
    cached, written = usage["cached_input_tokens"], usage.get("cache_write_input_tokens") or 0
    return usage["input_tokens"] - cached - written, written, cached, usage["output_tokens"]


def scan(path):
    """(スレッドID, 記録, 旧形式の行, 自動承認の写し)。行の先頭だけでなく全体を解釈する。"""
    data = path.read_bytes()
    if path.suffix == ".zst":
        data = zstd.decompress(data)
    thread, records, counts, copies, totals = None, {}, {}, {}, []
    for number, line in enumerate(data.split(b"\n"), 1):
        if b"token" not in line and b"session_meta" not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        body = row["payload"]
        if row["type"] == "session_meta" and thread is None:
            thread = body["id"]
        elif row["type"] == "token_usage_record":
            records[body["response_id"]] = split(body["usage"])
        elif row["type"] == "event_msg" and body["type"] == "token_count" and body.get("info"):
            total, last = body["info"]["total_token_usage"], body["info"]["last_token_usage"]
            if (totals and totals[-1] != total) or (not totals and total == last):
                counts[f"codex:{path.name.removesuffix('.zst')}:{number}"] = split(last)
            totals.append(total)
        elif row["type"] == "event_msg" and body["type"] == "raw_response_completed" and body.get("guardian"):
            copies[body["response_id"]] = split(body["token_usage"])
    return thread, records, counts, copies


def from_logs(root):
    """応答ID -> 使用量 と、スレッドID -> 総量。"""
    files = {p.name.removesuffix(".zst"): p for folder in ("archived_sessions", "sessions")
             for p in (Path(root) / folder).rglob("rollout-*.jsonl*")}
    usage, copies, threads, repeated = {}, {}, Counter(), 0
    if len(files) < 50:  # テストの小さなログでは、プロセスの起動のほうが遅い
        scanned = [scan(path) for path in files.values()]
    else:
        with ProcessPoolExecutor(6) as pool:
            scanned = list(pool.map(scan, files.values(), chunksize=8))
    for thread, records, counts, copied in scanned:
        found = records or counts
        repeated += len(found.keys() & usage.keys())
        usage.update(found)
        copies.update(copied)
        threads[thread] += sum(map(sum, found.values()))
    usage.update({f"guardian:{key}": value for key, value in copies.items() if key not in usage})
    return usage, threads, repeated


def from_ledger(path):
    db = sqlite3.connect(path)
    try:
        return {row[0]: row[1:] for row in db.execute(
            f"""SELECT r.id, {", ".join(COLUMNS)} FROM response r JOIN source_file f ON f.id = r.file_id
                WHERE f.source = 'codex'""")}
    finally:
        db.close()


def compare_threads(root, threads):
    path = Path(root) / "state_5.sqlite"
    if not path.exists():
        return
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        known = dict(db.execute("SELECT id, tokens_used FROM threads"))
    finally:
        db.close()
    both = {key: value - known[key] for key, value in threads.items() if value and key in known}
    more, less = ([v for v in both.values() if sign * v > 0] for sign in (1, -1))
    print(f"スレッド: 照合 {len(both):,} / 一致 {len(both) - len(more) - len(less):,}"
          f" / ログが多い {len(more):,}({sum(more):,}) / ログが少ない {len(less):,}({sum(less):,})")


def main(root, ledger):
    expected, threads, repeated = from_logs(root)
    actual = from_ledger(ledger)
    print(f"応答 {len(expected):,} / ファイルをまたぐ重複 {repeated:,}")
    for index, name in enumerate(COLUMNS):
        a, b = (sum(v[index] for v in d.values()) for d in (expected, actual))
        print(f"{name}: ログ {a:,} / 台帳 {b:,} / 差 {b - a:,}")
    wrong = [k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)]
    print(f"一致しない応答: {len(wrong):,}")
    compare_threads(root, threads)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
