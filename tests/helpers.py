import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent / "src"), str(ROOT)]

from token_meisai.ledger import Ledger  # noqa: E402


def assistant(rid, usage=(1, 2, 3, 4), *, ts="2026-01-01T00:00:01Z", cwd="/x", session="s1",
              tools=(), model="claude-test", **extra):
    keys = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
    return {
        "type": "assistant", "uuid": f"u-{rid}-{len(tools)}", "timestamp": ts, "cwd": str(cwd),
        "sessionId": session,
        "message": {
            "id": rid, "model": model, "usage": dict(zip(keys, usage)),
            "content": [{"type": "tool_use", "id": i, "name": n, "input": {}} for i, n in tools],
        },
        **extra,
    }


def human(prompt, **extra):
    return {"type": "user", "promptId": prompt, "uuid": prompt, "timestamp": "2026-01-01T00:00:00Z",
            "origin": {"kind": "human"}, "message": {"content": "x"}, **extra}


class LedgerCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name).resolve()
        # 実際の Codex と Antigravity のログを読まない。
        env = mock.patch.dict(os.environ, {"CODEX_HOME": str(self.temp / "codex"),
                                           "ANTIGRAVITY_HOME": str(self.temp / "gemini")})
        env.start()
        self.addCleanup(env.stop)
        self.logs = self.temp / "logs"
        self.logs.mkdir()
        self.path = self.temp / "ledger.db"
        self.ledger = self.open(self.path)

    def open(self, path):
        ledger = Ledger(path)
        self.addCleanup(ledger.close)
        return ledger

    def write(self, name, rows, tail=b""):
        path = self.logs / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows) + tail)
        return path

    def collect(self):
        result = self.ledger.collect(self.logs)
        self.assertEqual(result.failed, [])
        return result

    def rows(self, sql, ledger=None):
        return (ledger or self.ledger).db.execute(sql).fetchall()
