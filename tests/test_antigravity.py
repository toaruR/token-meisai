import io
import json
import os
import sqlite3
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout

from helpers import LedgerCase, assistant

import oracle_antigravity
from token_meisai import antigravity_log, cli, gui, rules
from token_meisai.ledger import LedgerError, verify


def varint(value):
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


def pb(*fields):
    """(項目番号, 値) の並びを protobuf にする。"""
    out = b""
    for key, value in fields:
        if isinstance(value, int):
            out += varint(key << 3) + varint(value)
        else:
            value = value.encode() if isinstance(value, str) else value
            out += varint(key << 3 | 2) + varint(len(value)) + value
    return out


def usage(rid, plain=100, cached=0, output=10, model=1018):
    return pb((1, model), (2, plain), (3, output), *([(5, cached)] if cached else []), (6, 24), (11, rid))


def at(second):
    return (1, pb((1, 1_767_225_600 + second), (2, 5_000_000)))  # 2026-01-01T00:00:00.005Z から


def user(second=0):
    return 14, pb(at(second))


def reply(rid, second=1, kind=15, **values):
    return kind, pb(at(second), (9, usage(rid, **values)))


def call(name, second=1, **given):
    return 132, pb(at(second), (4, pb((1, f"c-{name}-{second}"), (2, name), (3, json.dumps(given)))))


def generated(first, *attempts, model="gemini-test"):
    return pb((1, pb((4, first), *((17, pb((2, one))) for one in attempts), (19, model))))


class AntigravityTest(LedgerCase):
    def setUp(self):
        super().setUp()
        self.home = self.temp / "gemini"
        self.home.mkdir()

    def conversation(self, name, steps, generated=(), uri="file:///x", folder="antigravity"):
        path = self.home / folder / "conversations" / f"{name}.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE steps (idx INTEGER, step_type INTEGER, step_format INTEGER, metadata BLOB)")
            db.execute("CREATE TABLE gen_metadata (idx INTEGER, data BLOB)")
            db.execute("CREATE TABLE trajectory_metadata_blob (id TEXT, data BLOB)")
            db.executemany("INSERT INTO steps VALUES (?, ?, 0, ?)", [(i, *step) for i, step in enumerate(steps)])
            db.executemany("INSERT INTO gen_metadata VALUES (?, ?)", list(enumerate(generated)))
            db.execute("INSERT INTO trajectory_metadata_blob VALUES ('main', ?)",
                       (pb(at(0), *([(7, uri)] if uri else [])),))
        return path

    def summaries(self, *rows, folder="antigravity"):
        path = self.home / folder / "conversation_summaries.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE conversation_summaries
                          (conversation_id TEXT, title TEXT, parent_conversation_id TEXT, agent_name TEXT)""")
            db.executemany("INSERT INTO conversation_summaries VALUES (?, ?, ?, ?)", rows)

    def collect(self, check=True):
        result = self.ledger.collect(self.logs, antigravity=self.home)
        self.assertEqual(result.failed, [])
        if check:
            self.assertEqual(oracle_antigravity.from_logs(self.home)[0], oracle_antigravity.from_ledger(self.path))
            self.assertTrue(verify(self.ledger, self.logs, antigravity=self.home).ok)
        return result

    def run_cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = cli.main([*args, "--logs", str(self.logs), "--ledger", str(self.path)])
        return code, out.getvalue()

    def test_usage_comes_from_steps(self):
        self.conversation("c1", [user(), reply("r1", plain=100, cached=60, output=10)], [generated(usage("r1"))])
        self.collect()
        self.assertEqual(self.rows("""SELECT id, ts, session_id, turn_id, model, input_tokens, cache_creation_tokens,
                                      cache_read_tokens, output_tokens, state, line_no FROM response"""),
                         [("r1", "2026-01-01T00:00:01.005Z", "c1", "c1:0", "gemini-test", 100, 0, 60, 10, "start", 1)])

    def test_retries_count_each_attempt_once(self):
        # gen_metadata の先頭は、全試行の合計。
        self.conversation("c1", [user(), reply("r1", plain=100), reply("r2", 2, plain=200)],
                          [generated(usage("r1", plain=300, output=20), usage("r1", plain=100), usage("r2", plain=200))])
        self.collect()
        self.assertEqual(self.rows("SELECT id, input_tokens, model FROM response ORDER BY id"),
                         [("r1", 100, "gemini-test"), ("r2", 200, "gemini-test")])

    def test_side_calls_do_not_break_the_cache_state(self):
        self.conversation("c1", [
            user(), reply("r1", plain=50_000), reply("side", 2, kind=23, plain=30_000, model=1050),
            reply("r2", 3, plain=100, cached=50_000), reply("r3", 4, plain=50_000)])
        self.collect()
        self.assertEqual(self.rows("SELECT id, state, model FROM response ORDER BY ts"), [
            ("r1", "start", "antigravity-1018"), ("side", "normal", "antigravity-1050"),
            ("r2", "normal", "antigravity-1018"), ("r3", "rebuild", "antigravity-1018")])

    def test_unmetered_and_unknown_steps_are_reported(self):
        self.conversation("c1", [user(), reply("r1"), (15, pb(at(2))), (15, b"\xff"), (15, pb(at(3), (9, usage(""))))])
        result = self.collect(check=False)
        self.assertEqual((result.unmetered, self.ledger.bad_lines()), (1, 2))
        self.assertEqual(verify(self.ledger, self.logs, antigravity=self.home).unmetered, 1)

    def test_subagents_join_the_request_that_was_active(self):
        self.conversation("top", [user(0), reply("a", 1), user(10), reply("b", 11), user(30), reply("c", 31)])
        self.conversation("child", [user(12), reply("d", 13)], folder="antigravity-cli")
        self.conversation("grand", [user(14), reply("e", 15)])
        self.conversation("orphan", [user(16), reply("f", 17)])
        self.summaries(("grand", "", "child", ""), ("top", "題名", "", ""), ("orphan", "", "gone", "x"))
        self.summaries(("child", "子", "top", "worker"), folder="antigravity-cli")
        expected = [("a", "top", "top:0", None), ("b", "top", "top:2", None), ("c", "top", "top:4", None),
                    ("d", "top", "top:2", "worker"), ("e", "top", "top:2", "subagent"),
                    ("f", "orphan", "orphan:0", None)]
        for _ in range(2):  # 子だけを読み直しても、結び付きは変わらない
            self.collect()
            self.assertEqual(self.rows("SELECT id, session_id, turn_id, agent FROM response ORDER BY id"), expected)
            os.utime(self.home / "antigravity-cli" / "conversations" / "child.db", ns=(1, 1))
        self.assertEqual(self.rows("SELECT custom_title FROM session WHERE id = 'top'"), [("題名",)])

    def test_pending_writes_are_read_without_touching_the_folder(self):
        path = self.conversation("c1", [user(), reply("r1")])
        self.collect()
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA wal_autocheckpoint = 0")
            kind, data = reply("r2", 2)
            db.execute("INSERT INTO steps VALUES (2, ?, 0, ?)", (kind, data))
            db.commit()
            files = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in path.parent.iterdir()}
            self.assertIn(path.with_name("c1.db-wal"), files)
            self.assertEqual(self.collect().read, 1)
            self.assertEqual({p: (p.stat().st_size, p.stat().st_mtime_ns) for p in path.parent.iterdir()}, files)
        self.assertEqual(self.rows("SELECT id FROM response ORDER BY id"), [("r1",), ("r2",)])

    def test_reading_leaves_no_side_files(self):
        path = self.conversation("c1", [user(), reply("r1")])
        self.collect()
        self.assertEqual([p.name for p in path.parent.iterdir()], ["c1.db"])

    def test_responses_removed_from_a_conversation_stay(self):
        self.conversation("c1", [user(), reply("r1"), reply("r2", 2)])
        self.collect()
        self.conversation("c1", [user(), reply("r1")])
        self.collect(check=False)
        result = verify(self.ledger, self.logs, antigravity=self.home)
        self.assertEqual((result.ok, result.checked, result.ledger_only), (True, 1, 1))

    def test_folder_uri(self):
        for uri, expected in (("file:///d%3A/a%20b", "d:/a b"), ("file:///home/u", "/home/u"),
                              ("file://wsl.localhost/U/x", "//wsl.localhost/U/x"),
                              ("outside-of-project", ""), ("", "")):
            self.assertEqual(antigravity_log._folder(uri), expected)

    def test_broken_database_is_reported(self):
        self.conversation("c1", [user(), reply("r1")])
        bad = self.conversation("c2", [user(), reply("r2")])
        bad.write_bytes(b"x" * 5000)
        result = self.ledger.collect(self.logs, antigravity=self.home)
        self.assertEqual([path for path, _ in result.failed], [str(bad)])
        self.assertEqual(self.rows("SELECT id FROM response"), [("r1",)])

    def test_missing_folder_is_an_error(self):
        with self.assertRaises(LedgerError):
            self.ledger.collect(self.logs, antigravity=self.temp / "none")

    def test_actions_belong_to_the_response_before(self):
        self.conversation("c1", [
            user(), call("run_command", CommandLine="git commit"),  # 応答の前にあれば使わない
            reply("a", 1), call("view_file", 1, AbsolutePath="d:/x/a.py"),
            call("replace_file_content", 2, TargetFile="d:/x/a.py"),
            reply("b", 3), call("run_command", 3, CommandLine="Get-Content a | Out-Null", Cwd="d:/x"),
            reply("c", 4), call("call_mcp_tool", 4, ServerName="strict-goal", ToolName="loop_state"),
            reply("d", 5), call("run_command", 5, CommandLine="python -m pytest", Cwd="/home/u"), reply("e", 6)])
        self.collect()
        self.assertEqual(self.rows("SELECT id, action, rule FROM response ORDER BY id"), [
            ("a", "書く", "write.code"), ("b", "読む・調べる", "shell.read"), ("c", "段取り", "tool.manage"),
            ("d", "確かめる", "shell.test"), ("e", "確かめる", "inherit")])
        self.assertEqual(self.rows("SELECT name FROM response_tool ORDER BY response_id, name"), [
            ("replace_file_content",), ("view_file",), ("PowerShell",), ("mcp__strict-goal__loop_state",), ("Bash",)])

    def test_tool_rules(self):
        for name, action in (("grep_search", "読む・調べる"), ("search_web", "読む・調べる"),
                             ("browser_subagent", "確かめる"), ("invoke_subagent", "段取り"),
                             ("ask_question", "決める"), ("generate_image", "書く")):
            self.assertEqual(rules.classify_tool(name, {}).action, action, name)
        self.assertIsNone(rules.classify_tool("finish", {}))

    def test_own_records_are_not_products(self):
        brain = "C:\\Users\\u\\.gemini\\antigravity-ide\\brain\\id\\"
        for name, expected in (("implementation_plan.md", (rules.PLAN, "write.plan")),
                               ("task.md", (rules.MANAGE, "write.progress")),
                               ("walkthrough.md", (rules.MANAGE, "write.progress")),
                               ("travel_guide.md", (rules.DOCUMENT, "write.document")),
                               ("scratch\\check.py", None), ("scratch\\note.md", None), ("data.json", None)):
            label = rules.classify_path(brain + name)
            self.assertEqual(label and (label.kind, label.rule), expected, name)
        self.assertEqual(rules.classify_path("C:/Users/u/.gemini/config/mcp_config.json").rule, "write.code")

    def test_views_include_antigravity(self):
        app = self.temp / "app"
        app.mkdir()
        self.write("a.jsonl", [assistant("claude", cwd=app)])
        self.conversation("c1", [user(), reply("r1", plain=12_345), call("write_to_file", TargetFile="/x/a.py"),
                                 reply("r2", 2, plain=300, cached=12_000)], uri=app.as_uri())
        self.assertIn("Antigravityの応答: 2", self.run_cli("collect")[1])
        self.assertEqual(self.run_cli("verify")[0], 0)
        self.assertIn("Antigravity", self.run_cli(str(app))[1])
        code, text = self.run_cli(str(app), "--json", "--source", "antigravity")
        self.assertEqual(code, 0)
        # 開始時の入力は積み直しに数える
        total = json.loads(text)["measured"]
        self.assertEqual((total["work_tokens"], total["reload_tokens"], total["reread_tokens"]), (320, 12_345, 12_000))
        self.assertIn("2応答", self.run_cli("projects", "--source", "antigravity")[1])
        data = gui.collect(self.ledger)
        self.assertEqual(data["sources"][2], "Antigravity")
        self.assertIsNone(data["accuracy"][2])
        # 読まないときは、台帳にある分を差に数えない
        self.assertTrue(verify(self.ledger, self.logs).ok)

    def test_judging_is_not_offered(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["classify", "--all", "--source", "antigravity"])


if __name__ == "__main__":
    unittest.main()
