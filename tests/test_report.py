import contextlib
import io
import json
import random
import sqlite3
import unittest
from datetime import date, datetime
from unittest import mock

from helpers import LedgerCase, assistant, human

import oracle
from token_meisai import cli, cursor, report, rules
from token_meisai.ledger import SCHEMA_VERSION, verify


def tool(rid, name, data, usage=(1, 2, 3, 4), **extra):
    row = assistant(rid, usage, tools=[(f"t-{rid}", name)], **extra)
    row["message"]["content"][0]["input"] = data
    return row


class ReportCase(LedgerCase):
    def setUp(self):
        super().setUp()
        self.app = self.temp / "app"
        (self.app / ".git").mkdir(parents=True)
        (self.app / "src").mkdir()

    def build(self, since=None, until=None, **filters):
        return report.build(self.ledger, self.scope(since, until, **filters))

    def scope(self, since=None, until=None, **filters):
        return report.make_scope(self.ledger, str(self.app), since, until, filters)

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main([*args, "--logs", str(self.logs), "--ledger", str(self.path)])
        return code, out.getvalue(), err.getvalue()


class TreeTest(ReportCase):
    def test_children_add_up_at_every_level(self):
        rng = random.Random(1)
        tools = [("Read", {}), ("Edit", {"file_path": "a.py"}), ("Edit", {"file_path": "a.md"}),
                 ("Bash", {"command": "git push"}), ("Bash", {"command": "pytest"}), ("Odd", {})]
        for number in range(20):
            rows = [human("p")]
            for index in range(rng.randrange(1, 40)):
                name, data = rng.choice(tools)
                usage = tuple(rng.randrange(60_000) for _ in range(4))
                rows.append(tool(f"m{number}-{index}", name, data, usage,
                                 cwd=self.app, session=f"s{number}"))
            self.write(f"{number}.jsonl", rows)
        self.collect()
        result = self.build()

        def check(node):
            if node.children:
                total = report.Usage()
                for child in node.children.values():
                    total += child.usage
                    check(child)
                self.assertEqual(total, node.usage)

        check(result.tree)
        by_method = report.Usage()
        for usage in result.methods.values():
            by_method += usage
        self.assertEqual(by_method, result.tree.usage)
        expected = [sum(v) for v in zip(*oracle.from_logs(self.logs)[0].values())]
        usage = result.tree.usage
        self.assertEqual([usage.input, usage.creation + usage.reload, usage.reread, usage.output], expected)
        self.assertEqual(usage.total, sum(expected))
        self.assertGreater(usage.reload, 0)
        self.assertGreater(usage.creation, 0)

        # 明細は、どの枝でもツリーと同じ合計になる。
        for top, branch in result.tree.children.items():
            for leaf, node in [(None, branch), *branch.children.items()]:
                rows = report.details(self.ledger, self.scope(), (top, leaf))
                self.assertEqual(sum(r["total_tokens"] for r in rows), node.usage.total)

    def test_reload_is_separate_from_work(self):
        self.write("a.jsonl", [
            human("p"),
            tool("m1", "Read", {}, (1, 50_000, 0, 5), cwd=self.app),
            tool("m2", "Read", {}, (1, 300, 50_000, 5), cwd=self.app),
            tool("m3", "Read", {}, (1, 51_000, 0, 5), cwd=self.app),
        ])
        self.collect()
        usage = self.build().tree.usage
        self.assertEqual((usage.work, usage.reload, usage.reread), (318, 101_000, 50_000))

    def test_period_uses_local_days_and_includes_both_ends(self):
        def at(day, hour, minute):
            moment = datetime(2026, 3, day, hour, minute).astimezone()
            return report._utc(moment)

        self.write("a.jsonl", [
            assistant("before", ts=at(1, 23, 59), cwd=self.app),
            assistant("first", ts=at(2, 0, 0), cwd=self.app),
            assistant("last", ts=at(3, 23, 59), cwd=self.app),
            assistant("after", ts=at(4, 0, 0), cwd=self.app),
        ])
        self.collect()
        rows = report.details(self.ledger, self.scope(date(2026, 3, 2), date(2026, 3, 3)), (None, None))
        self.assertEqual({r["id"] for r in rows}, {"first", "last"})
        with self.assertRaises(report.ReportError):
            self.scope(date(2026, 3, 3), date(2026, 3, 2))

    def test_filters(self):
        self.write("a.jsonl", [
            tool("m1", "Read", {}, cwd=self.app, attributionSkill="docs"),
            tool("m2", "mcp__x__y", {}, cwd=self.app, model="claude-b"),
            assistant("m3", cwd=self.app, attributionAgent="Explore", session="s2"),
        ])
        self.collect()
        for filters, count in (({"tool": "mcp__*"}, 1), ({"skill": "docs"}, 1), ({"model": "claude-*"}, 3),
                               ({"model": "claude-b"}, 1), ({"agent": "Explore"}, 1), ({"session": "s2"}, 1),
                               ({"tool": "Read", "model": "claude-b"}, 0)):
            with self.subTest(filters=filters):
                self.assertEqual(self.build(**filters).tree.usage.responses, count)

    def test_title_choice_and_same_titles_stay_apart(self):
        rows = [assistant("m1", cwd=self.app), assistant("m2", cwd=self.app, session="s2"),
                assistant("m3", cwd=self.app, session="s3")]
        for session in ("s1", "s2"):
            rows.append({"type": "ai-title", "aiTitle": "同じ名前", "sessionId": session})
        rows.append({"type": "custom-title", "customTitle": "変更後", "sessionId": "s2"})
        rows.append({"type": "ai-title", "aiTitle": "同じ名前", "sessionId": "s3"})
        self.write("a.jsonl", rows)
        self.collect()
        works = self.build().tree.children["未分類"].children["判定不能"].children
        self.assertEqual(sorted(n.name for n in works.values()), ["同じ名前", "同じ名前", "変更後"])


class CliTest(ReportCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(cursor, "default_db", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.write("a.jsonl", [
            human("p"), tool("m1", "Edit", {"file_path": "a.py"}, (1, 2, 3, 4), cwd=self.app),
            tool("m2", "Odd", {}, (10, 0, 0, 0), cwd=self.app / "src"),
        ])

    def test_tree_json_and_show(self):
        code, text, _ = self.run_cli(str(self.app), "--depth", "3")
        self.assertEqual(code, 0)
        self.assertIn("実装・修正", text)
        self.assertIn("総計 20トークン / 2応答", text)

        code, text, _ = self.run_cli(str(self.app), "--json", "--depth", "3")
        data = json.loads(text)
        self.assertEqual(data["measured"]["total_tokens"], 20)
        self.assertEqual(data["measured"]["children"][0]["children"][0]["children"][0]["session_id"], "s1")

        code, text, _ = self.run_cli("show", "実装・修正", str(self.app))
        self.assertIn(f"{self.logs / 'a.jsonl'}:2", text)
        code, text, _ = self.run_cli("show", "実装・修正/判定不能", str(self.app), "--json")
        self.assertEqual([r["id"] for r in json.loads(text)["responses"]], ["m2"])

    def test_errors_exit_with_2(self):
        self.assertEqual(self.run_cli(str(self.temp / "nowhere"))[0], 2)
        self.assertEqual(self.run_cli("show", "ない枝", str(self.app))[0], 2)

    def test_empty_period(self):
        code, text, _ = self.run_cli(str(self.app), "--until", "2000-01-01")
        self.assertEqual(code, 0)
        self.assertIn("総計 0トークン / 0応答", text)

    def test_no_network_or_subprocess(self):
        blocked = AssertionError("外部への接続やプログラムの起動は禁止")
        with mock.patch("builtins.input", side_effect=EOFError), \
                mock.patch("socket.socket", side_effect=blocked), \
                mock.patch("subprocess.Popen", side_effect=blocked), \
                mock.patch("os.system", side_effect=blocked):
            for args in ([str(self.app)], ["show", "実装・修正", str(self.app)], ["collect"], ["projects"], ["verify"],
                         ["classify", str(self.app)], ["classify", "--all"], ["gui", "--no-open"]):
                with self.subTest(args=args):
                    self.assertEqual(self.run_cli(*args)[0], 0)

    def test_gui_writes_one_file_with_the_same_totals(self):
        self.write("b.jsonl", [{"type": "ai-title", "sessionId": "s2", "aiTitle": "</script><b>題"},
                               tool("m3", "Read", {}, (5, 6, 7, 8), cwd=self.app, sessionId="s2")])
        with mock.patch("webbrowser.open", return_value=True) as opened:
            code, text, _ = self.run_cli("gui")
        page = self.path.with_name("report.html")
        self.assertEqual((code, opened.call_args.args), (0, (page.resolve().as_uri(),)))
        html = page.read_text(encoding="utf-8")
        self.assertEqual(html.count("</script>"), 2)  # データと本体。題名で増えない
        self.assertNotIn("://", html.split('type="application/json">')[0])
        data = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
        self.assertIn("</script><b>題", data["works"])
        total = self.build().tree.usage
        self.assertEqual([sum(row[n] for row in data["rows"]) for n in range(7, 11)],
                         [total.responses, total.work, total.reload, total.reread])
        for name in rules.PURPOSES:
            self.assertIn(f'"{name}": ', html.split("const COLOR = ")[1].split(";")[0])


class LabelStoreTest(ReportCase):
    def kinds(self):
        return {r[0]: r[1:] for r in self.rows("SELECT id, action, rule, clue FROM response")}

    def test_new_rules_relabel_only_surviving_logs(self):
        gone = self.write("gone.jsonl", [tool("old", "Read", {}, cwd=self.app)])
        self.write("kept.jsonl", [tool("new", "Read", {}, cwd=self.app)])
        self.collect()
        gone.unlink()
        with mock.patch.object(rules, "VERSION", rules.VERSION + 1), \
                mock.patch.object(rules, "classify_tool", return_value=rules.Label(rules.TEST, "x")):
            self.assertEqual(self.collect().read, 1)
            self.assertEqual(self.build().stale, 1)
        self.assertEqual({k: v[0] for k, v in self.kinds().items()}, {"old": "読む・調べる", "new": "確かめる"})

    def downgrade(self, version):
        db = self.ledger.db
        labels = db.execute("SELECT id, rule FROM response").fetchall()
        db.execute("ALTER TABLE source_file DROP COLUMN source")
        for column in ("action", "rule", "clue"):
            db.execute(f"ALTER TABLE response DROP COLUMN {column}")
        db.execute("DROP TABLE outcome")
        db.execute("DROP TABLE llm_run")
        if version == 1:
            for table in ("source_file", "response"):
                db.execute(f"ALTER TABLE {table} DROP COLUMN rules_version")
        else:
            db.execute("UPDATE source_file SET rules_version = 1")
            db.execute("CREATE TABLE label (response_id, method, purpose, rule)")
            db.executemany("INSERT INTO label VALUES (?, 'rule', '実装/新規・変更', ?)", labels)
        db.execute(f"PRAGMA user_version = {version}")
        self.ledger.close()

    def test_old_ledgers_are_backed_up_and_migrated(self):
        for version in (1, 2):
            with self.subTest(version=version):
                gone = self.write("gone.jsonl", [tool("old", "Edit", {"file_path": "a.py"}, cwd=self.app)])
                self.write("a.jsonl", [tool("m1", "Edit", {"file_path": "a.py"}, cwd=self.app)])
                self.collect()
                before = self.kinds()
                gone.unlink()
                self.downgrade(version)
                self.ledger = self.open(self.path)
                self.assertEqual(self.rows("PRAGMA user_version"), [(SCHEMA_VERSION,)])
                copy = sqlite3.connect(self.temp / f"ledger.db.v{version}.bak")
                self.assertEqual(copy.execute("SELECT COUNT(*) FROM response").fetchone(), (2,))
                copy.close()
                self.collect()
                expected = before if version == 2 else {**before, "old": (rules.NO_ACTION, None, None)}
                self.assertEqual(self.kinds(), expected)
                self.assertTrue(verify(self.ledger, self.logs).ok)

    def test_merged_outcomes_are_renamed_without_judging_again(self):
        self.write("a.jsonl", [tool("m1", "Edit", {"file_path": "a.py"}, cwd=self.app)])
        self.collect()
        self.ledger.db.executemany("INSERT INTO outcome VALUES (?, 'llm', ?, '理由', 'z')",
                                   [("a", "実装"), ("b", "検証・修正"), ("c", "調査")])
        self.ledger.db.execute("ALTER TABLE source_file DROP COLUMN source")
        self.ledger.db.execute("PRAGMA user_version = 3")
        self.ledger.close()
        self.ledger = self.open(self.path)
        self.assertEqual(self.rows("SELECT flow, purpose FROM outcome WHERE method = 'llm' ORDER BY flow"),
                         [("a", "実装・修正"), ("b", "実装・修正"), ("c", "調査")])
        self.assertTrue((self.temp / "ledger.db.v3.bak").exists())


class CursorTest(ReportCase):
    def test_counts_only_sessions_of_the_project(self):
        path = self.temp / "state.vscdb"
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE composerHeaders (value, createdAt, lastUpdatedAt, isSubagent)")
        here = {"workspaceIdentifier": {"uri": {"scheme": "file", "fsPath": str(self.app / "src")}}}
        other = {"workspaceIdentifier": {"uri": {"scheme": "file", "fsPath": str(self.temp / "b")}}}
        for value, created, updated, sub in (
            (here, 100, 200, 0), (here, 100, None, 0), (here, 100, 200, 1), (other, 100, 200, 0),
            ({**here, "isDraft": True}, 100, 200, 0),
            ({**here, "agentLocation": {"type": "cloud"}}, 100, 200, 0), ({}, 100, 200, 0),
        ):
            db.execute("INSERT INTO composerHeaders VALUES (?, ?, ?, ?)",
                       (json.dumps(value), created, updated, sub))
        db.commit()
        db.close()
        root = str(self.app)
        self.assertEqual(cursor.count_sessions(path, root, None, None), 2)
        self.assertEqual(cursor.count_sessions(path, root, 150, None), 1)
        self.assertEqual(cursor.count_sessions(path, root, None, 100), 0)
        self.assertEqual(cursor.count_sessions(self.temp / "none", root, None, None), 0)
        path.write_bytes(b"broken" * 1000)
        self.assertIsNone(cursor.count_sessions(path, root, None, None))


class FormatTest(unittest.TestCase):
    def test_short_numbers_and_width(self):
        self.assertEqual([report.short(v) for v in (0, 999, 1000, 999_949, 999_950, 12_345_678)],
                         ["0", "999", "1.0K", "999.9K", "1.0M", "12.3M"])
        self.assertEqual(report._width(report._pad("日本語の長い名前", 9)), 9)
        self.assertEqual(report._one_line("a\x1b[31m\nb"), "a [31m b")


if __name__ == "__main__":
    unittest.main()
