import io
import json
import unittest
from compression import zstd
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from helpers import LedgerCase, assistant, human

import oracle_codex
from token_meisai import cli, codex_log, excerpt, gui, llm
from token_meisai.ledger import LedgerError, verify


def usage(whole=100, cached=0, output=10):
    return {"input_tokens": whole, "cached_input_tokens": cached, "cache_write_input_tokens": 0,
            "output_tokens": output, "reasoning_output_tokens": 5, "total_tokens": whole + output}


def line(kind, payload, second=0):
    return {"timestamp": f"2026-01-01T00:00:{second:02}Z", "type": kind, "payload": payload}


def meta(thread="T1", cwd="/x", **extra):
    return line("session_meta", {"id": thread, "cwd": str(cwd), "originator": "Codex Desktop", **extra})


def context(turn="u1", root=None, cwd="/x", model="gpt-a"):
    return line("turn_context", {"turn_id": turn, "root_turn_id": root or turn, "cwd": str(cwd), "model": model})


def record(rid, use=None, turn="u1", root=None, model="gpt-b"):
    return line("token_usage_record", {"response_id": rid, "turn_id": turn, "root_turn_id": root or turn,
                                       "model": model, "usage": use or usage()}, 1)


def count(last, total=None):
    return line("event_msg", {"type": "token_count", "info": {
        "last_token_usage": last, "total_token_usage": total or last}}, 1)


def review(rid, turn="u1", use=None):
    return line("event_msg", {"type": "raw_response_completed", "response_id": rid,
                              "guardian": {"parent_turn_id": turn, "model": "review"},
                              "token_usage": use or usage()}, 1)


def called(name, text, kind="custom_tool_call"):
    return line("response_item", {"type": kind, "name": name, "call_id": f"c-{name}-{len(text)}",
                                  "input" if kind == "custom_tool_call" else "arguments": text})


def done(item_type, key, **item):
    return line("event_msg", {"type": "item_completed", "turn_id": "u1", "item": {"type": item_type, "id": key, **item}}, 1)


def shell(command):
    return done("CommandExecution", f"x-{len(command)}", command=["C:\\bin\\pwsh.exe"],
                parsed_cmd=[{"type": "unknown", "cmd": command}])


class CodexTest(LedgerCase):
    def setUp(self):
        super().setUp()
        self.codex = self.temp / "codex"
        self.codex.mkdir()

    def rollout(self, name, rows, folder="sessions/2026/01/01", tail=b""):
        path = self.codex / folder / f"rollout-{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows) + tail)
        return path

    def collect(self, check=True):
        result = self.ledger.collect(self.logs, codex=self.codex)
        self.assertEqual(result.failed, [])
        if check:
            self.assertEqual(oracle_codex.from_logs(self.codex)[0], oracle_codex.from_ledger(self.path))
            self.assertTrue(verify(self.ledger, self.logs, self.codex).ok)
        return result

    def ids(self):
        return [r[0] for r in self.rows("SELECT id FROM response ORDER BY id")]

    def test_records_are_split_without_adding_reasoning(self):
        self.rollout("a", [meta(), context(), record("r1", usage(100, 60, 10)), count(usage(100, 60, 10))])
        self.collect()
        self.assertEqual(self.rows("""SELECT id, session_id, turn_id, model, input_tokens, cache_creation_tokens,
                                      cache_read_tokens, output_tokens, line_no FROM response"""),
                         [("r1", "T1", "u1", "gpt-b", 40, 0, 60, 10, 3)])

    def test_fork_does_not_repeat_the_parent(self):
        self.rollout("a", [meta(), context(), record("r1")])
        # 分岐先の累計は分岐元の分を含む。2つ目の session_meta は分岐元のもの。
        self.rollout("b", [meta("T2", cwd="/y", forked_from_id="T1"), meta("T1"), context("u2", cwd="/y"),
                           record("r2", turn="u2"), count(usage(), usage(200, 0, 20))])
        self.collect()
        self.assertEqual(self.rows("SELECT id, session_id, turn_id FROM response ORDER BY id"),
                         [("r1", "T1", "u1"), ("r2", "T2", "u2")])

    def test_same_response_in_two_files_counts_once(self):
        self.rollout("a", [meta(), context(), record("r1")])
        self.rollout("b", [meta("T2"), context(), record("r1"), record("r2")])
        self.collect()
        self.assertEqual(self.ids(), ["r1", "r2"])

    def test_old_logs_use_token_count_and_skip_resends(self):
        self.rollout("a", [
            meta(), context(), line("event_msg", {"type": "token_count", "info": None}),
            count(usage(100)), count(usage(100)), count(usage(150, 100), usage(250, 100, 20))])
        self.collect()
        self.assertEqual(self.rows("SELECT id, model, input_tokens, cache_read_tokens, turn_id FROM response"),
                         [("codex:rollout-a.jsonl:4", "gpt-a", 100, 0, "u1"),
                          ("codex:rollout-a.jsonl:6", "gpt-a", 50, 100, "u1")])

    def test_inherited_total_without_a_response_is_not_counted(self):
        self.rollout("a", [meta(), context(), count(usage(100), usage(900, 0, 90))])
        self.collect()
        self.assertEqual(self.ids(), [])

    def test_file_that_gains_records_drops_token_counts(self):
        rows = [meta(), context(), called("shell_command", "{}", "function_call"), count(usage())]
        self.rollout("a", rows)
        self.collect()
        self.rollout("a", [*rows, record("r1"), count(usage(), usage(200, 0, 20))])
        self.collect()
        self.assertEqual(self.ids(), ["r1"])

    def test_compressed_and_archived_file_stays_the_same_file(self):
        path = self.rollout("a", [meta(), context(), record("r1"), count(usage())])
        self.collect()
        before = self.rows("SELECT id, ts, session_id, input_tokens, line_no FROM response")
        archived = self.codex / "archived_sessions" / f"{path.name}.zst"
        archived.parent.mkdir()
        archived.write_bytes(zstd.compress(path.read_bytes()))
        self.collect()  # 両方ある間は、元のファイルを読む
        self.assertEqual(self.rows("SELECT path FROM source_file"), [(str(path),)])
        path.unlink()
        self.assertEqual(self.collect().read, 1)
        self.assertEqual(self.rows("SELECT id, ts, session_id, input_tokens, line_no FROM response"), before)
        self.assertEqual(self.rows("SELECT path, present FROM source_file"), [(str(archived), 1)])
        self.assertEqual(self.collect().read, 0)

    def test_guardian_copy_counts_only_without_its_original(self):
        self.rollout("a", [meta(), context("u1", "root"), record("r1", root="root"), review("g1"), review("g2")])
        self.collect()
        self.assertEqual(self.ids(), ["guardian:g1", "guardian:g2", "r1"])
        self.rollout("b", [meta("G", thread_source="guardian_review"), context("u9", "root"),
                           record("g1", turn="u9", root="root")])
        self.collect()
        self.assertEqual(self.rows("SELECT id, agent, turn_id FROM response ORDER BY id"),
                         [("g1", "guardian", "root"), ("guardian:g2", "guardian", "root"), ("r1", None, "root")])

    def test_subagent_joins_the_root_request(self):
        self.rollout("b", [meta("S", thread_source="subagent", agent_role="worker"), context("u5", "u1"),
                           record("s1", turn="u5", root="u1")])
        self.collect()
        self.assertEqual(self.rows("SELECT turn_id, agent, session_id FROM response"), [("u1", "worker", "S")])

    def test_states_use_uncached_input(self):
        self.rollout("a", [meta(), context(), *(record(f"r{i}", usage(whole, cached)) for i, (whole, cached) in
                           enumerate([(30_000, 0), (60_000, 30_000), (70_000, 10_000), (71_000, 60_000)]))])
        self.collect()
        self.assertEqual([r[0] for r in self.rows("SELECT state FROM response ORDER BY id")],
                         ["start", "normal", "rebuild", "normal"])

    def test_folder_follows_the_turn(self):
        self.rollout("a", [meta(cwd="/x"), context("u1", cwd="/x"), record("r1"),
                           context("u2", cwd="/y"), record("r2", turn="u2")])
        self.collect()
        self.assertEqual(self.rows("""SELECT r.id, d.path FROM response r JOIN folder d ON d.id = r.folder_id
                                      ORDER BY r.id"""), [("r1", "/x"), ("r2", "/y")])

    def test_titles_come_from_the_index_even_when_the_log_is_unchanged(self):
        self.rollout("a", [meta(), context(), record("r1")])
        self.collect()
        (self.codex / "session_index.jsonl").write_text(
            '{"id":"T1","thread_name":"old"}\nbroken\n{"id":"T1","thread_name":"新しい名前"}\n', encoding="utf-8")
        self.assertEqual(self.collect().read, 0)
        self.assertEqual(self.rows("SELECT custom_title, entrypoint FROM session"),
                         [("新しい名前", "Codex Desktop")])

    def test_broken_lines_and_files_are_reported(self):
        bad = record("r2")
        bad["payload"]["usage"]["cached_input_tokens"] = 999  # 入力より多い
        self.rollout("a", [meta(), context(), record("r1"), bad],
                     tail=b'{"type":"token_usage_record",broken\n{"type":"token_usage_rec')
        self.collect(check=False)
        self.assertEqual((self.ids(), self.ledger.bad_lines()), (["r1"], 2))
        whole = zstd.compress(json.dumps(meta()).encode() * 50)
        for name, data in (("b", b"not zstd"), ("c", whole[:-5])):
            (self.codex / f"sessions/rollout-{name}.jsonl.zst").write_bytes(data)
        result = self.ledger.collect(self.logs, codex=self.codex)
        self.assertEqual(len(result.failed), 2)
        self.assertEqual(self.ids(), ["r1"])

    def test_no_conversation_text_is_stored(self):
        secret = "SECRET-BODY"
        self.rollout("a", [meta(base_instructions={"text": secret}), context(),
                           line("response_item", {"type": "message", "content": secret}), record("r1"),
                           shell(f"echo {secret}")])
        self.collect()
        self.assertNotIn(secret, "\n".join(self.ledger.db.iterdump()))

    def test_missing_folder_is_an_error(self):
        with self.assertRaises(LedgerError):
            self.ledger.collect(self.logs, codex=self.temp / "nowhere")

    def run_cli(self, *args):
        out = io.StringIO()
        # 送信の確認で、テストを動かしている端末の入力を待たない。
        with redirect_stdout(out), redirect_stderr(out), mock.patch("builtins.input", side_effect=EOFError):
            code = cli.main([*args, "--logs", str(self.logs), "--ledger", str(self.path)])
        return code, out.getvalue()

    def tools(self):
        return [r[0] for r in self.rows("SELECT name FROM response_tool ORDER BY name")]

    def test_actions_run_inside_exec_belong_to_the_response_before(self):
        self.rollout("a", [
            meta(), context(), called("exec", "text(...)"), record("r1"), shell("Get-Content a.py"),
            called("exec", "text(...)"), record("r2"), done("FileChange", "f", changes={"src/a.py": {}, "b.md": {}}),
            shell("$out = npm test"), called("wait", "{}", "function_call"), record("r3"),
            done("McpToolCall", "m", server="codex_app", tool="list_threads", arguments={}),
            done("Extension", "w", kind="web.search"), done("Extension", "z", kind="clock.sleep"),
            called("send_message", "{}", "function_call"), record("r4"), context("u2"), record("r5", turn="u2")])
        self.collect()
        self.assertEqual(self.rows("SELECT id, action FROM response ORDER BY id"), [
            ("r1", "読む・調べる"), ("r2", "書く"), ("r3", "読む・調べる"), ("r4", "段取り"), ("r5", "判定不能")])
        self.assertEqual(self.tools(), ["PowerShell", "PowerShell", "apply_patch", "apply_patch",
                                        "mcp__codex_app__list_threads", "send_message", "web.search"])

    def test_old_logs_have_actions_before_the_usage(self):
        patch = "*** Begin Patch\n*** Update File: docs/spec/x.md\n@@\n-a\n+b\n*** End Patch"
        self.rollout("a", [
            meta(), context(), called("shell_command", '{"command":"git push"}', "function_call"), count(usage(100)),
            called("apply_patch", patch), count(usage(100), usage(200, 0, 20))])
        self.collect()
        self.assertEqual(self.rows("SELECT action, clue FROM response ORDER BY line_no"),
                         [("Git・環境", "運用"), ("書く", "仕様・設計")])

    def test_subagents_and_reviews_share_the_first_session(self):
        self.rollout("a", [meta(session_id="T1"), context(), record("r1"), shell("ls")])
        self.rollout("b", [meta("S", session_id="T1", thread_source="subagent", agent_role="sg-verifier"),
                           context("u5", "u1"), record("s1", turn="u5", root="u1")])
        self.rollout("c", [meta("G", session_id="T1", thread_source="guardian_review"),
                           context("u6", "u1"), record("g1", turn="u6", root="u1")])
        self.collect()
        self.assertEqual(self.rows("SELECT id, session_id, turn_id, action FROM response ORDER BY id"), [
            ("g1", "T1", "u1", "段取り"), ("r1", "T1", "u1", "読む・調べる"), ("s1", "T1", "u1", "確かめる")])
        self.assertEqual(self.rows("SELECT flow, purpose FROM outcome"), [("u1", "実装・修正")])

    def test_views_split_by_source_and_judging_stays_with_claude(self):
        app, other = self.temp / "app", self.temp / "other"
        for folder in (app, other):
            (folder / ".git").mkdir(parents=True)
        self.write("a.jsonl", [human("p1"), assistant("m1", (1, 2, 3, 4), cwd=app)])
        self.rollout("a", [meta(cwd=app), context(cwd=app), record("r1", usage(100, 60, 10)), shell("ls"),
                           record("r2", usage(100, 60, 10))])
        self.rollout("b", [meta("T2", cwd=other), context("u2", cwd=other), record("r3", turn="u2")])

        def tree(*args):
            code, text = self.run_cli(str(app), "--json", *args)
            self.assertEqual(code, 0)
            return json.loads(text)

        both, claude, codex = tree(), tree("--source", "claude"), tree("--source", "codex")
        self.assertEqual({k: v["responses"] for k, v in both["sources"].items()}, {"claude": 1, "codex": 2})
        for key, value in both["measured"].items():
            if isinstance(value, int):
                self.assertEqual(value, claude["measured"][key] + codex["measured"][key])
        found = codex["measured"]  # 最初の応答の通常入力40は、積み直しに数える
        self.assertEqual([found[f"{k}_tokens"] for k in ("work", "reload", "reread", "input", "output", "total")],
                         [60, 40, 120, 80, 20, 220])
        self.assertIn("Codex", self.run_cli(str(app))[1])
        self.assertIn("other", self.run_cli("projects")[1])
        self.assertNotIn("other", self.run_cli("projects", "--source", "claude")[1])
        code, text = self.run_cli("show", "読む・調べる", str(app), "--json", "--source", "codex")
        self.assertEqual({r["id"]: r["source"] for r in json.loads(text)["responses"]}, {"r1": "codex", "r2": "codex"})

        data = gui.collect(self.ledger)
        self.assertEqual(len(data["accuracy"]), len(data["sources"]))
        rows = [r for r in data["rows"] if data["projects"][r[1]]["name"] == "app"]
        index = data["sources"].index("Codex")
        self.assertEqual([sum(r[i] for r in rows if r[6] == index) for i in (7, 8, 9, 10)], [2, 60, 40, 120])
        self.assertEqual([r.key for s in llm._sessions(self.ledger, True) for r in s], ["p1"])
        self.assertIn("1件", self.run_cli("classify", "--all")[1])
        self.assertEqual(self.run_cli("verify")[0], 0)

    def message(self, kind, text, turn="u1"):
        row = done(kind, f"{kind}-{len(text)}", content=[{"type": "text", "text": text}])
        row["payload"]["turn_id"] = turn
        return row

    def items(self, batches):
        return [f for b in batches for item in b.items for f in json.loads(item)["flow"]]

    def test_judging_uses_only_what_people_and_the_main_agent_wrote(self):
        secret = "SECRET-BODY"
        self.rollout("a", [
            meta(cwd=self.temp), context(cwd=self.temp),
            line("response_item", {"type": "message", "role": "user", "content": [{"text": secret}]}),
            self.message("UserMessage", "\n# Files mentioned by the user:\n\n## a.png: C:/a.png\n\n## My request:\n"
                                        "[$plan](D:/x/SKILL.md) 192.168.10.20 を直して"),
            self.message("UserMessage", "追加の指示"), self.message("AgentMessage", "調べます"),
            called("spawn_agent", '{"task_name":"checker","message":"SECRET-BODY"}', "function_call"),
            record("r1"), done("FileChange", "f", changes={"src/a.py": {}}), shell("git commit -m 'fix'"),
            shell(f"echo {secret}"), record("r2"), self.message("AgentMessage", "直しました")])
        self.rollout("b", [meta("S", session_id="T1", thread_source="subagent"), context("u5", "u1"),
                           self.message("UserMessage", secret, "u5"), self.message("AgentMessage", secret, "u5"),
                           record("s1", turn="u5", root="u1")])
        self.rollout("c", [meta("G", session_id="T1", thread_source="guardian_review"), context("u6", "u1"),
                           self.message("AgentMessage", secret, "u6"), record("g1", turn="u6", root="u1")])
        self.collect()
        batches = llm.plan(self.ledger, source="codex")
        (item,) = self.items(batches)
        self.assertEqual(item, {"no": 1, "request": "$plan [IP] を直して", "wrote": ["src/a.py"],
                                "commits": ["git commit -m 'fix'"], "agents": ["checker"],
                                "actions": item["actions"], "report": "直しました"})
        self.assertNotIn(secret, batches[0].prompt)
        self.assertEqual(llm.plan(self.ledger), [])

    def test_app_wrappers_are_removed_from_requests(self):
        for text, expected in (
            ("<in-app-browser-context a='b'>x</in-app-browser-context>\n依頼", "依頼"),
            ("<realtime_delegation>\n<input>依頼</input><transcript_delta>x</transcript_delta>", "依頼"),
            ('# Files pasted by the user:\n\n## "開発の依頼…": C:/x.txt\n\n## My request:\n\n', "開発の依頼…"),
            ("# Context from my IDE setup:\n## Active file: a\n## My request for Codex:\n依頼", "依頼"),
            ("## 5 の部分を直して", "## 5 の部分を直して"),
        ):
            with self.subTest(text=text):
                self.assertEqual(excerpt._codex_request(text), expected)

    def test_excluded_projects_are_not_sent_even_as_context(self):
        inner = self.temp / "secret" / "inner"
        (inner / ".git").mkdir(parents=True)
        app = self.temp / "app"
        (app / ".git").mkdir(parents=True)
        self.rollout("a", [
            meta(cwd=inner), context(cwd=inner), self.message("UserMessage", "社外秘"), record("r1"),
            context("u2", cwd=app), self.message("UserMessage", "公開", "u2"), record("r2", turn="u2")])
        self.collect()
        self.assertEqual(len(self.items(llm.plan(self.ledger, source="codex"))), 4)  # 互いの参考にも入る
        text = self.run_cli("classify", "--all", "--source", "codex", "--exclude", str(self.temp / "secret"))[1]
        self.assertIn("まだ判定していない依頼: 1件", text)
        exclude = llm.find_projects(self.ledger, [str(self.temp / "secret")])
        batches = llm.plan(self.ledger, source="codex", exclude=exclude)
        self.assertEqual([i["request"] for i in self.items(batches)], ["公開"])
        self.assertEqual(self.run_cli("classify", "--all", "--exclude", str(self.temp / "typo"))[0], 2)

    def test_verify_reports_a_changed_value(self):
        self.rollout("a", [meta(), context(), record("r1")])
        self.collect()
        self.ledger.db.execute("UPDATE response SET output_tokens = 5")
        self.assertEqual(verify(self.ledger, self.logs, self.codex).different, 1)

    def test_version_4_ledger_gains_the_source(self):
        self.write("a.jsonl", [assistant("m1")])
        self.collect()
        self.ledger.db.execute("ALTER TABLE source_file DROP COLUMN source")
        self.ledger.db.execute("PRAGMA user_version = 4")
        self.ledger.close()
        self.ledger = self.open(self.path)
        self.assertEqual(self.rows("SELECT source FROM source_file"), [("claude",)])
        self.assertTrue((self.temp / "ledger.db.v4.bak").exists())

    def test_find_logs_ignores_other_files(self):
        path = self.rollout("a", [meta()])
        (path.parent / "notes.jsonl").write_text("{}")
        self.assertEqual(codex_log.find_logs(self.codex), [path])


if __name__ == "__main__":
    unittest.main()
