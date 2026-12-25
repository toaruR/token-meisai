import json
import sqlite3
import unittest

from helpers import LedgerCase, assistant, human

import oracle
from token_meisai.ledger import Ledger, LedgerError, verify

SNAPSHOT = """SELECT r.id, r.ts, r.session_id, r.turn_id, r.input_tokens, r.cache_creation_tokens,
  r.cache_read_tokens, r.output_tokens, r.state, r.line_no, f.path, d.path
  FROM response r JOIN source_file f ON f.id = r.file_id JOIN folder d ON d.id = r.folder_id
  ORDER BY r.id"""


class CollectTest(LedgerCase):
    def assert_oracle(self):
        self.assertEqual(oracle.from_logs(self.logs)[0], oracle.from_ledger(self.path))

    def test_repeated_rows_count_once_with_last_usage_and_all_tools(self):
        self.write("a.jsonl", [
            assistant("m1", (1, 2, 3, 4), tools=[("t1", "Read")]),
            assistant("m1", (1, 2, 3, 9), tools=[("t2", "Edit")]),
            assistant("m1", (1, 2, 3, 9), tools=[("t2", "Edit")]),
        ])
        self.collect()
        self.assertEqual(self.ledger.totals().tokens, (1, 2, 3, 9))
        self.assertEqual(self.rows("SELECT tool_use_id, name FROM response_tool"),
                         [("t1", "Read"), ("t2", "Edit")])
        self.assert_oracle()

    def test_copies_across_files_have_one_owner_in_any_order(self):
        early = [{"type": "system", "timestamp": "2026-01-01T00:00:00Z"}, assistant("m1")]
        late = [{"type": "system", "timestamp": "2026-01-02T00:00:00Z"}, assistant("m1"), assistant("m2")]
        self.write("z.jsonl", early)
        self.collect()
        self.write("a.jsonl", late)
        self.collect()
        forward = self.rows(SNAPSHOT)
        self.assertEqual(self.ledger.totals().responses, 2)
        self.assertTrue(forward[0][10].endswith("z.jsonl"))

        (self.logs / "z.jsonl").unlink()
        other = self.open(self.temp / "other.db")
        other.collect(self.logs)
        self.write("z.jsonl", early)
        other.collect(self.logs)
        self.assertEqual(self.rows(SNAPSHOT, other), forward)
        self.assert_oracle()

    def test_only_changed_files_are_read(self):
        self.write("a.jsonl", [assistant("m1")])
        self.write("b.jsonl", [assistant("m2")])
        self.assertEqual(self.collect().read, 2)
        self.assertEqual(self.collect().read, 0)
        self.write("b.jsonl", [assistant("m2"), assistant("m3")])
        self.assertEqual(self.collect().read, 1)
        self.assert_oracle()

    def test_deleted_log_keeps_its_totals(self):
        path = self.write("a.jsonl", [assistant("m1")])
        self.collect()
        path.unlink()
        self.collect()
        self.assertEqual(self.ledger.totals().responses, 1)
        self.assertEqual(self.rows("SELECT present FROM source_file"), [(0,)])
        result = verify(self.ledger, self.logs)
        self.assertEqual((result.ledger_only, result.ok), (1, True))

    def test_broken_unknown_and_partial_lines(self):
        blob = b'{"type":"api-request-blob", not json\n'
        self.write("a.jsonl", [
            [1], {"type": "new-kind"}, assistant("m1"), assistant("e", (0, 0, 0, 0), model="<synthetic>"),
            {"type": "assistant", "message": {"id": "odd", "usage": {"input_tokens": "many"}}},
        ], blob + b"{broken\n" + b'{"type":"assis')
        self.collect()
        self.assertEqual(self.ledger.totals().responses, 1)
        self.assertEqual(self.ledger.bad_lines(), 3)

    def test_missing_message_id_uses_uuid(self):
        self.write("a.jsonl", [assistant(None, uuid="u1"), assistant(None, uuid="u2")])
        self.collect()
        self.assertEqual(self.rows("SELECT id FROM response ORDER BY id"), [("u1",), ("u2",)])
        self.assert_oracle()

    def test_states(self):
        self.write("a.jsonl", [
            assistant("m1", (0, 30_000, 0, 1)), assistant("m2", (0, 25_000, 30_000, 1)),
            assistant("m3", (0, 40_000, 20_000, 1)), assistant("m4", (0, 20_000, 0, 1)),
        ])
        self.collect()
        self.assertEqual([r[0] for r in self.rows("SELECT state FROM response ORDER BY id")],
                         ["start", "normal", "rebuild", "normal"])

    def test_turns_and_nested_subagents(self):
        self.write("s1.jsonl", [
            human("p1"), assistant("m1", tools=[("t1", "Agent")]),
            {"type": "user", "uuid": "r", "message": {"content": [{"type": "tool_result"}]}},
            human("n", origin={"kind": "task-notification"}), human("meta", origin=None, isMeta=True),
            assistant("m2"),
            {"type": "user", "uuid": "p2", "message": {"content": "old log"}}, assistant("m3"),
        ])
        for name, parent, row in (
            ("agent-b", "t2", assistant("n2")),
            ("agent-a", "t1", assistant("n1", tools=[("t2", "Agent")])),
        ):
            self.write(f"s1/subagents/{name}.jsonl", [human("own"), row])
            (self.logs / f"s1/subagents/{name}.meta.json").write_text(json.dumps({"toolUseId": parent}))
        self.write("s1/subagents/agent-c.jsonl", [assistant("n3")])
        self.collect()
        self.assertEqual(dict(self.rows("SELECT id, turn_id FROM response")),
                         {"m1": "p1", "m2": "p1", "m3": "p2", "n1": "p1", "n2": "p1", "n3": None})

    def test_session_moving_between_projects(self):
        for name in ("one", "two"):
            (self.temp / name / ".git").mkdir(parents=True)
            (self.temp / name / "sub").mkdir()
        self.write("a.jsonl", [
            assistant("m1", cwd=self.temp / "one"), assistant("m2", cwd=self.temp / "two" / "sub"),
            assistant("m3", cwd=self.temp / "one" / "sub"),
        ])
        self.collect()
        self.assertEqual({r[0].rsplit("/", 1)[1]: r[1] for r in self.ledger.projects()},
                         {"one": 2, "two": 1})

    def test_no_conversation_text_is_stored(self):
        secret = "SECRET-BODY"
        row = assistant("m1", tools=[("t1", "Bash")])
        row["message"]["content"][0]["input"] = {"command": secret}
        row["message"]["content"].append({"type": "text", "text": secret})
        self.write("a.jsonl", [human("p", message={"content": secret}), row])
        self.collect()
        self.assertNotIn(secret, "\n".join(self.ledger.db.iterdump()))

    def test_verify_reports_a_changed_value(self):
        self.write("a.jsonl", [assistant("m1"), assistant("m2")])
        self.collect()
        self.assertTrue(verify(self.ledger, self.logs).ok)
        self.ledger.db.execute("UPDATE response SET output_tokens = 5 WHERE id = 'm1'")
        result = verify(self.ledger, self.logs)
        self.assertEqual((result.checked, result.different, result.ok), (2, 1, False))

    def test_foreign_database_is_refused(self):
        path = self.temp / "foreign.db"
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE mine (x)")
        db.close()
        with self.assertRaises(LedgerError):
            Ledger(path)


if __name__ == "__main__":
    unittest.main()
