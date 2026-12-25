import json
import subprocess
import unittest
from unittest import mock

from helpers import LedgerCase, assistant, human

from token_meisai import excerpt, flow, llm, report
from token_meisai.rules import classify_tool

EDIT = ("Edit", {"file_path": "src/a.py"})
TEST_EDIT = ("Edit", {"file_path": "tests/test_a.py"})
SPEC = ("Edit", {"file_path": "docs/spec/a.md"})
README = ("Edit", {"file_path": "README.md"})
READ, ODD = ("Read", {}), ("Odd", {})


def bash(command):
    return "Bash", {"command": command}


COMMIT = bash("git add -A && git commit -m x")


class InferTest(unittest.TestCase):
    def outcomes(self, *flows, decided=None):
        rows = []
        for number, calls in enumerate(flows):
            for call in calls:
                label = classify_tool(*call)
                rows.append((str(number), "s", *((label.clue, label.action, label.rule) if label
                                                 else (None, "判定不能", None))))
        found = flow.infer(flow.group(rows), decided or {})
        return [found[str(n)].purpose for n in range(len(flows))]

    def test_commit_belongs_to_what_was_made(self):
        for made, purpose in ((EDIT, "実装・修正"), (SPEC, "仕様・設計"), (README, "文書")):
            with self.subTest(purpose=purpose):
                self.assertEqual(self.outcomes([READ, made], [READ, COMMIT], [ODD], [COMMIT]), [purpose] * 4)

    def test_deploying_belongs_to_what_was_made(self):
        deploy = bash("npx wrangler deploy")
        self.assertEqual(self.outcomes([EDIT], [READ, deploy]), ["実装・修正", "実装・修正"])
        self.assertEqual(self.outcomes([deploy]), ["運用"])
        self.assertEqual(self.outcomes([EDIT], [bash("npm install"), deploy]), ["実装・修正", "運用"])

    def test_reading_and_testing_belong_to_the_product(self):
        self.assertEqual(self.outcomes([READ] * 5 + [bash("pytest"), TEST_EDIT, EDIT, COMMIT]), ["実装・修正"])
        self.assertEqual(self.outcomes([SPEC, SPEC, README]), ["仕様・設計"])
        self.assertEqual(self.outcomes([EDIT, README]), ["実装・修正"])

    def test_without_a_product(self):
        self.assertEqual(self.outcomes([EDIT], [READ, READ]), ["実装・修正", "調査"])
        self.assertEqual(self.outcomes([TEST_EDIT, READ]), ["実装・修正"])
        self.assertEqual(self.outcomes([bash("npm install")]), ["運用"])
        self.assertEqual(self.outcomes([COMMIT]), ["運用"])
        self.assertEqual(self.outcomes([("TodoWrite", {})]), ["管理"])
        self.assertEqual(self.outcomes([ODD]), ["未分類"])

    def test_a_decided_outcome_is_passed_on(self):
        self.assertEqual(self.outcomes([EDIT], [COMMIT], decided={"0": "文書"}), ["実装・修正", "文書"])


class ExcerptTest(unittest.TestCase):
    def test_redact_before_cutting(self):
        key = "sk-" + "a" * 40
        text = excerpt.cut(f"x {key} me@example.com C:\\Users\\taro\\a /home/taro/b password: abcdefghijkl1234", 300)
        for secret in (key, "example.com", "taro", "abcdefghijkl"):
            self.assertNotIn(secret, text)
        self.assertNotIn("sk-", excerpt.cut("12345 " + key, 20))
        with mock.patch.object(excerpt, "_USER", "tanaka"):
            self.assertEqual(
                excerpt.cut("パスワード：ab12! ubuntu@ip-10-1-2-3:~$ 10.0.0.5. 2001:db8:0:1:2:3:4:5 12:34:56 github.com/TanakaX v1.2.3", 300),
                "パスワード：[伏せ字] ubuntu@[IP]:~$ [IP]. [IP] 12:34:56 github.com/meX v1.2.3")


class ClassifyTest(LedgerCase):
    def setUp(self):
        super().setUp()
        self.app = self.temp / "app"
        (self.app / ".git").mkdir(parents=True)

    def talk(self, count, start=0):
        rows = []
        for n in range(start, start + count):
            row = assistant(f"m{n}", ts=f"2026-01-01T00:{n:02}:01Z", cwd=self.app, tools=[(f"t{n}", "Edit")])
            row["message"]["content"][0]["input"] = {"file_path": f"src/{n}.py"}
            row["message"]["content"].append({"type": "text", "text": f"報告{n}"})
            rows += [human(f"p{n}", message={"content": f"依頼{n}"}), row]
        return rows

    def reply(self, purpose="文書", drop=(), code=0):
        self.prompts = []

        def run(command, *, input, **_):
            self.prompts.append(input)
            numbers = [f["no"] for line in input.split("# 項目\n")[1].splitlines()
                       for f in json.loads(line)["flow"] if "no" in f]
            labels = [{"no": n, "purpose": purpose, "reason": "理由"} for n in numbers if n not in drop]
            data = {"structured_output": {"labels": labels}, "usage": {"input_tokens": 10, "output_tokens": 5}}
            return subprocess.CompletedProcess(command, code, json.dumps(data), "")

        for patcher in (mock.patch("subprocess.run", side_effect=run), mock.patch("shutil.which", return_value="claude")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_judges_each_request_once_and_again_only_when_it_grew(self):
        self.write("s1.jsonl", self.talk(25))
        self.collect()
        self.reply()
        batches = llm.plan(self.ledger)
        self.assertEqual([len(b.targets) for b in batches], [20, 5])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM outcome WHERE method = 'llm'"), [(0,)])
        result = llm.send(self.ledger, batches)
        self.assertEqual((result.judged, result.tokens, result.failed), (25, 30, []))
        self.assertIn("依頼0", self.prompts[0] + self.prompts[1])
        self.assertEqual(llm.plan(self.ledger), [])
        self.assertEqual(sum(len(b.targets) for b in llm.plan(self.ledger, redo=True)), 25)

        scope = report.make_scope(self.ledger, str(self.app), None, None, {})
        tree = report.build(self.ledger, scope)
        self.assertEqual(list(tree.tree.children), ["文書"])
        self.assertEqual((list(tree.methods), tree.classify_tokens), (["llm"], 30))

        extra = assistant("late", ts="2026-01-01T01:00:00Z", cwd=self.app)
        self.write("s1.jsonl", [*self.talk(25), extra])
        self.collect()
        self.assertEqual([list(b.targets.values()) for b in llm.plan(self.ledger)],
                         [[("p24", "2026-01-01T01:00:00Z")]])

    def test_limit_and_project(self):
        self.write("s1.jsonl", self.talk(5))
        self.collect()
        self.assertEqual(sum(len(b.targets) for b in llm.plan(self.ledger, limit=2)), 2)
        self.assertEqual(llm.plan(self.ledger, project_id=999), [])
        self.assertEqual([key for b in llm.plan(self.ledger, only={"p3"}) for key, _ in b.targets.values()], ["p3"])

    def test_bad_answers_leave_the_rule_result(self):
        self.write("s1.jsonl", self.talk(3))
        self.collect()
        self.reply(drop={2})
        result = llm.send(self.ledger, llm.plan(self.ledger))
        self.assertEqual((result.judged, len(result.failed)), (2, 1))
        self.assertEqual([len(b.targets) for b in llm.plan(self.ledger)], [1])
        self.assertEqual(llm._labels({"labels": [{"no": 1, "purpose": "謎", "reason": ""}, {"no": "2"}, 3]}), {})

    def test_a_failed_call_saves_nothing(self):
        self.write("s1.jsonl", self.talk(2))
        self.collect()
        self.reply(code=1)
        result = llm.send(self.ledger, llm.plan(self.ledger))
        self.assertEqual((result.judged, len(result.failed)), (0, 1))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM llm_run"), [(0,)])

    def test_long_sessions_are_split_by_size(self):
        self.write("s1.jsonl", self.talk(20))
        self.collect()
        with mock.patch.object(llm, "MAX_CHARS", 1_500):
            batches = llm.plan(self.ledger)
        self.assertGreater(len(batches), 1)
        flows = [key for b in batches for key, _ in b.targets.values()]
        self.assertEqual(sorted(flows), sorted(f"p{n}" for n in range(20)))


if __name__ == "__main__":
    unittest.main()
