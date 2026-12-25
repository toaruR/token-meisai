import unittest

import helpers  # noqa: F401

from token_meisai import rules
from token_meisai.rules import Label, TurnLabeler, classify_command, classify_path, classify_tool

SCRATCH = "C:/Users/me/AppData/Local/Temp/claude/s/1/scratchpad"


class RulesTest(unittest.TestCase):
    def check(self, cases, classify):
        for source, expected in cases:
            with self.subTest(source=source):
                label = classify(source)
                self.assertEqual(label and label.kind, expected)

    def test_every_kind_has_an_action(self):
        kinds = {v for k, v in vars(rules).items() if k.isupper() and isinstance(v, str) and "/" in v}
        for kind in kinds:
            label = Label(kind, "x")
            self.assertIn(rules.MERGED.get(label.clue, label.clue), rules.PURPOSES)
            self.assertIn(label.action, rules.ACTIONS)

    def test_actions(self):
        for name, data, action in (
            ("Edit", {"file_path": "docs/spec/x.md"}, "書く"), ("Edit", {"file_path": "tests/test_a.py"}, "書く"),
            ("Bash", {"command": "pytest"}, "確かめる"), ("Bash", {"command": "git commit"}, "Git・環境"),
            ("Edit", {"file_path": "C:/Users/me/.claude/projects/p/memory/a.md"}, "段取り"),
            ("ExitPlanMode", {}, "決める"), ("Read", {}, "読む・調べる"),
        ):
            with self.subTest(name=name, data=data):
                self.assertEqual(classify_tool(name, data).action, action)

    def test_paths(self):
        self.check([
            ("D:\\app\\src\\main.py", rules.CODE),
            ("docs/plans/2026-01-01-x.md", rules.PLAN),
            ("docs/spec/requirements.md", rules.REQUIREMENTS),
            ("docs/spec/specification.md", rules.DESIGN),
            ("docs/decisions/0001-x.md", rules.DESIGN),
            ("README.md", rules.DOCUMENT),
            ("out/slides.pptx", rules.MATERIAL),
            ("requirements.txt", rules.SETUP),
            ("tests/helpers.py", rules.TEST),
            ("src/app.test.ts", rules.TEST),
            ("src/contest.py", rules.CODE),
            ("C:\\Users\\me\\.claude\\projects\\p\\memory\\MEMORY.md", rules.MANAGE),
            (SCRATCH + "/probe.py", None),
            ("$TEMP/probe.py", None),
            ("/tmp/x.py", None),
        ], classify_path)

    def test_commands(self):
        self.check([
            ("cat src/a.py | head -20", rules.READ),
            ("cd /d/app && git status --short", rules.READ),
            ("git -C /d/app diff --stat", rules.REVIEW),
            ("git add -A && git commit -m 'npm test'", rules.GIT),
            ("rtk proxy python -m pytest -q | tail -3", rules.TEST),
            ("PYTHONPATH=src timeout 60 python -m unittest discover -s tests", rules.TEST),
            ("npm run build", rules.TEST),
            ("npm run dev", None),
            ("npx tauri build --no-bundle", rules.RELEASE),
            ("uv run --quiet pytest -q", rules.TEST),
            ("npm install && npm test", rules.TEST),
            ("pip install x", rules.SETUP),
            ("curl -s https://example.com/a", rules.EXTERNAL),
            ("curl -s http://app.localhost:8885/", rules.TEST),
            ("python run.py | grep x", None),
            ("python tests/oracle.py a b", rules.TEST),
            ("sed -n 1,20p src/a.py", rules.READ),
            ("sed -i 's/a/b/' src/a.py", rules.CODE),
            ("echo hi", None),
            ("echo hi > notes.md", rules.DOCUMENT),
            ("ls 2>/dev/null", rules.READ),
            ("pytest > log.md 2>&1", rules.TEST),
            ("ls # git push", rules.READ),
            ("bash -lc 'git push'", rules.GIT),
            ("wsl.exe -d box -- bash -c 'cat a.txt'", rules.READ),
            ("ssh me@host 'cat /var/log/x; df -h'", rules.READ),
            ("(cd sub && ls)", rules.READ),
            ("python -c \"import json;print(json.load(open('a.json')))\"", rules.DATA),
            ("", None),
            ("echo 'unclosed", None),
        ], classify_command)

    def test_heredocs(self):
        self.check([
            ("cat > src/a.py <<'EOF'\ngit commit\nEOF\n", rules.CODE),
            (f"cat > \"{SCRATCH}/a.py\" <<'EOF'\nx\nEOF\ngit log", rules.READ),
            (f"S={SCRATCH}\ncat > $S/a.py <<'EOF'\nx\nEOF\npython $S/a.py", None),
            (f"cd {SCRATCH}; cat > a.py <<EOF\nx\nEOF", None),
            ("python - <<'EOF'\np='docs/spec/design-x.md'\nopen(p,'w').write('git push')\nEOF", rules.DESIGN),
            ("python - <<'EOF'\nprint('npm test')\nEOF", None),
            ("python - <<'EOF'\nprint(open('a.log').read())\nEOF", rules.DATA),
        ], classify_command)

    def test_powershell(self):
        self.check([
            ("Get-ChildItem C:\\work\\ -Recurse", rules.READ),
            ("$s = 'C:\\Users\\me\\AppData\\Local\\Temp'; Set-Content -Path \"$s\\a.ps1\" -Value 1", None),
            ("'x' | Set-Content src\\a.ps1", rules.CODE),
            ("& \"C:\\tools\\git.exe\" push", rules.GIT),
            ("git commit -m @'\nnpm test\n'@", rules.GIT),
            ("Get-Process | Sort-Object CPU", rules.DATA),
            ("$raw=Get-Content -Raw a.py; $raw.Length", rules.READ),
            ("$t = (Get-Content a.py)[1..9]", rules.READ),
            ("$out = python -m pytest -q 2>&1", rules.TEST),
            ("$name = 'test_a.py'", None),
            ("foreach($p in $ps){ Get-Content -LiteralPath $p }", rules.READ),
            ("if (Test-Path .git) { git push }", rules.GIT),
            ("$env:X='1'; & \"$HOME/py/python.exe\" -c 'import json;json.load(open(1))'", rules.DATA),
            ("$p='src/a.py'; $t=[IO.File]::ReadAllText($p); [IO.File]::WriteAllText($p, $t)", rules.CODE),
            ("[System.IO.File]::ReadAllText('a.py')", rules.READ),
            ("@'\ncat a.txt\n'@ | ssh me@host bash", rules.READ),
            ("wsl -d Ubuntu -- env A=1 pytest", rules.TEST),
            (".\\build.ps1 -Test", rules.TEST),
            ("New-Item -ItemType Junction -Path node_modules -Target C:\\x", None),
            ("npm run dev", None),
        ], lambda c: classify_command(c, powershell=True))

    def test_tools(self):
        for name, data, expected in (
            ("Read", {}, rules.READ), ("WebSearch", {}, rules.EXTERNAL),
            ("Edit", {"file_path": "a.py"}, rules.CODE), ("Edit", {}, None), ("Bash", None, None),
            ("Bash", {"command": "git push"}, rules.GIT), ("AskUserQuestion", {}, rules.REQUIREMENTS),
            ("mcp__Claude_Browser__navigate", {}, rules.TEST), ("mcp__ccd_turn__wrap_up", {}, rules.MANAGE),
            ("mcp__other__thing", {}, None),
            ("apply_patch", {"file_path": "a.md"}, rules.DOCUMENT), ("web.search", {}, rules.EXTERNAL),
            ("mcp__codex_apps__github.fetch_file", {}, rules.EXTERNAL), ("wait_agent", {}, rules.MANAGE),
            ("mcp__node_repl__js", {"code": "await sky.click()"}, rules.TEST),
            ("mcp__node_repl__js", {"code": "readFileSync('a')"}, rules.DATA), ("js", {}, None),
        ):
            with self.subTest(name=name):
                label = classify_tool(name, data)
                self.assertEqual(label and label.kind, expected)

    def test_turn_labels(self):
        code, manage, read = (Label(p, "x") for p in (rules.CODE, rules.MANAGE, rules.READ))
        labeler = TurnLabeler()
        got = [labeler.label(*args) for args in (
            ("t1", [], None),
            ("t1", [read, code, manage], None),
            ("t1", [manage], None),
            ("t1", [], None),
            ("t1", [None], None),
            ("t2", [], None),
            ("t2", [None], "Explore"),
            ("t2", [], None),
        )]
        self.assertEqual([x and x.kind for x in got], [
            None, rules.CODE, rules.MANAGE, rules.CODE, None, None, rules.READ, rules.READ])
        self.assertEqual(got[3].rule, "inherit")


if __name__ == "__main__":
    unittest.main()
