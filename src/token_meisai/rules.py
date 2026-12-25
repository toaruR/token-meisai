"""目的と動作の一覧、動作の分類規則。ファイルや台帳には触れない。"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace

# 規則を変えたら上げる。元ログが残っている応答は、次の収集で分類し直される。
VERSION = 4

# 第1階層: 何の成果のための作業か。依頼の流れから決める(flow.py、llm.py)。
PURPOSES = ("調査", "仕様・設計", "実装・修正", "文書", "運用", "管理", "未分類")
UNKNOWN = "未分類"
# 動作の手がかりでは分け、成果では1つにまとめる名前。台帳の版3までは成果でも分けていた。
MERGED = {"実装": "実装・修正", "検証・修正": "実装・修正"}

# 第2階層: そのために何をしたか。応答ごとにこのファイルの規則で決める。
WRITE = "書く"
NO_ACTION = "判定不能"
_ACTION_BY_CLUE = {
    "調査": "読む・調べる", "仕様・設計": "決める", "実装": WRITE, "検証・修正": "確かめる",
    "文書": WRITE, "運用": "Git・環境", "管理": "段取り",
}
ACTIONS = ("読む・調べる", "決める", WRITE, "確かめる", "Git・環境", "段取り", NO_ACTION)

# 1つの応答に複数の動作があるときの優先順。成果物を作る操作を先にする。
_PRIORITY = ("実装", "文書", "仕様・設計", "検証・修正", "運用", "調査", "管理")

# 動作の細かい種類。「/」の前は、成果を推測する手がかりになる。
READ = "調査/読解"
EXTERNAL = "調査/外部調査"
DATA = "調査/ログ・データ確認"
REQUIREMENTS = "仕様・設計/要件整理"
DESIGN = "仕様・設計/方式検討"
PLAN = "仕様・設計/計画作成"
CODE = "実装/新規・変更"
TEST = "検証・修正/テスト"
REVIEW = "検証・修正/レビュー"
DOCUMENT = "文書/文書作成"
MATERIAL = "文書/資料作成"
GIT = "運用/Git・PR"
SETUP = "運用/環境構築"
RELEASE = "運用/リリース"
MANAGE = "管理/進行管理"


@dataclass(frozen=True)
class Label:
    kind: str
    rule: str
    action: str = ""

    def __post_init__(self) -> None:
        if not self.action:
            wrote = self.rule.startswith("write.") and self.kind != MANAGE
            object.__setattr__(self, "action", WRITE if wrote else _ACTION_BY_CLUE[self.clue])

    @property
    def clue(self) -> str:
        return self.kind.split("/")[0]


def best(labels: Iterable[Label | None]) -> Label | None:
    found = [label for label in labels if label]
    return min(found, key=lambda x: _PRIORITY.index(x.clue), default=None)


class TurnLabeler:
    """1ファイル分の応答を順に受け取り、ツールのない応答に直前の動作を引き継ぐ。"""

    def __init__(self) -> None:
        self._turn: str | None = None
        self._last: Label | None = None

    def label(self, turn: str | None, tools: list[Label | None], agent: str | None) -> Label | None:
        if turn != self._turn:
            self._turn, self._last = turn, None
        label = best(tools) or _AGENTS.get(agent or "")
        if label:
            if label.clue != "管理":
                self._last = label
            return label
        if not tools and self._last:
            return replace(self._last, rule="inherit")
        return None


# --- エージェント ---

_AGENTS = {
    name: Label(kind, f"agent.{name}")
    for name, kind in {
        "Explore": READ,
        "sg-scout": READ,
        "claude-code-guide": EXTERNAL,
        "web-fetch": EXTERNAL,
        "Plan": PLAN,
        "architect": DESIGN,
        "sg-designer": DESIGN,
        "reviewer": REVIEW,
        "sg-verifier": TEST,
        "guardian": MANAGE,  # Codex が操作を許可するかを確かめる応答
    }.items()
}

# --- ツール ---

_WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit", "apply_patch",
                "write_to_file", "replace_file_content", "multi_replace_file_content", "edit_file", "write_file"}
_SHELL_TOOLS = {"Bash", "PowerShell", "Monitor", "mcp__terminal__run_in_terminal"}
_TOOL_PATTERNS = [
    (re.compile(pattern), Label(kind, rule))
    for pattern, kind, rule in (
        (r"^(Read|Grep|Glob|LS|NotebookRead|view_file|read_file|grep_search|find_by_name|list_dir)$|codegraph|code-search", READ, "tool.read"),
        (r"^view_image$", READ, "tool.image"),
        (r"^(WebSearch|WebFetch|web\.\w+|search_web|read_url_content)$|__(search_docs|get_doc|docs)$|web_run$"
         r"|__github\.(fetch|search|get|compare|list)", EXTERNAL, "tool.web"),
        (r"^image_gen\.|^generate_image$", MATERIAL, "write.image"),
        (r"^(AskUserQuestion|request_user_input(_async)?|ask_question)$", REQUIREMENTS, "tool.ask"),
        (r"gougi", DESIGN, "tool.consult"),
        (r"^(Enter|Exit)PlanMode$", PLAN, "tool.plan"),
        (r"^ReportFindings$", REVIEW, "tool.review"),
        (r"__read_terminal$", DATA, "tool.terminal"),
        (r"(?i)browser|chrome|computer-use|playwright|^mcp__cua_repl__", TEST, "tool.app"),
        (r"^(Agent|Task\w*|Todo\w*|Skill|ToolSearch|SendMessage|SendUserFile|ScheduleWakeup"
         r"|SubagentHandback|Cron\w+|List\w+|(Enter|Exit)Worktree|WrapUp)$"
         r"|^mcp__(ccd_\w+|terminal|strict[-_]goal|rubric-loop|hearthbot|claude-code-remote|codex(_app)?)__"
         r"|^((spawn|wait|interrupt|list)_agents?|list_agent_models|send_message(_to_user_async)?"
         r"|followup_task|update_plan)$"
         r"|^((invoke|define|manage)_subagents?|send_message|manage_task|schedule|update_(focus|steps)"
         r"|list_(resources|permissions))$", MANAGE, "tool.manage"),
    )
]


def classify_tool(name: str, tool_input: object) -> Label | None:
    data = tool_input if isinstance(tool_input, dict) else {}
    if name in _WRITE_TOOLS:
        path = data.get("file_path") or data.get("notebook_path")
        return classify_path(path) if isinstance(path, str) else None
    if name in _SHELL_TOOLS:
        command = data.get("command")
        return classify_command(command, name == "PowerShell") if isinstance(command, str) else None
    if name in _REPL_TOOLS:
        code = data.get("code")
        return _classify_repl(code) if isinstance(code, str) else None
    return next((label for pattern, label in _TOOL_PATTERNS if pattern.search(name)), None)


# 画面の操作に使われることがほとんどの、JavaScript の実行環境。
_REPL_TOOLS = {"js", "mcp__node_repl__js"}
_SCREEN = re.compile(r"\b(sky|cua|browser|page|tab)\.|screenshot", re.I)


def _classify_repl(code: str) -> Label:
    screen = Label(TEST, "tool.app")
    return screen if _SCREEN.search(code) else _classify_script(code, "", {}) or screen


# --- 書き込み先 ---

_TEMP = re.compile(
    r"(^|/)(tmp|scratchpad)/|/appdata/local/temp/|/var/folders/"
    r"|^\$\{?(env:)?(temp|tmp|tmpdir|scratch\w*|sp)\b", re.I)
# Antigravity が会話ごとに作るフォルダ。計画や作業の記録と、使い捨てのスクリプトが入る。
_ANTIGRAVITY = re.compile(r"/\.gemini/antigravity[\w-]*/(brain|scratch)/(.*/)?")
_DOC = re.compile(r"\.(md|mdx|rst|adoc|txt)$")
_TEST_FILE = re.compile(r"(^|/)(tests?|__tests__|e2e)/|(^|/)test_[^/]*$|[._](test|spec)\.\w+$")


def classify_path(raw: str) -> Label | None:
    """一時フォルダなら None。使い捨てのスクリプトを実装に数えないため。"""
    path = raw.replace("\\", "/").lower()
    if _TEMP.search(path):
        return None
    name = path.rsplit("/", 1)[-1]
    if "/.claude/" in path and "/memory/" in path:
        return Label(MANAGE, "write.memory")
    if found := _ANTIGRAVITY.search(path):
        if "/scratch/" in found[0] or not _DOC.search(name):
            return None
        if re.fullmatch(r"(task|walkthrough)\.md", name):
            return Label(MANAGE, "write.progress")
        if re.search(r"plan|task_dag", name):
            return Label(PLAN, "write.plan")
    if re.search(r"(^|/)plans?/", path):
        return Label(PLAN, "write.plan")
    if re.fullmatch(r"requirements[\w.-]*\.txt", name):
        return Label(SETUP, "write.dependencies")
    if _DOC.search(name):
        if re.search(r"requirement|要件|要求", name):
            return Label(REQUIREMENTS, "write.requirements")
        if re.search(r"(^|/)(specs?|decisions|adrs?|rfcs?|design)/", path) or re.search(
            r"design|architecture|設計|仕様", name
        ):
            return Label(DESIGN, "write.design")
        return Label(DOCUMENT, "write.document")
    if re.search(r"\.(pptx|docx|xlsx|pdf)$", name):
        return Label(MATERIAL, "write.material")
    if _TEST_FILE.search(path):
        return Label(TEST, "write.test")
    return Label(CODE, "write.code")


# --- シェル ---

@dataclass
class _Segment:
    words: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)  # > や >> の書き込み先
    piped: bool = False  # パイプの2番目以降


_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1")
_HERESTRING = re.compile(r"@(['\"])\r?\n(.*?)\r?\n\1@", re.S)
_ASSIGN = re.compile(r"^(?:\$(?:env:)?)?(\w+)=(.*)$", re.S)
_KEYWORDS = {"do", "then", "else", "if", "elif", "!", "time", "sudo", "exec",
             "command", "nohup", "rtk", "&", "(", "{", "export", "env", "winpty"}
_PS_KEYWORDS = {"try", "catch", "finally", "foreach", "while", "switch", "return", "elseif", "in"}
_CMDLET = re.compile(r"[a-z]+-[a-z]+", re.I)
_PRINTERS = {"cat", "echo", "printf", "write-output", "write-host", "type"}
_SCRIPT_WRITE = re.compile(
    r"\.write_(?:text|bytes)\(|open\([^()]*,\s*(?:mode=)?['\"][wax]b?\+?['\"]|writeFile(?:Sync)?\(")
_SCRIPT_PATH = re.compile(r"['\"]([^'\"\s{}*]*\w\.[A-Za-z]\w{0,5})['\"]")


_SCRIPT_TEST = re.compile(r"\bpytest\.main\(|\bunittest\.main\(")
_SCRIPT_READ = re.compile(
    r"\bopen\(|\.read_(?:text|bytes)\(|readFile(?:Sync)?\(|\.connect\(|\bglob\(|\bjson\.load\("
    r"|\.rglob\(|\.iterdir\(|\bZipFile\(|\bload_workbook\(|\bread_(?:csv|excel)\(")
_DOTNET_WRITE = re.compile(
    r"\[(?:System\.)?IO\.File\]::(?:Write|Append)All\w+\(\s*(\$\w+|'[^']+'|\"[^\"]+\")?", re.I)
_DOTNET_READ = re.compile(
    r"\[(?:System\.)?IO\.(?:File|Directory|Compression\.ZipFile)\]::(?:Read|Open|Get|Enumerate)", re.I)
_TO_SHELL = re.compile(r"\|\s*(?:&\s*)?(?:ssh|bash|sh|wsl)(?:\.exe)?\b", re.I)


def classify_command(command: str, powershell: bool = False) -> Label | None:
    command, bodies = _cut_heredocs(command)
    variables: dict[str, str] = {}
    folder = ""
    labels: list[Label | None] = []
    for segment in _segments(command, powershell):
        words = [_expand(w, variables) for w in segment.words]
        first = 0  # 代入先の名前は展開せずに読む
        while words:
            if powershell and (found := _assignment(segment.words[first], words)):
                variables[found[0]], words = found[1], found[2]
                if not words:
                    break
                first = len(segment.words) - len(words)
            words[0] = words[0].lstrip("({@") if powershell else words[0]
            assigned = _ASSIGN.match(words[0])
            if assigned:
                variables[assigned[1].lower()] = assigned[2]
            elif words[0].lower() == "timeout" and len(words) > 1 or words[:2] == ["rtk", "proxy"]:
                words.pop(0)
            elif words[0].lower() not in _KEYWORDS and not (
                    powershell and (words[0].lower() in _PS_KEYWORDS or not words[0])):
                break
            words.pop(0)
            first += 1
        if not words:
            continue
        name = _command_name(words[0])
        if name in {"cd", "pushd", "set-location"}:
            target = next((w for w in words[1:] if not w.startswith("-")), "")
            folder = _join(folder, target)
            continue
        targets = _written_files(name, words[1:], [_expand(o, variables) for o in segment.outputs])
        if targets:
            labels += [classify_path(_join(folder, t)) for t in targets]
        else:
            labels.append(_classify_words(name, words[1:], segment.piped))
            script = _inline_script(name, words[1:])
            if script:
                labels.append(_classify_script(script, folder, variables))
    labels += [_classify_script(body, folder, variables) for body in bodies]
    if powershell:
        labels += _dotnet(command, folder, variables)
        if _TO_SHELL.search(command):
            labels += [classify_command(body) for body in bodies]
    return best(labels)


def _assignment(name: str, words: list[str]) -> tuple[str, str, list[str]] | None:
    """PowerShell の代入を (変数名, 値, 値を作るコマンド) に分ける。値が文字列ならコマンドは空。"""
    name = name.lstrip("({")
    if not name.startswith("$"):
        return None
    if len(words) > 1 and words[1] in {"=", "+="}:
        variable, values = name, words[2:]
    elif match := _ASSIGN.match(name):
        # 値は展開した後のものを使う。
        variable, values = match[1], [words[0].partition("=")[2], *words[1:]]
    else:
        return None
    variable = re.sub(r"^\$(env:)?", "", variable).lower()
    value = values[0] if values else ""
    runs = len(values) > 1 or _CMDLET.fullmatch(value.lstrip("({@"))
    return variable, value, values if runs else []


def _dotnet(command: str, folder: str, variables: dict[str, str]) -> list[Label | None]:
    labels: list[Label | None] = []
    for match in _DOTNET_WRITE.finditer(command):
        target = _expand(match[1] or "", variables).strip("'\"")
        if not target or target.startswith("$"):
            path = _SCRIPT_PATH.search(command)
            target = path[1] if path else ""
        labels.append(classify_path(_join(folder, target)) if target else None)
    if _DOTNET_READ.search(command):
        labels.append(Label(READ, "shell.read"))
    return labels


def _cut_heredocs(command: str) -> tuple[str, list[str]]:
    """ヒアドキュメントの本文を外す。本文中の語をコマンドと取り違えないため。"""
    bodies: list[str] = []

    def keep(match: re.Match[str]) -> str:
        bodies.append(match[2])
        return "''"

    command = _HERESTRING.sub(keep, command)
    lines, kept, index = command.split("\n"), [], 0
    while index < len(lines):
        line = lines[index]
        index += 1
        kept.append(_HEREDOC.sub("", line))
        to_file = re.search(r"\b(cat|tee)\b", line)
        for match in _HEREDOC.finditer(line):
            start = index
            while index < len(lines) and lines[index].strip() != match[2]:
                index += 1
            if not to_file:
                bodies.append("\n".join(lines[start:index]))
            index += 1
    return "\n".join(kept), bodies


def _segments(command: str, powershell: bool) -> Iterator[_Segment]:
    escape = "`" if powershell else "\\"
    segment, word, quote, started = _Segment(), "", "", False
    redirect = False
    index = 0

    def flush() -> None:
        nonlocal word, started, redirect
        if started:
            if redirect:
                segment.outputs.append(word)
                redirect = False
            else:
                segment.words.append(word)
        word, started = "", False

    while index < len(command):
        char = command[index]
        index += 1
        if quote:
            if char == escape and quote == '"' and index < len(command):
                # Windows のパスを壊さないよう、特別な文字の前だけをエスケープとみなす。
                if command[index] in '"\\$`':
                    char = command[index]
                    index += 1
                word += char
            elif char == quote:
                quote = ""
            else:
                word += char
        elif char in "'\"":
            quote, started = char, True
        elif char == escape and index < len(command):
            if command[index] != "\n":
                word, started = word + command[index], True
            index += 1
        elif char == "#" and not started:
            while index < len(command) and command[index] != "\n":
                index += 1
        elif char == ">":
            if word.isdigit() or word == "*":
                stream, word, started = word, "", False
            else:
                stream = ""
                flush()
            if command[index:index + 1] == ">":
                index += 1
            if command[index:index + 1] == "&":  # 2>&1 など
                index += 1
                while index < len(command) and command[index] in "0123456789-":
                    index += 1
            else:
                redirect = True
                if stream == "2":  # エラー出力の行き先は成果物ではない
                    while index < len(command) and command[index] in " \t":
                        index += 1
                    while index < len(command) and command[index] not in " \t\n;|&)":
                        index += 1
                    redirect = False
        elif char in " \t\r)":
            flush()
        elif char in ";\n|&" + ("{}" if powershell and not started else "") and not (char == "&" and not started and not segment.words
                                      and command[index:index + 1] != "&"):
            flush()
            piped = char == "|" and command[index:index + 1] != "|"
            if command[index:index + 1] == char:
                index += 1
            if segment.words or segment.outputs:
                yield segment
            segment, redirect = _Segment(piped=piped), False
        elif char in "({" and not started and not segment.words:
            continue
        else:
            word, started = word + char, True
    flush()
    if segment.words or segment.outputs:
        yield segment


def _expand(word: str, variables: dict[str, str]) -> str:
    return re.sub(
        r"\$(?:\{(\w+)\}|(\w+))",
        lambda m: variables.get((m[1] or m[2]).lower(), m[0]), word)


def _command_name(word: str) -> str:
    name = word.replace("\\", "/").rsplit("/", 1)[-1].lower()
    name = re.sub(r"\.(exe|cmd|bat)$", "", name)
    return "python" if re.fullmatch(r"py|python[\d.]*", name) else name


def _join(folder: str, path: str) -> str:
    if not folder or re.match(r"[/\\~$]|[A-Za-z]:", path):
        return path
    return folder.rstrip("/\\") + "/" + path


def _written_files(name: str, args: list[str], outputs: list[str]) -> list[str]:
    plain = [a for a in args if not a.startswith("-")]
    if name in _PRINTERS:
        found = outputs
    elif name == "tee":
        found = plain
    elif name in {"set-content", "add-content", "out-file", "new-item"}:
        found = plain[:1]
        for index, arg in enumerate(args[:-1]):
            if arg.lower() in {"-path", "-filepath", "-literalpath"}:
                found = [args[index + 1]]
        if name == "new-item" and {"directory", "junction", "symboliclink", "hardlink"} & {a.lower() for a in args}:
            found = []
    elif name in {"sed", "perl"} and any(re.match(r"-\w*i", a) for a in args):
        found = plain[-1:]
    else:
        found = []
    return [f for f in found if f and f.lower() not in {"/dev/null", "$null", "nul"}]


def _inline_script(name: str, args: list[str]) -> str | None:
    options = {"python": {"-c"}, "node": {"-e", "-p", "--eval", "--print"}}.get(name, set())
    return next((args[i + 1] for i, a in enumerate(args[:-1]) if a in options), None)


def _classify_script(body: str, folder: str, variables: dict[str, str]) -> Label | None:
    """python - <<EOF などの本文。書き込みがあれば、最初に現れるパスで決める。"""
    if _SCRIPT_WRITE.search(body):
        path = _SCRIPT_PATH.search(body)
        return classify_path(_join(folder, _expand(path[1], variables))) if path else None
    if _SCRIPT_TEST.search(body):
        return Label(TEST, "script.test")
    return Label(DATA, "script.read") if _SCRIPT_READ.search(body) else None


_WRAPPERS = {"npx", "bunx", "pnpx", "uvx"}
_NODE_MANAGERS = {"npm", "pnpm", "yarn", "bun"}
_TESTERS = {"pytest", "unittest", "vitest", "jest", "playwright", "ctest", "tsc", "eslint", "ruff",
            "mypy", "pyright", "shellcheck", "biome", "prettier", "py_compile", "compileall", "tox",
            "invoke-pester"}
_READERS = {"cat", "head", "tail", "less", "grep", "egrep", "rg", "ag", "find", "fd", "ls", "dir",
            "tree", "wc", "stat", "file", "which", "where", "jq", "awk", "sed", "nl", "diff", "du",
            "codegraph", "get-content", "gc", "type", "get-childitem", "gci", "select-string", "sls",
            "read", "get-item", "test-path", "get-command", "resolve-path", "get-filehash", "import-csv",
            "compare-object"}
_INSTALLERS = {"winget", "choco", "scoop", "apt", "apt-get", "brew", "docker", "docker-compose",
               "podman", "systemctl", "conda", "rustup", "nvm", "pipx", "poetry"}
_SYSTEM = {"nvidia-smi", "tasklist", "ps", "netstat", "df", "free", "get-process", "get-nettcpconnection",
           "get-ciminstance", "get-service", "sqlite3", "get-winevent", "get-eventlog", "get-scheduledtask",
           "get-itemproperty", "test-netconnection"}
_SHELLS = {"bash", "sh", "zsh", "pwsh", "powershell"}
_FETCHERS = {"curl", "wget", "invoke-webrequest", "iwr", "invoke-restmethod", "irm"}
_GIT_READ = {"log", "status", "blame", "grep", "ls-files", "ls-tree", "rev-parse", "cat-file",
             "describe", "shortlog", "reflog", "check-ignore", "ls-remote"}
_CHECK_FILE = re.compile(r"(run[-_])?(tests?|lint|build|check|verify|validate)([-_][\w-]+)?\.(ps1|sh)")
_CHECK_SCRIPT = re.compile(r"^(test|lint|build|check|typecheck|type-check|e2e|format)\b")


def _classify_words(name: str, args: list[str], piped: bool) -> Label | None:
    plain = [a for a in args if not a.startswith("-")]
    sub = plain[0].lower() if plain else ""
    second = plain[1].lower() if len(plain) > 1 else ""

    if name in _SHELLS:
        for index, arg in enumerate(args[:-1]):
            if re.fullmatch(r"-\w*c|-command", arg.lower()):
                return classify_command(args[index + 1], name in {"pwsh", "powershell"})
        return None
    if name == "wsl":
        if any(a in {"--install", "--import", "--update", "--unregister"} for a in args):
            return Label(SETUP, "shell.setup")
        start = next((i for i, a in enumerate(args) if a in {"--", "--exec", "-e"}), len(args))
        rest = args[start + 1:]
        while rest and (rest[0] in {"env", "sudo"} or _ASSIGN.match(rest[0])):
            rest = rest[1:]
        return _classify_words(_command_name(rest[0]), rest[1:], piped) if rest else None
    if name == "ssh":
        # 接続先のコマンドは、空白を含む最後の引数にまとめて渡されることが多い。
        return classify_command(args[-1]) if args and " " in args[-1] else None
    if name in _WRAPPERS:
        return _classify_words(_command_name(plain[0]), args[args.index(plain[0]) + 1:], piped) if plain else None
    if name == "uv" and sub == "run":
        rest = args[args.index(plain[0]) + 1:]
        while rest and rest[0].startswith("-"):
            rest = rest[1:]
        return _classify_words(_command_name(rest[0]), rest[1:], piped) if rest else None
    if name == "python":
        if "-m" in args[:-1]:
            index = args.index("-m") + 1
            module = args[index].lower()
            return Label(SETUP, "shell.setup") if module == "venv" else _classify_words(module, args[index + 1:], piped)
        return Label(TEST, "shell.test") if _runs_test_file(plain) else None
    if name == "node":
        if plain and re.search(r"strict-goal[\w-]*[/\\]", plain[0]):
            return Label(MANAGE, "shell.manage")
        checks = any(a in {"--test", "--check", "-c"} for a in args)
        return Label(TEST, "shell.test") if checks or _runs_test_file(plain) else None

    if name == "git":
        return _classify_git(args)
    if name == "gh":
        return Label(RELEASE, "shell.release") if sub == "release" else Label(GIT, "shell.git")

    if (name in {"npm", "pnpm", "yarn", "cargo", "bun"} and sub == "publish"
            or name == "tauri" and sub == "build"
            or name == "cargo" and (sub, second) == ("tauri", "build")
            or name in {"wrangler", "cf"} and sub == "deploy"
            or name in {"docker", "podman"} and sub == "push" or name == "twine"):
        return Label(RELEASE, "shell.release")

    if (name in _TESTERS
            or name in _NODE_MANAGERS and _CHECK_SCRIPT.match(second if sub == "run" else sub)
            or name == "cargo" and sub in {"test", "clippy", "check", "build", "bench", "nextest", "fmt"}
            or name in {"go", "dotnet"} and sub in {"test", "vet", "build", "publish"}
            or name in {"make", "just"} and _CHECK_SCRIPT.match(sub)
            or name in {"gradlew", "gradle", "mvn"}
            or _CHECK_FILE.fullmatch(name)
            or _runs_test_file([name])):
        return Label(TEST, "shell.test")

    if (name in _INSTALLERS
            or name in _NODE_MANAGERS and sub in {"i", "install", "ci", "add", "init", "update", "uninstall"}
            or name in {"pip", "pip3"} and sub not in {"list", "show", "freeze"}
            or name == "uv" and sub in {"sync", "pip", "add", "remove", "venv", "tool", "lock", "init"}
            or name == "cargo" and sub in {"install", "add", "new", "init"}):
        return Label(SETUP, "shell.setup")

    if name in _FETCHERS:
        if any(re.match(r"(https?://)?([\w-]+\.)*(localhost|127\.0\.0\.1|\[::1\])([:/]|$)", a) for a in args):
            return Label(TEST, "shell.local-request")
        return Label(EXTERNAL, "shell.fetch")
    if name in _SYSTEM and not piped:
        return Label(DATA, "shell.system")
    # 「python x.py | head」の head は出力の整形なので、読解の根拠にしない。
    if name in _READERS and not piped:
        return Label(READ, "shell.read")
    return None


def _classify_git(args: list[str]) -> Label | None:
    rest = list(args)
    while rest and rest[0].startswith("-"):
        rest = rest[2:] if rest[0] in {"-C", "-c", "--git-dir", "--work-tree"} else rest[1:]
    sub = rest[0].lower() if rest else ""
    if sub in {"diff", "show"}:
        return Label(REVIEW, "shell.git-diff")
    if sub in _GIT_READ:
        return Label(READ, "shell.git-read")
    return Label(GIT, "shell.git") if sub else None


def _runs_test_file(words: list[str]) -> bool:
    return bool(words) and bool(_TEST_FILE.search(words[0].replace("\\", "/").lower()))
