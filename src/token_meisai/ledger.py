"""台帳(SQLite)の読み書き。会話本文、コマンドの全文、ツールの出力は保存しない。"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import antigravity_log, claude_log, codex_log, flow, project, rules

SCHEMA_VERSION = 5
ANTIGRAVITY = "antigravity"
OUTCOME_TABLES = """
-- 流れ(依頼)ごとの成果。last_ts は、判定したときの最後の応答の日時。
CREATE TABLE outcome (
  flow TEXT NOT NULL,
  method TEXT NOT NULL CHECK (method IN ('rule', 'llm', 'manual')),
  purpose TEXT NOT NULL,
  reason TEXT NOT NULL,
  last_ts TEXT NOT NULL,
  PRIMARY KEY (flow, method)
) WITHOUT ROWID;
-- LLM分類そのものの消費
CREATE TABLE llm_run (
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL,
  project_id INTEGER NOT NULL REFERENCES project(id),
  model TEXT NOT NULL,
  flows INTEGER NOT NULL,
  input_tokens INTEGER NOT NULL,
  cache_creation_tokens INTEGER NOT NULL,
  cache_read_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL
);
"""
SCHEMA = OUTCOME_TABLES + """
CREATE TABLE source_file (
  id INTEGER PRIMARY KEY,
  path TEXT NOT NULL UNIQUE,
  size INTEGER NOT NULL,
  mtime_ns INTEGER NOT NULL,
  meta_mtime_ns INTEGER NOT NULL,
  first_ts TEXT NOT NULL,
  spawn_tool_id TEXT,
  bad_lines INTEGER NOT NULL,
  rules_version INTEGER NOT NULL,
  present INTEGER NOT NULL,
  source TEXT NOT NULL DEFAULT 'claude'
);
CREATE TABLE project (
  id INTEGER PRIMARY KEY,
  key TEXT NOT NULL UNIQUE,
  root TEXT NOT NULL
);
-- 作業フォルダごとの判定結果。一度決めたら変えない。
CREATE TABLE folder (
  id INTEGER PRIMARY KEY,
  key TEXT NOT NULL UNIQUE,
  path TEXT NOT NULL,
  project_id INTEGER REFERENCES project(id)
);
CREATE TABLE session (
  id TEXT PRIMARY KEY,
  custom_title TEXT,
  ai_title TEXT,
  agent_name TEXT,
  entrypoint TEXT
);
CREATE TABLE response (
  id TEXT PRIMARY KEY,
  ts TEXT NOT NULL,
  folder_id INTEGER NOT NULL REFERENCES folder(id),
  session_id TEXT NOT NULL,
  turn_id TEXT,
  model TEXT NOT NULL,
  agent TEXT,
  skill TEXT,
  input_tokens INTEGER NOT NULL,
  cache_creation_tokens INTEGER NOT NULL,
  cache_read_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('start', 'rebuild', 'normal')),
  file_id INTEGER NOT NULL REFERENCES source_file(id),
  line_no INTEGER NOT NULL,
  rules_version INTEGER NOT NULL,
  action TEXT NOT NULL,
  rule TEXT,
  clue TEXT
);
CREATE INDEX response_folder ON response(folder_id, ts);
CREATE INDEX response_file ON response(file_id);
CREATE TABLE response_tool (
  response_id TEXT NOT NULL REFERENCES response(id),
  tool_use_id TEXT NOT NULL,
  name TEXT NOT NULL,
  PRIMARY KEY (response_id, tool_use_id)
) WITHOUT ROWID;
CREATE INDEX response_tool_use ON response_tool(tool_use_id);
"""
TOKENS = "input_tokens, cache_creation_tokens, cache_read_tokens, output_tokens"


class LedgerError(Exception):
    pass


@dataclass
class CollectResult:
    files: int = 0
    read: int = 0
    failed: list[tuple[str, str]] | None = None
    unmetered: int = 0  # 今回読んだ中で、使用量の記録がない応答


@dataclass
class Totals:
    responses: int
    tokens: tuple[int, int, int, int]

    @property
    def total(self) -> int:
        return sum(self.tokens)


def default_path() -> Path:
    # %LOCALAPPDATA% は Claude アプリ内から別の場所に見えることがあるため使わない。
    base = os.environ.get("MEISAI_HOME")
    return (Path(base) if base else Path.home() / ".token-meisai") / "ledger.db"


class Ledger:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        try:
            self.db.execute("PRAGMA foreign_keys = ON")
            if 0 < self._version() < SCHEMA_VERSION:
                self._back_up(Path(path), self._version())
            with self._transaction():
                version = self._version()
                if version == 0:
                    if self.db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                        raise LedgerError(f"台帳ではないデータベースです: {path}")
                    self._run(SCHEMA)
                elif 0 < version < SCHEMA_VERSION:
                    self._migrate(version)
                elif version != SCHEMA_VERSION:
                    raise LedgerError(f"台帳の形式が合いません(版 {version}、対応 {SCHEMA_VERSION}): {path}")
        except BaseException:
            self.db.close()
            raise

    def _version(self) -> int:
        return self.db.execute("PRAGMA user_version").fetchone()[0]

    def _run(self, script: str) -> None:
        for statement in script.split(";"):
            self.db.execute(statement)
        self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _migrate(self, version: int) -> None:
        if version < 3:
            self._add_classification(version)
        elif version == 3:  # LLM や人が決めた成果を、送り直さずに今の名前へ読み替える
            self.db.executemany("UPDATE outcome SET purpose = ? WHERE purpose = ?",
                                [(new, old) for old, new in rules.MERGED.items()])
        self._run("ALTER TABLE source_file ADD COLUMN source TEXT NOT NULL DEFAULT 'claude'")

    def _add_classification(self, version: int) -> None:
        if version == 1:
            # 版0は「まだ分類していない」。次の収集で、残っているログを読み直す。
            for table in ("source_file", "response"):
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN rules_version INTEGER NOT NULL DEFAULT 0")
        self._run(OUTCOME_TABLES + f"""
            ALTER TABLE response ADD COLUMN action TEXT NOT NULL DEFAULT '{rules.NO_ACTION}';
            ALTER TABLE response ADD COLUMN rule TEXT;
            ALTER TABLE response ADD COLUMN clue TEXT
        """)
        if version == 2:  # 元ログが消えた応答のために、古い分類を移す
            for response_id, kind, rule in self.db.execute(
                "SELECT response_id, purpose, rule FROM label WHERE method = 'rule'"
            ).fetchall():
                label = rules.Label(kind, rule)
                self.db.execute("UPDATE response SET action = ?, rule = ?, clue = ? WHERE id = ?",
                                (label.action, rule, label.clue, response_id))
            self.db.execute("DROP TABLE label")

    def _back_up(self, path: Path, version: int) -> None:
        copy = sqlite3.connect(path.with_name(f"{path.name}.v{version}.bak"))
        try:
            self.db.backup(copy)
        finally:
            copy.close()

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    # --- 収集 ---

    def collect(self, root: Path, progress: Callable[[int, int], None] | None = None,
                codex: Path | None = None, antigravity: Path | None = None) -> CollectResult:
        """codex と antigravity はそれぞれのフォルダ。省けば Claude Code だけを読む。"""
        for folder in (root, codex, antigravity):
            if folder and not folder.is_dir():
                raise LedgerError(f"ログのフォルダがありません: {folder}")
        sources = [("claude", claude_log, path) for path in claude_log.find_logs(root)]
        if codex:
            found = codex_log.find_logs(codex)
            sources += [("codex", codex_log, path) for path in found]
            with self._transaction():
                self._follow_moved(found)
        if antigravity:
            sources += [(ANTIGRAVITY, antigravity_log, path) for path in antigravity_log.find_logs(antigravity)]
        known = {
            row[0]: row[1:]
            for row in self.db.execute(
                "SELECT path, size, mtime_ns, meta_mtime_ns, present, rules_version FROM source_file"
            )
        }
        result = CollectResult(files=len(sources), failed=[])
        for index, (source, reader, path) in enumerate(sources, 1):
            try:
                now = reader.stamp(path)
                if known.get(str(path)) != (
                    now.size, now.mtime_ns, now.meta_mtime_ns, 1, rules.VERSION
                ):
                    before, log = claude_log.read_stable(path, reader)
                    with self._transaction():
                        self._store(path, before, log, source)
                    result.read += 1
                    result.unmetered += log.unmetered
            except OSError as error:
                result.failed.append((str(path), str(error)))
            if progress:
                progress(index, len(sources))
        with self._transaction():
            present = {str(path) for *_, path in sources}
            self._mark_missing(root, present)
            if codex:
                self._mark_missing(codex, present)
                self._drop_copies()
                self._name_sessions(codex_log.titles(codex))
            if antigravity:
                self._mark_missing(antigravity, present)
                try:
                    titles, parents = antigravity_log.summaries(antigravity)
                except OSError as error:
                    result.failed.append((str(antigravity), str(error)))
                else:
                    self._name_sessions(titles)
                    self._join_parents(parents)
            self._assign_projects()
            self._link_subagents()
            self.infer_outcomes()
        return result

    def _store(self, path: Path, stamp: claude_log.Stamp, log: claude_log.LogFile, source: str) -> None:
        file_id = self.db.execute(
            """INSERT INTO source_file
                 (path, size, mtime_ns, meta_mtime_ns, first_ts, spawn_tool_id, bad_lines, present,
                  rules_version, source)
               VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
               ON CONFLICT(path) DO UPDATE SET
                 size = excluded.size, mtime_ns = excluded.mtime_ns,
                 meta_mtime_ns = excluded.meta_mtime_ns, first_ts = excluded.first_ts,
                 spawn_tool_id = excluded.spawn_tool_id, bad_lines = excluded.bad_lines, present = 1,
                 rules_version = excluded.rules_version
               RETURNING id""",
            (str(path), stamp.size, stamp.mtime_ns, stamp.meta_mtime_ns,
             log.first_ts, log.spawn_tool_id, log.bad_lines, rules.VERSION, source),
        ).fetchall()[0][0]
        for session, titles in log.titles.items():
            self._upsert_session(session, titles, None)
        for session in {r.session_id for r in log.responses}:
            self._upsert_session(session, {}, log.entrypoints.get(session))
        if source == "codex":  # 古い版の会話を新しい版で続けると、応答の数え方が変わる
            kept = {response.id for response in log.responses}
            gone = [row for row in self.db.execute("SELECT id FROM response WHERE file_id = ?", (file_id,))
                    if row[0] not in kept]
            self.db.executemany("DELETE FROM response_tool WHERE response_id = ?", gone)
            self.db.executemany("DELETE FROM response WHERE id = ?", gone)
        folders: dict[str, int] = {}
        for response in log.responses:
            if not self._owns(response, log.first_ts, str(path)):
                continue
            if response.cwd not in folders:
                folders[response.cwd] = self._folder(response.cwd)
            label = response.label
            self.db.execute("DELETE FROM response_tool WHERE response_id = ?", (response.id,))
            self.db.execute(
                f"""INSERT INTO response
                      (id, ts, folder_id, session_id, turn_id, model, agent, skill,
                       {TOKENS}, state, file_id, line_no, rules_version, action, rule, clue)
                    VALUES ({", ".join("?" * 19)})
                    ON CONFLICT(id) DO UPDATE SET
                      ts = excluded.ts, folder_id = excluded.folder_id,
                      session_id = excluded.session_id, turn_id = excluded.turn_id,
                      model = excluded.model, agent = excluded.agent, skill = excluded.skill,
                      input_tokens = excluded.input_tokens,
                      cache_creation_tokens = excluded.cache_creation_tokens,
                      cache_read_tokens = excluded.cache_read_tokens,
                      output_tokens = excluded.output_tokens,
                      state = excluded.state, file_id = excluded.file_id, line_no = excluded.line_no,
                      rules_version = excluded.rules_version,
                      action = excluded.action, rule = excluded.rule, clue = excluded.clue""",
                (response.id, response.ts, folders[response.cwd], response.session_id,
                 response.turn_id, response.model, response.agent, response.skill,
                 *response.usage, response.state, file_id, response.line_no, rules.VERSION,
                 label.action if label else rules.NO_ACTION, label and label.rule, label and label.clue),
            )
            self.db.executemany(
                "INSERT INTO response_tool VALUES (?, ?, ?)",
                [(response.id, tool_id, name) for tool_id, name in response.tools.items()],
            )

    def _owns(self, response: claude_log.Response, first_ts: str, path: str) -> bool:
        """写しが複数あっても、読む順番によらず同じファイルを所有者にする。"""
        row = self.db.execute(
            """SELECT r.ts, f.first_ts, f.path FROM response r
               JOIN source_file f ON f.id = r.file_id WHERE r.id = ?""",
            (response.id,),
        ).fetchone()
        return row is None or row[2] == path or (response.ts, first_ts, path) < row

    def _upsert_session(self, session: str, titles: dict[str, str], entrypoint: str | None) -> None:
        self.db.execute(
            """INSERT INTO session VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 custom_title = COALESCE(excluded.custom_title, custom_title),
                 ai_title = COALESCE(excluded.ai_title, ai_title),
                 agent_name = COALESCE(excluded.agent_name, agent_name),
                 entrypoint = COALESCE(entrypoint, excluded.entrypoint)""",
            (session, titles.get("custom-title"), titles.get("ai-title"),
             titles.get("agent-name"), entrypoint),
        )

    def _folder(self, cwd: str) -> int:
        folder_key = project.key(cwd)
        self.db.execute(
            "INSERT OR IGNORE INTO folder (key, path) VALUES (?, ?)", (folder_key, project.clean(cwd))
        )
        return self.db.execute("SELECT id FROM folder WHERE key = ?", (folder_key,)).fetchone()[0]

    def _mark_missing(self, root: Path, found: set[str]) -> None:
        for file_id, path in self.db.execute(
            "SELECT id, path FROM source_file WHERE present = 1"
        ).fetchall():
            if path not in found and Path(path).is_relative_to(root):
                self.db.execute("UPDATE source_file SET present = 0 WHERE id = ?", (file_id,))

    def _follow_moved(self, paths: list[Path]) -> None:
        """Codex のログが圧縮や保管で移っても、同じファイルとして扱う。"""
        known = {codex_log.name(path): (file_id, path) for file_id, path in self.db.execute(
            "SELECT id, path FROM source_file WHERE source = 'codex'")}
        for path in paths:
            file_id, old = known.get(codex_log.name(path), (None, str(path)))
            if old != str(path):
                self.db.execute("UPDATE source_file SET path = ? WHERE id = ?", (str(path), file_id))

    def _drop_copies(self) -> None:
        """自動承認の確認は、元の記録があれば写しを除く。"""
        self.db.execute(
            """DELETE FROM response WHERE id IN (
                 SELECT ? || r.id FROM response r JOIN source_file f ON f.id = r.file_id
                 WHERE f.source = 'codex')""", (codex_log.COPY_PREFIX,))

    def _name_sessions(self, titles: dict[str, str]) -> None:
        self.db.executemany("UPDATE session SET custom_title = ? WHERE id = ?",
                            [(title, session) for session, title in titles.items()])

    def _join_parents(self, parents: dict[str, tuple[str, str]]) -> None:
        """Antigravity のサブエージェントを、起動した時点の親の依頼に入れる。入れ子は外側から決める。"""
        files = {Path(path).stem: file_id for file_id, path in self.db.execute(
            "SELECT id, path FROM source_file WHERE source = ?", (ANTIGRAVITY,))}
        done: set[str] = set()

        def join(child: str) -> None:
            if child in done or child not in parents:
                return
            done.add(child)
            parent, agent = parents[child]
            join(parent)
            if child not in files or parent not in files:
                return
            row = self.db.execute(
                """SELECT turn_id, session_id FROM response WHERE file_id = ?
                     AND ts <= (SELECT MIN(ts) FROM response WHERE file_id = ?)
                   ORDER BY ts DESC, line_no DESC LIMIT 1""", (files[parent], files[child])).fetchone()
            if row:
                self.db.execute("UPDATE response SET turn_id = ?, session_id = ?, agent = ? WHERE file_id = ?",
                                (*row, agent, files[child]))

        for child in parents:
            join(child)

    def _assign_projects(self) -> None:
        pending = self.db.execute(
            "SELECT id, path FROM folder WHERE project_id IS NULL ORDER BY key"
        ).fetchall()
        # 残っているフォルダを先に決め、消えたフォルダの候補にする。
        pending.sort(key=lambda row: not project.exists(row[1]))
        roots = [row[0] for row in self.db.execute("SELECT root FROM project")]
        for folder_id, path in pending:
            root = project.resolve(path, roots)
            root_key = project.key(root)
            self.db.execute("INSERT OR IGNORE INTO project (key, root) VALUES (?, ?)", (root_key, root))
            self.db.execute(
                "UPDATE folder SET project_id = (SELECT id FROM project WHERE key = ?) WHERE id = ?",
                (root_key, folder_id),
            )
            roots.append(root)

    def _link_subagents(self) -> None:
        """サブエージェントの応答に、起動元の依頼を引き継ぐ。入れ子は外側から順に決まる。"""
        while self.db.execute(
            """UPDATE response SET turn_id = parent.turn_id
               FROM source_file f, response_tool t, response parent
               WHERE f.id = response.file_id AND t.tool_use_id = f.spawn_tool_id
                 AND parent.id = t.response_id
                 AND response.turn_id IS NULL AND parent.turn_id IS NOT NULL"""
        ).rowcount > 0:
            pass

    def infer_outcomes(self) -> None:
        """規則による成果を、台帳の全体から決め直す。前の依頼から引き継ぐため、一部だけでは決まらない。"""
        rows = self.db.execute(
            f"SELECT {flow.KEY}, r.session_id, r.clue, r.action, r.rule, r.ts FROM response r ORDER BY r.ts, r.id"
        ).fetchall()
        decided = dict(self.db.execute(
            "SELECT flow, purpose FROM outcome WHERE method <> 'rule' ORDER BY method = 'manual'"))
        last = {row[0]: row[5] for row in rows}
        self.db.execute("DELETE FROM outcome WHERE method = 'rule'")
        self.db.executemany(
            "INSERT INTO outcome VALUES (?, 'rule', ?, ?, ?)",
            [(key, found.purpose, found.reason, last[key])
             for key, found in flow.infer(flow.group(row[:5] for row in rows), decided).items()])

    def save_llm(self, project_id: int, model: str, ts: str, usage: tuple[int, int, int, int],
                 outcomes: list[tuple[str, str, str, str]]) -> None:
        """outcomes は (流れ, 成果, 理由, 最後の応答の日時)。"""
        with self._transaction():
            self.db.execute(
                f"INSERT INTO llm_run (ts, project_id, model, flows, {TOKENS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, project_id, model, len(outcomes), *usage))
            self.db.executemany(
                """INSERT INTO outcome (flow, method, purpose, reason, last_ts) VALUES (?, 'llm', ?, ?, ?)
                   ON CONFLICT(flow, method) DO UPDATE SET
                     purpose = excluded.purpose, reason = excluded.reason, last_ts = excluded.last_ts""",
                outcomes)
            self.infer_outcomes()

    # --- 参照 ---

    def totals(self, source: str = "claude") -> Totals:
        sums = ", ".join(f"COALESCE(SUM({c.strip()}), 0)" for c in TOKENS.split(","))
        count, *tokens = self.db.execute(
            f"SELECT COUNT(*), {sums} FROM response r JOIN source_file f ON f.id = r.file_id WHERE f.source = ?",
            (source,)).fetchone()
        return Totals(count, tuple(tokens))

    def bad_lines(self) -> int:
        return self.db.execute("SELECT COALESCE(SUM(bad_lines), 0) FROM source_file").fetchone()[0]

    def projects(self, source: str | None = None) -> list[tuple[str, int, int]]:
        """(ルート, 応答数, 総トークン) を多い順に返す。"""
        return self.db.execute(
            f"""SELECT p.root, COUNT(*), SUM({TOKENS.replace(", ", " + ")}) AS total
                FROM response r JOIN folder f ON f.id = r.folder_id JOIN project p ON p.id = f.project_id
                  JOIN source_file s ON s.id = r.file_id
                WHERE ? IS NULL OR s.source = ?
                GROUP BY p.id ORDER BY total DESC, p.key""", (source, source)
        ).fetchall()


@dataclass
class VerifyResult:
    checked: int
    log_only: int  # 照合を始めた後に増えた分は含まない
    ledger_only: int  # 元の記録が消えた応答。差には数えない
    vanished: int  # 元ログはあるのに見つからない応答
    different: int
    changing: int  # 照合中にログが変わり、比べられなかった応答
    unmetered: int = 0  # ログに使用量の記録がなく、数えられない応答

    @property
    def ok(self) -> bool:
        return not (self.log_only or self.vanished or self.different)


def verify(ledger: Ledger, root: Path, codex: Path | None = None,
           antigravity: Path | None = None) -> VerifyResult:
    """ログを空の台帳に読み直し、手元の台帳と応答ごとに比べる。"""
    query = f"""SELECT r.id, r.ts, {TOKENS}, r.state, r.line_no, f.path,
                       r.action, r.rule, r.clue, f.source
                FROM response r JOIN source_file f ON f.id = r.file_id"""
    stamps = "SELECT path, size, mtime_ns FROM source_file"
    with Ledger(":memory:") as fresh:
        found = fresh.collect(root, codex=codex, antigravity=antigravity)
        expected = {row[0]: row for row in fresh.db.execute(query)}
        fresh_stamps = {row[0]: row[1:] for row in fresh.db.execute(stamps)}
    # 読まない道具は、台帳にある応答も比べない。
    compared = {"claude", *(("codex",) if codex else ()), *((ANTIGRAVITY,) if antigravity else ())}
    actual = {row[0]: row for row in ledger.db.execute(query) if row[12] in compared}
    old_stamps = {row[0]: row[1:] for row in ledger.db.execute(stamps)}
    result = VerifyResult(0, 0, 0, 0, 0, 0, found.unmetered)
    for response_id in expected.keys() | actual.keys():
        new, old = expected.get(response_id), actual.get(response_id)
        path = (new or old)[8]
        if new and old_stamps.get(path) != fresh_stamps.get(path):
            result.changing += 1
        elif new is None:
            # Antigravity のDBは書き換わるので、会話から消えた応答も、消費した分として残す。
            if path in fresh_stamps and old[12] != ANTIGRAVITY:
                result.vanished += 1
            else:
                result.ledger_only += 1
        elif old is None:
            result.log_only += 1
        else:
            result.checked += 1
            result.different += new != old
    return result
