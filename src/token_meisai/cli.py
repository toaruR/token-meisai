"""コマンドの入口。"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import webbrowser
from datetime import date
from pathlib import Path

from . import antigravity_log, claude_log, codex_log, cursor, gui, llm, report
from .ledger import CollectResult, Ledger, LedgerError, default_path, verify


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    args = _parse(argv)
    try:
        with Ledger(args.ledger) as ledger:
            collected = ledger.collect(args.logs, _progress if sys.stderr.isatty() else None, args.codex,
                                       args.antigravity)
            for path, reason in collected.failed:
                print(f"読めないログ: {path}: {reason}", file=sys.stderr)
            return args.run(ledger, collected, args)
    except (LedgerError, report.ReportError, llm.ClassifyError, sqlite3.Error, OSError) as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 2


def _parse(argv: list[str]) -> argparse.Namespace:
    """先頭がコマンド名でなければツリー表示とみなす。同名のフォルダは ./show のように書く。"""
    commands = {
        "show": (_show, "枝に含まれる応答を、ログのファイルと行番号付きで表示する"),
        "gui": (_gui, "全体の傾向をブラウザで表示する"),
        "classify": (_classify, "目的をLLMで判定する。確認するまで送らない"),
        "collect": (_collect, "ログを台帳に取り込み、総計を表示する"),
        "projects": (_projects, "台帳にあるプロジェクトを表示する"),
        "verify": (_verify, "台帳とログを照合する"),
    }
    name = argv[0] if argv and argv[0] in commands else None
    if name:
        run, text = commands[name]
        parser = argparse.ArgumentParser(prog=f"meisai {name}", description=text)
    else:
        run = _tree
        parser = argparse.ArgumentParser(
            prog="meisai", description="トークン消費を目的別のツリーで表示する",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="ほかのコマンド:\n" + "\n".join(f"  {k:<10}{v[1]}" for k, v in commands.items()),
        )
    if name == "show":
        parser.add_argument("branch", metavar="BRANCH", help="「実装・修正」「実装・修正/書く」「書く」など")
        parser.add_argument("--limit", type=_limit, default=20, help="表示する件数。0ですべて(既定: 20)")
    if name in (None, "show", "classify"):
        parser.add_argument("path", metavar="PATH", nargs="?", default=".",
                            help="プロジェクトのフォルダ(既定: 現在のフォルダ)")
    if name == "classify":
        parser.add_argument("--all", action="store_true", help="すべてのプロジェクトを対象にする")
        parser.add_argument("--limit", type=_limit, default=0, help="判定する依頼の数。0ですべて(既定: 0)")
        parser.add_argument("--model", default=llm.MODEL, help=f"使うモデル(既定: {llm.MODEL})")
        parser.add_argument("--source", choices=llm.SOURCES, default="claude",
                            help="判定する依頼の道具(既定: claude)。codex は、OpenAIに送った会話の抜粋をAnthropicにも送る")
        parser.add_argument("--exclude", metavar="PATH", action="append", default=[],
                            help="送らないプロジェクト。その下のフォルダも除く。何度でも指定できる")
        parser.add_argument("--redo", action="store_true", help="判定済みの依頼も判定し直す")
        parser.add_argument("--yes", action="store_true", help="確認せずに送る")
    if name == "gui":
        parser.add_argument("--output", type=Path, metavar="FILE", help="HTMLの保存先(既定: 台帳と同じフォルダの report.html)")
        parser.add_argument("--no-open", action="store_true", help="ブラウザを開かない")
    if name in (None, "show"):
        parser.add_argument("--since", type=_date, metavar="DATE", help="この日から(YYYY-MM-DD)")
        parser.add_argument("--until", type=_date, metavar="DATE", help="この日まで(その日を含む)")
        for option in ("tool", *report.FILTERS):
            parser.add_argument(f"--{option}", metavar="NAME", help=f"{option} で絞り込む。* と ? を使える")
        _add_source(parser)
        parser.add_argument("--json", action="store_true", help="JSONで出力する")
    if name == "projects":
        _add_source(parser)
    if name is None:
        parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=2,
                            help="階層の深さ。3で作業名まで(既定: 2)")
    parser.add_argument("--logs", type=lambda p: Path(p).resolve(), default=claude_log.default_root(),
                        help="ログのフォルダ(既定: ~/.claude/projects)")
    parser.add_argument("--ledger", type=Path, default=default_path(),
                        help="台帳のファイル(既定: ~/.token-meisai/ledger.db)")
    parser.add_argument("--codex", type=lambda p: Path(p).resolve(), metavar="DIR",
                        help="Codexのフォルダ(既定: ~/.codex。なければ読まない)")
    parser.add_argument("--antigravity", type=lambda p: Path(p).resolve(), metavar="DIR",
                        help="Antigravityのフォルダ(既定: ~/.gemini。なければ読まない)")
    args = parser.parse_args(argv[1:] if name else argv)
    if args.codex is None and codex_log.default_root().is_dir():
        args.codex = codex_log.default_root()
    if args.antigravity is None and antigravity_log.default_root().is_dir():
        args.antigravity = antigravity_log.default_root()
    args.run = run
    return args


def _add_source(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", choices=tuple(report.SOURCES), help="使った道具で絞り込む(既定: すべて)")


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"日付は YYYY-MM-DD で指定します: {text}") from None


def _limit(text: str) -> int:
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"0以上の整数で指定します: {text}")
    return int(text)


def _progress(done: int, total: int) -> None:
    print(f"\r処理中 {done}/{total}", end="\n" if done == total else "", file=sys.stderr, flush=True)


def _scope(ledger: Ledger, args: argparse.Namespace) -> report.Scope:
    filters = {name: getattr(args, name) for name in ("tool", "source", *report.FILTERS)}
    return report.make_scope(ledger, os.path.abspath(args.path), args.since, args.until, filters)


def _tree(ledger: Ledger, _: CollectResult, args: argparse.Namespace) -> int:
    scope = _scope(ledger, args)
    result = report.build(ledger, scope)
    if not scope.filters:  # Cursor の件数は、ツールやモデルでは絞り込めない
        limits = [int(moment.timestamp() * 1000) if moment else None for moment in scope.period]
        result.cursor_sessions = cursor.count_sessions(cursor.default_db(), scope.root, *limits)
    if args.json:
        _print_json(report.as_json(result, args.depth))
    else:
        print(report.as_text(result, args.depth))
    return 0


def _show(ledger: Ledger, _: CollectResult, args: argparse.Namespace) -> int:
    rows = report.details(ledger, _scope(ledger, args), report.parse_branch(args.branch))
    if args.json:
        shown = rows[:args.limit] if args.limit else rows
        _print_json({"total_responses": len(rows), "responses": shown})
    else:
        print(report.details_text(rows, args.limit))
    return 0


def _gui(ledger: Ledger, _: CollectResult, args: argparse.Namespace) -> int:
    path = (args.output or args.ledger.with_name("report.html")).resolve()
    gui.write(ledger, path)
    print(f"書き出しました: {path}")
    if not args.no_open and not webbrowser.open(path.as_uri()):
        print("ブラウザを開けませんでした。上のファイルを開いてください", file=sys.stderr)
    return 0


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _classify(ledger: Ledger, _: CollectResult, args: argparse.Namespace) -> int:
    scope = None if args.all else report.make_scope(ledger, os.path.abspath(args.path), None, None, {})
    exclude = llm.find_projects(ledger, map(os.path.abspath, args.exclude))
    batches = llm.plan(ledger, scope and scope.project_id, args.limit, args.redo,
                       source=args.source, exclude=exclude)
    count = sum(len(batch.targets) for batch in batches)
    print(f"対象: {scope.root if scope else 'すべてのプロジェクト'}({report.SOURCES[args.source]})")
    if exclude:
        print(f"除くプロジェクト: {len(exclude):,}件")
    print(f"{'判定する依頼(判定済みを含む)' if args.redo else 'まだ判定していない依頼'}: {count:,}件")
    if not count:
        return 0
    chars = sum(len(batch.prompt) for batch in batches)
    print(f"送る量: {chars:,}字を{len(batches):,}回に分ける"
          f"(消費の目安 約{report.short(llm.estimate(batches))}トークン)")
    print(f"送り先: Anthropic(claude -p、{args.model})")
    print("送る内容: 依頼文、最後の報告、コミットメッセージの抜粋と、書いたファイルの名前。"
          "APIキー、メールアドレス、IPアドレス、ユーザー名の形をした文字列は伏せる")
    if not args.yes:
        try:
            answer = input("送りますか? [y/N] ")
        except EOFError:  # 入力できない場所では、承諾とみなさない
            answer = ""
            print()
        if answer.strip().lower() not in {"y", "yes"}:
            print("送っていません。確認を省くには --yes を付けます")
            return 0
    result = llm.send(ledger, batches, args.model, _progress if sys.stderr.isatty() else None)
    print(f"判定した依頼: {result.judged:,}件(消費 {result.tokens:,}トークン)")
    for reason in result.failed:
        print(f"判定できず: {reason}", file=sys.stderr)
    return 1 if result.failed else 0


def _collect(ledger: Ledger, collected: CollectResult, _: argparse.Namespace) -> int:
    print(f"ログ: {collected.files:,}ファイル(読み取り {collected.read:,})")
    for source, title in report.SOURCES.items():
        totals = ledger.totals(source)
        if source != "claude" and not totals.responses:
            continue
        print(f"{title}の応答: {totals.responses:,}")
        for label, value in zip(("通常入力", "キャッシュ作成", "キャッシュ読込", "出力"), totals.tokens):
            print(f"  {label}: {value:,}")
        print(f"  総計: {totals.total:,}")
    if ledger.bad_lines():
        print(f"読めなかった行: {ledger.bad_lines():,}")
    return 0


def _projects(ledger: Ledger, _: CollectResult, args: argparse.Namespace) -> int:
    for root, responses, tokens in ledger.projects(args.source):
        print(f"{tokens:>15,}  {responses:>7,}応答  {root or '(フォルダ不明)'}")
    return 0


def _verify(ledger: Ledger, collected: CollectResult, args: argparse.Namespace) -> int:
    result = verify(ledger, args.logs, args.codex, args.antigravity)
    print(f"一致: {result.checked - result.different:,}")
    print(f"値が違う: {result.different:,}")
    print(f"ログだけにある: {result.log_only:,}")
    print(f"台帳だけにある(元ログは残っている): {result.vanished:,}")
    print(f"台帳だけにある(元の記録は削除済み): {result.ledger_only:,}")
    if result.unmetered:
        print(f"使用量の記録がなく数えられない応答(Antigravity): {result.unmetered:,}")
    if result.changing:
        print(f"更新中のため比較せず: {result.changing:,}")
    return 0 if result.ok and not collected.failed else 1
