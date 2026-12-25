"""READMEに載せる画面を、架空のデータで撮る。台帳やログは読まない。

使い方: python tools/readme_screenshot.py CHROME
CHROME は、Google Chrome か Microsoft Edge の実行ファイル。
"""

import random
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from token_meisai import gui, report, rules  # noqa: E402

OUTPUT = ROOT / "docs" / "assets" / "gui.png"
SIZE = (1200, 1448)
# プロジェクト、目的、作業名、量の目安
WORKS = (
    ("recipe-app", "実装・修正", "検索画面を作る", 9), ("recipe-app", "実装・修正", "保存に失敗する不具合を直す", 6),
    ("recipe-app", "仕様・設計", "献立の提案機能を設計する", 5), ("recipe-app", "文書", "使い方のページを書く", 2),
    ("weather-bot", "実装・修正", "通知の時刻を選べるようにする", 5), ("weather-bot", "調査", "天気APIの制限を調べる", 5),
    ("weather-bot", "運用", "サーバーに配備する", 2), ("photo-sorter", "調査", "重複写真の見つけ方を比べる", 4),
    ("photo-sorter", "実装・修正", "撮影日で並べ替える", 4), ("photo-sorter", "未分類", "無題", 1),
)
ACTIONS = {
    "実装・修正": (("書く", 4), ("読む・調べる", 4), ("確かめる", 3), ("Git・環境", 1)),
    "仕様・設計": (("書く", 3), ("読む・調べる", 3), ("決める", 2)),
    "調査": (("読む・調べる", 6), ("確かめる", 1)), "文書": (("書く", 3), ("読む・調べる", 2)),
    "運用": (("Git・環境", 3), ("確かめる", 1)), "未分類": ((rules.NO_ACTION, 1),),
}
# 内訳を1つ開いた状態で撮る
OPEN = '<script>document.querySelector("#tree button").click()</script></body>'


def data() -> dict[str, object]:
    pick = random.Random(7)
    projects = list(dict.fromkeys(work[0] for work in WORKS))
    rows = []
    for ago in range(30):
        day = date.today() - timedelta(ago)
        busy = 0.35 if day.weekday() > 4 else 1
        for index, (project, purpose, _, size) in enumerate(WORKS):
            if pick.random() > 0.45 * busy:
                continue
            source = pick.choices((0, 1, 2), (5, 3, 2))[0]
            for action, share in ACTIONS[purpose]:
                work = int(size * share * pick.uniform(4_000, 16_000))
                rows.append([day.isoformat(), projects.index(project), rules.PURPOSES.index(purpose),
                             rules.ACTIONS.index(action), index, int(source < 2 and purpose != rules.UNKNOWN), source,
                             pick.randint(2, 12), work, int(work * pick.uniform(0.2, 0.9)), work * pick.randint(8, 25)])
    return {
        "created": f"{date.today()} 09:00", "purposes": rules.PURPOSES, "actions": rules.ACTIONS,
        "unknown": rules.UNKNOWN, "sources": list(report.SOURCES.values()),
        "accuracy": [report.ACCURACY.get(name) for name in report.SOURCES],
        "projects": [{"name": name, "root": f"/home/me/{name}"} for name in projects],
        "works": [work[2] for work in WORKS], "rows": rows,
    }


def main(chrome: str) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder) / "demo.html"
        with mock.patch.object(gui, "collect", lambda _: data()):
            gui.write(None, page)
        page.write_text(page.read_text(encoding="utf-8").replace("</body>", OPEN), encoding="utf-8")
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([chrome, "--headless=new", f"--user-data-dir={folder}/profile", "--hide-scrollbars",
                        "--force-device-scale-factor=1.5", f"--window-size={SIZE[0]},{SIZE[1]}",
                        f"--screenshot={OUTPUT}", page.as_uri()], check=True, timeout=60, capture_output=True)
    print(OUTPUT)


if __name__ == "__main__":
    main(*sys.argv[1:])
