"""表示の言語(日本語 / 英語)。

プログラムの中の文字列は日本語で書き、T("…") を通して表示する。英語のときは en.py の対訳を使う。
言語は起動時に一度だけ決める(途中で変えたときは次の起動から):

1. 環境変数 METEOR_LANG (ja / en)
2. アプリの設定(メニュー「表示言語」)で選んだ言語
   (~/Library/Application Support/MeteorDetector/language)
3. Mac の言語設定(いちばん上の言語が日本語なら日本語、それ以外は英語)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

LANGUAGES = ("ja", "en")
CONFIG = Path.home() / "Library" / "Application Support" / "MeteorDetector" / "language"


def system_language() -> str:
    """OS の言語設定から ja / en を決める。"""
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["defaults", "read", "-g", "AppleLanguages"],
                                 check=False, capture_output=True, text=True, timeout=2).stdout
            first = next((t.strip(' "\t,') for t in out.splitlines()
                          if t.strip(' "\t,()')), "")
            if first:
                return "ja" if first.lower().startswith("ja") else "en"
        except (OSError, subprocess.SubprocessError):
            pass
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        v = os.environ.get(var, "")
        if v:
            return "ja" if v.lower().startswith("ja") else "en"
    return "en"


def saved_choice() -> str:
    """メニューで選んだ言語 (ja / en / auto)。"""
    try:
        v = CONFIG.read_text(encoding="utf-8").strip()
    except OSError:
        return "auto"
    return v if v in LANGUAGES else "auto"


def save_choice(choice: str) -> None:
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(choice if choice in LANGUAGES else "auto", encoding="utf-8")


def detect() -> str:
    env = os.environ.get("METEOR_LANG", "").lower()[:2]
    if env in LANGUAGES:
        return env
    choice = saved_choice()
    return choice if choice in LANGUAGES else system_language()


LANG = detect()
_EN: dict[str, str] | None = None


def T(text: str) -> str:
    """日本語の表示文字列を、いまの言語の文字列にする({0} などの置き換えは .format で)。"""
    if LANG == "ja":
        return text
    global _EN
    if _EN is None:
        from .en import EN

        _EN = EN
    return _EN.get(text, text)
