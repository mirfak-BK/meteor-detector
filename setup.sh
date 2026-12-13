#!/bin/bash
# Mac (Apple Silicon) 用セットアップ。プロジェクトフォルダで一度だけ実行: ./setup.sh
set -e
cd "$(dirname "$0")"
if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew が見つかりません。https://brew.sh からインストールしてください。"; exit 1
fi
command -v uv     >/dev/null 2>&1 || brew install uv
command -v ffmpeg >/dev/null 2>&1 || brew install ffmpeg
uv python install 3.12
uv sync --all-groups          # .venv を作成し依存関係をインストール
# GUI も使う場合: uv sync --all-groups --extra gui
echo
echo "完了。動作確認:  uv run meteor --help  /  uv run pytest"
