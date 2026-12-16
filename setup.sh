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

# MeteorDetector.app を「アプリケーション」フォルダへ移しても、このフォルダを使えるように記録する
mkdir -p "$HOME/Library/Application Support/MeteorDetector"
pwd > "$HOME/Library/Application Support/MeteorDetector/project_path"
chmod +x MeteorDetector.app/Contents/MacOS/MeteorDetector 2>/dev/null || true

echo
echo "完了。MeteorDetector.app をダブルクリックで起動できます(Dock や「アプリケーション」フォルダへ移しても可)。"
echo "動作確認:  uv run meteor --help  /  uv run pytest"
