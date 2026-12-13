#!/bin/bash
# ダブルクリックで流星検出アプリを起動 (初回は ./setup.sh を実行しておくこと)
cd "$(dirname "$0")"
exec uv run meteor-gui "$@"
