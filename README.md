# meteor-detector

夜間に撮影した星空動画から流星を検出し、
- 流星部分の **動画クリップ切り出し**
- 動画フレームからの **静止画作成**(比較明合成 / 平均 / 中央値 / 単一フレーム、16bit TIFF 対応)

を行うツール。Python + OpenCV。

## セットアップ(Mac, 初回のみ)

```bash
cd ~/Documents/"Claud Code"/meteor-detector
./setup.sh
```

uv・ffmpeg を Homebrew で入れ、`.venv` を作成します。

## 使い方

```bash
uv run meteor info  samples/night.mp4
uv run meteor detect samples/night.mp4            # → output/night_events.json
uv run meteor extract output/night_events.json    # → クリップ(.mp4)+静止画(.tif)
uv run meteor run samples/night.mp4               # 上記を一括
uv run meteor still samples/night.mp4 --start 120 --end 125 --mode max -o output/stack.tif
```

主な検出パラメータ: `--sigma`(感度。下げると敏感)、`--min-line`(最小線分長)、
`--max-frames`(長時間の光跡=衛星/航空機を除外)、`--mask`(地上風景を黒にしたマスク画像)。

## 構成

```
src/meteor_detector/
  cli.py      コマンドライン (meteor ...)
  video.py    動画読み込み
  detect.py   流星検出(増光差分 → 閾値 → ハフ変換 → イベント統合)
  extract.py  クリップ切り出し (ffmpeg)
  still.py    静止画合成・保存
  models.py   イベントのデータ構造・JSON入出力
tests/        合成動画によるテスト
samples/      テスト用動画置き場(git管理外)
output/       出力先(git管理外)
```

## 今後

- 航空機・人工衛星・虫・雲の誤検出フィルタ
- GUI(PySide6: `uv sync --extra gui`)でのタイムライン確認・手動修正
- 高解像度/長時間動画の高速化(フレーム間引き、並列化)
