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

## アプリ(GUI)

```bash
uv run meteor-gui
```
または Finder で `MeteorDetector.command` をダブルクリック。

1. **動画を開く** — 同じフォルダのサイドカーXML(`C0085M01.XML` 等)から撮影時刻を自動で読み込み
2. **検出** — 範囲(例 `3:00`〜`15:30`)・感度・解析解像度を設定して「検出開始」。進捗と残り時間を表示、途中で中止可
3. **確認・取捨** — 一覧のサムネイル・比較明プレビュー・動画プレビュー(前後をくり返し再生)で確認し、
   書き出す流星にチェック。「除外された候補も表示」で見逃しを拾い直せる
4. **カメラ時計の補正** — ずれを秒で入力するか、ある瞬間(動画位置)の正しい時刻を入れて「計算」
5. **書き出し** — 出力フォルダ・クリップ/静止画・**撮影時刻の表示オン/オフ**・形式・前後の余白を選んで書き出し。
   出力先は「出力フォルダ / 撮影日_ファイル名」(既定の出力フォルダは `~/Movies/MeteorDetector`)。
   検出結果(JSON)も保存され、メニュー「検出結果を開く」で続きから作業できる
   - 「検出後、確認せずにすべて書き出す」をオンにすると、検出が終わり次第自動で書き出す
   - 「静止画 → 動画 を1本にまとめた動画」: 比較明の静止画を指定秒数(既定1秒)表示してから流星の動画を続ける
     (`_meteorNNN_combined.mp4`)。音声は静止画の分だけ遅らせて合わせる
   - 「全流星を1本の動画につなげる」: 書き出した動画(まとめた動画があればそちら)を時刻順につなげる
     (`_all_meteors.mp4`)
   - 「静止画の流星を囲む」: まとめ動画の静止画で、検出した流星を囲む(暗い流星でも場所がわかる)。
     形は「楕円」(流星の始点と終点を、流れた向きに沿って囲む。既定)か「四角」。
     「静止画ファイルにも付ける」で静止画ファイルにも描く。色・不透明度・太さ(自動/px)を選べ、
     よく使う設定は「お気に入り」に登録して呼び出せる。プレビュー(静止画タブ)に枠の見た目がすぐ反映される
   - 「音声を削除」: 書き出す動画を無音にする (コマンドでは `--no-audio`)
6. **一括処理** (右上の「一括処理」タブ) — 動画やフォルダ(SDカードの `PRIVATE/M4ROOT/CLIP` など)を追加して
   「一括処理を開始」。全動画を確認なしで検出→書き出し。時計補正を有効にしていれば全動画に適用

SDカードから直接読み込めますが、SDカード上(PRIVATE・DCIM 等)には書き出しません。

### 途中で止める・続きから再開する

| 止めたい処理 | 止め方 | 続きから再開するには |
|---|---|---|
| 検出 | 「検出」欄の「中止」 | もう一度「検出開始」→「続きから再開」(同じ動画・同じ検出設定のとき) |
| 書き出し | 書き出し欄の「中止」 | 「書き出し済みのファイルは作り直さない」をオンにして、もう一度書き出す |
| 一括処理 | 一括処理タブの「中止」 | 「完了済みの動画はスキップ」をオンのまま、もう一度「一括処理を開始」 |
| コマンド | Control + C | 同じコマンドをもう一度実行 |

- 検出の途中経過は約1分ごとと中止時に、出力フォルダの `…_detect_progress.json` に保存され、最後まで終わると消えます。
  中止すると、それまでに見つかった流星が一覧に表示されます
- 書き出し中のファイルは `….part.mp4` などの一時ファイルに書き、完成してから正式な名前になるので、
  中断しても壊れたファイルは残りません
- 一括処理は、書き出しまで終わった動画を飛ばし、途中の動画は検出の途中経過・未作成のファイルから続けます。
  設定を変えて全部作り直したいときは「完了済みの動画はスキップ」をオフにします

## コマンドラインでの使い方

```bash
uv run meteor info  samples/night.mp4
uv run meteor detect samples/night.mp4            # → output/night_events.json
uv run meteor extract output/night_events.json    # → クリップ(.mp4)+静止画(.tif)
uv run meteor run samples/night.mp4               # 上記を一括
uv run meteor still samples/night.mp4 --start 120 --end 125 --mode max -o output/stack.tif
```

主な検出パラメータ: `--sigma`(感度。下げると敏感)、`--min-line`(最小線分長)、
`--max-frames`(長時間の光跡=衛星/航空機を除外)、`--mask`(地上風景を黒にしたマスク画像)。

## 速さ(ハードウェアデコード・並列処理)

- 動画は ffmpeg で縮小・グレー化してから受け取る(Mac では VideoToolbox によるハードウェアデコード)。
  ffmpeg が無い環境では OpenCV で読む
- 動画を約30秒の区間に分け、複数のプロセスで同時に検出する。並列数は GUI の「並列数」/ `--workers`
  (0 = 自動: CPU コア数の半分・最大4)。途中経過も区間単位で保存され、中断後は終わった区間を飛ばして再開する
- フレーム番号は動画のタイムスタンプ(番号 = 時刻 × fps)に合わせている
- 読み込み方式は「ソフトウェア」「ハードウェア (VideoToolbox)」「ハードウェア + GPU で縮小」から選べる
  (GUI の「読み込み方式」/ `--hwaccel`)。Mac の機種や動画によって最速の方式が違うので、まず bench で測るとよい
- 次のコマンドで、読み込み方式 × 並列数ごとの速さを測り、いちばん速い設定を保存する。
  以後、GUI・コマンドの「自動」はその設定を使う(保存しない場合は `--no-save`):

```bash
uv run meteor bench '/Volumes/…/C0085.MP4'
```

## 撮影時刻の表示

動画と同じフォルダにサイドカーXML(Sony: `C0085M01.XML` など)があれば、
切り出し動画の画面下部に撮影時刻(例: `2026-12-12 22:44:54.18 JST`)を1フレームごとに焼き込みます
(Homebrew 版 ffmpeg には drawtext が無いことがあるため、文字は Python 側で描画)。
時刻は XML の `CreationDate`(録画開始, 秒精度)+ フレーム経過時間で計算します。
検出結果 JSON にも各流星の `start_time` が入ります。
表示しない場合は `--no-timestamp`、フォント変更は `--font /path/to/font.ttf`。

複数の動画・SDカードをまとめて処理(確認なし):

```bash
uv run meteor batch /Volumes/Untitled/PRIVATE/M4ROOT/CLIP -o ~/Movies/MeteorDetector --clock-offset 12.3
```

静止画 → 動画 のまとめ動画と、全流星をつなげた動画も作る:

```bash
uv run meteor batch /Volumes/Untitled/PRIVATE/M4ROOT/CLIP --combined --still-sec 2 --digest
```

まとめ動画の静止画で流星を囲む(既定は楕円。`--box-shape rect` で四角):

```bash
uv run meteor batch /Volumes/Untitled/PRIVATE/M4ROOT/CLIP --combined --box --box-color "#5AC8FA" --box-opacity 0.5 --box-width 12
```

カメラの時計がずれている場合:

```bash
uv run meteor run 動画.MP4 --clock-offset 12.3                  # 正しい時刻 = カメラ時刻 + 12.3 秒
uv run meteor run 動画.MP4 --true-time 22:45:06.50 --at 184.18  # 動画 184.18 秒の時点の正しい時刻から計算
```

## 構成

```
src/meteor_detector/
  gui.py      デスクトップアプリ (meteor-gui)
  batch.py    一括処理 (動画探索・出力先・検出→書き出し・完了済みスキップ)
  checkpoint.py 検出の途中経過の保存・再開(区間単位)
  stamp.py    撮影時刻の描画 (ffmpeg の drawtext を使わない)
  cli.py      コマンドライン (meteor ...)
  video.py    動画読み込み (ffmpeg / VideoToolbox、OpenCV は予備)
  detect.py   流星検出(増光差分 → 閾値 → ハフ変換 → イベント統合)
  extract.py  クリップ切り出し (ffmpeg)
  still.py    静止画合成・保存
  models.py   イベントのデータ構造・JSON入出力
  meta.py     サイドカーXML(撮影時刻・タイムコード・機種)の読み込み
tests/        合成動画によるテスト
samples/      テスト用動画置き場(git管理外)
output/       出力先(git管理外)
```

## 今後

- 航空機・人工衛星・虫・雲の誤検出フィルタ
