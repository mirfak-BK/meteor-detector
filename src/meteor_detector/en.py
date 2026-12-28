"""英語の表示(日本語の表示 → 英語)。i18n.T が使う。"""

EN: dict[str, str] = {
    "{0}: 完了済みのためスキップ ({1})":
        "{0}: skipped, already finished ({1})",
    "{0}: {1}x{2} {3:.1f} 分":
        "{0}: {1}x{2} {3:.1f} min",
    "  前回の検出結果で書き出しを再開: 流星 {0} 件":
        "  Resuming export from the previous detection: {0} meteors",
    "  流星 {0} 件 (除外 {1} 件)":
        "  {0} meteors ({1} rejected)",
    "  #{0}{1} を書き出し中…":
        "  Exporting #{0}{1}…",
    "  全流星を1本に結合しています ({0} 本)…":
        "  Joining all meteors into one video ({0} clips)…",
    "  録画開始 {0}":
        "  Recording start {0}",
    "  (撮影時刻XMLなし)":
        "  (no recording-time XML)",
    "  前回の続きから検出を再開 (約 {0:.0f}% 検出済み)":
        "  Resuming detection where it stopped (about {0:.0f}% done)",
    "    流星痕 {0:.1f} 秒 → 後の余白を延長":
        "    Meteor train {0:.1f} s → extending the time after",
    "  前回の書き出しファイル {0} 個を「{1}」フォルダへ移しました":
        "  Moved {0} files from the previous export to the \"{1}\" folder",
    "なし":
        "None",
    "{0} 件検出 (除外: {1}) → {2}":
        "{0} detected (rejected: {1}) → {2}",
    "出力JSON":
        "Output JSON",
    "前回中断した検出があれば続きから再開":
        "Resume an interrupted detection if there is one",
    "前余白(秒)":
        "Time before (s)",
    "後余白(秒)":
        "Time after (s)",
    "再エンコードせずコピー(高速・位置は粗い)":
        "Copy without re-encoding (fast, cut points are coarse)",
    "静止画も作る":
        "Also make still images",
    "サイドカーXMLの撮影時刻を画面下部に表示":
        "Show the recording time from the sidecar XML at the bottom of the frame",
    "時刻表示のフォントファイル":
        "Font file for the time display",
    "静止画 → 動画 の順に1本にした動画も書き出す (_combined.mp4)":
        "Also export a video that shows the still image and then the clip (_combined.mp4)",
    "--combined の静止画の表示時間(秒)":
        "How long --combined shows the still image (s)",
    "動画に音声を入れる (--no-audio で無音)":
        "Include audio (--no-audio for silent)",
    "すでにある書き出しファイルは作り直さない(中断後の続き用)":
        "Do not remake files that were already exported (to continue after an interruption)",
    "すでにある書き出しファイルを作り直す(前のファイルは「上書き前」フォルダへ移す)":
        "Remake files that were already exported (previous files are moved to the \"Previous versions\" folder)",
    "まとめ動画の静止画で流星を囲む (既定は始点・終点を囲む楕円)":
        "Circle the meteor on the still image of the combined video (default: an ellipse around start and end)",
    "枠の形 (ellipse: 始点・終点を囲む楕円 / rect: 四角)":
        "Highlight shape (ellipse: around start and end / rect: rectangle)",
    "枠の色 (#RRGGBB)":
        "Highlight color (#RRGGBB)",
    "枠の不透明度 (0〜1)":
        "Highlight opacity (0–1)",
    "枠の太さ(px)。0 は自動":
        "Highlight line width (px). 0 = automatic",
    "静止画ファイルにも枠を描く":
        "Also draw the highlight on the still image file",
    "流星痕が見えているあいだ後の余白を延ばす(痕の長さを自動で測る)":
        "Extend the time after while a meteor train is visible (measures the train automatically)",
    "--train で、測った痕の長さに加える余裕(秒)":
        "With --train, margin added to the measured train length (s)",
    "--train で延ばす上限(秒)":
        "With --train, maximum extension (s)",
    "全流星を1本の動画に結合する (_all_meteors.mp4)":
        "Join all meteors into one video (_all_meteors.mp4)",
    "{0} 本の動画を処理します → {1}":
        "Processing {0} videos → {1}",
    "出力フォルダ (既定 ~/Movies/MeteorDetector)。動画ごとに '撮影日_ファイル名' を作成":
        "Output folder (default ~/Movies/MeteorDetector). A 'date_filename' folder is made for each video",
    "解析時の縮小率":
        "Downscale factor for analysis",
    "検出閾値(ノイズσ倍)":
        "Detection threshold (× noise σ)",
    "最小線分長(px)。35mm レンズ基準。20mm なら約14":
        "Minimum segment length (px), for a 35mm lens. About 14 for 20mm",
    "流星全体の最小の長さ(px)。35mm レンズ基準。20mm なら約34":
        "Minimum length of the whole meteor (px), for a 35mm lens. About 34 for 20mm",
    "全動画に適用するカメラ時計の補正(秒)":
        "Camera clock correction applied to all videos (s)",
    "撮影時刻を表示":
        "Show recording time",
    "動画クリップを書き出す":
        "Export video clips",
    "静止画を書き出す":
        "Export still images",
    "前回、書き出しまで終わった動画は飛ばす":
        "Skip videos that were already exported last time",
    "並列数 (0 は自動 = meteor bench の結果、未測定なら CPU コア数の半分・最大4)":
        "Parallel workers (0 = automatic: the meteor bench result, otherwise half the CPU cores, max 4)",
    "デコード方式 (auto: meteor bench の結果 / none: ソフトウェア)":
        "Decoding (auto: the meteor bench result / none: software)",
    "{0}: {1}x{2} {3:.3f}fps 全 {4:.1f} 分 / 測定 {5} フレーム ({6:.0f} 秒分)  CPU {7} コア":
        "{0}: {1}x{2} {3:.3f}fps total {4:.1f} min / measuring {5} frames ({6:.0f} s)  CPU {7} cores",
    "■ 読み込みのみ":
        "■ Reading only",
    "■ 検出 (読み込み + 解析)":
        "■ Detection (reading + analysis)",
    "※ 並列の測定は短い区間だと準備の時間の割合が大きく、実際より遅めに出ます":
        "* With a short range, parallel runs spend a larger share of time on setup and look slower than they are",
    "測る区間の開始(秒)":
        "Start of the measured range (s)",
    "測る長さ(秒)":
        "Length to measure (s)",
    "いちばん速い設定を保存し、以後の「自動」で使う":
        "Save the fastest setting and use it for \"Automatic\" from now on",
    "従来の OpenCV 方式も測る(比較用。時間がかかる)":
        "Also measure the old OpenCV method (for comparison; takes time)",
    "開始(秒)":
        "Start (s)",
    "終了(秒)。省略時は開始位置の1フレーム":
        "End (s). If omitted, one frame at the start",
    "出力(.tif=16bit / .png / .jpg)":
        "Output (.tif = 16-bit / .png / .jpg)",
    "結合した動画の保存先 (.mp4)":
        "Where to save the joined video (.mp4)",
    "撮影時刻順に並べる(このアプリで書き出した流星の動画のみ。ほかは指定順で最後に)":
        "Sort by recording time (only meteor clips exported by this app; others go last in the given order)",
    "保存先が既にあれば作り直す(前のファイルは「上書き前」フォルダへ移す)":
        "Remake the output if it already exists (the previous file is moved to the \"Previous versions\" folder)",
    "結合した動画に音声を入れない":
        "Do not include audio in the joined video",
    "0 より大きく 1 以下で指定してください":
        "Enter a value greater than 0 and at most 1",
    "時計補正: {0:+.2f} 秒 (動画 {1:.2f}s = {2})":
        "Clock correction: {0:+.2f} s (video {1:.2f}s = {2})",
    "録画開始 {0}  ({1})  {2} {3}  TC {4}":
        "Recording start {0}  ({1})  {2} {3}  TC {4}",
    "前の検出結果は {0} に移しました":
        "Moved the previous detection results to {0}",
    "  撮影 {0}":
        "  recorded {0}",
    "\n  …ほか {0} 個":
        "\n  …and {0} more",
    "出力フォルダに同じ名前のファイルが {0} 個あります:\n{1}{2}\n作り直すなら --overwrite(前のファイルは「上書き前」フォルダへ移します)、残すなら --skip-existing を付けてください":
        "The output folder already has {0} files with the same names:\n{1}{2}\nAdd --overwrite to remake them (previous files are moved to the \"Previous versions\" folder) or --skip-existing to keep them",
    "前のファイル {0} 個を {1} に移しました":
        "Moved {0} previous files to {1}",
    "  (後の余白 {0:.1f} 秒を指定)":
        "  (time after set to {0:.1f} s)",
    "SDカードのカメラ用フォルダには書き出せません。-o で別の場所を指定してください":
        "Cannot export into the camera folders of an SD card. Choose another place with -o",
    "動画が見つかりません":
        "No videos found",
    "完了: 流星 {0} 件":
        "Done: {0} meteors",
    "  {0:34s} {1:6.1f} fps  → 全体 約 {2:5.1f} 分":
        "  {0:34s} {1:6.1f} fps  → whole video about {2:5.1f} min",
    "OpenCV (従来の方式)":
        "OpenCV (old method)",
    "  → 全体 約 {0:.1f} 分":
        "  → whole video about {0:.1f} min",
    "この設定を保存しました。以後、読み込み方式・並列数の「自動」で使います ({0})":
        "Saved this setting. \"Automatic\" reading and parallel workers will use it from now on ({0})",
    "前のファイルは {0} に移しました":
        "Moved the previous file to {0}",
    "これより長いイベントを除外":
        "Reject events longer than this",
    "解析マスク画像(白=対象)":
        "Analysis mask image (white = analyze)",
    "検出開始(秒)":
        "Detection start (s)",
    "検出終了(秒)。省略で最後まで":
        "Detection end (s). If omitted, to the end",
    "動画の読み込み方式 (auto: ffmpeg があれば ffmpeg)":
        "How to read the video (auto: ffmpeg if available)",
    "カメラ時計の補正(秒)。正しい時刻 = カメラ時刻 + この値":
        "Camera clock correction (s). True time = camera time + this value",
    "--at の位置での正しい時刻 (例: 22:44:55.20)。補正値を自動計算":
        "True time at the --at position (e.g. 22:44:55.20). The correction is calculated",
    "--true-time を指定する動画上の位置(秒)":
        "Position in the video (s) for --true-time",
    "注意: サイドカーXMLがないため時計補正は無視します":
        "Note: no sidecar XML, so the clock correction is ignored",
    "--true-time には --at (動画上の秒) が必要です":
        "--true-time needs --at (seconds in the video)",
    "時計補正: {0:+.2f} 秒":
        "Clock correction: {0:+.2f} s",
    "中断しました。同じコマンドをもう一度実行すると続きから再開します":
        "Stopped. Run the same command again to continue where it stopped",
    "注意: サイドカーXMLが見つからないため時刻表示なしで書き出します":
        "Note: no sidecar XML found, exporting without the time display",
    "  (流星痕 {0:.1f} 秒 → 後の余白を延長)":
        "  (meteor train {0:.1f} s → extending the time after)",
    "  → {0} ({1} ファイル)":
        "  → {0} ({1} files)",
    "、エラー {0} 本":
        ", {0} errors",
    "{0}・{1}並列":
        "{0} · {1} workers",
    "いちばん速い設定: {0}・{1}並列 {2:.1f} fps":
        "Fastest setting: {0} · {1} workers {2:.1f} fps",
    "{0} は既にあります。作り直すなら --overwrite を付けてください":
        "{0} already exists. Add --overwrite to remake it",
    "{0} 本を結合しました":
        "Joined {0} videos",
    "注意: --copy では時刻表示できません(再エンコードが必要)":
        "Note: the time cannot be displayed with --copy (re-encoding is needed)",
    "時刻表示: {0} 録画開始(補正後) {1}  補正 {2:+.2f} 秒":
        "Time display: {0} recording start (corrected) {1}  correction {2:+.2f} s",
    "  エラー: {0}":
        "  Error: {0}",
    "  {0:34s} 使えません: {1}":
        "  {0:34s} not available: {1}",
    " (従来の {0:.1f} 倍)":
        " ({0:.1f}× the old method)",
    " (形式が違う動画があったため、そろえて再エンコード)":
        " (re-encoded to a common format because the videos differed)",
    "検出を中止しました":
        "Detection stopped",
    "上書き前":
        "Previous versions",
    "ffmpeg が見つかりません (brew install ffmpeg)":
        "ffmpeg not found (brew install ffmpeg)",
    "結合する動画がありません":
        "No videos to join",
    "ffmpeg が失敗しました (終了コード {0}):\n":
        "ffmpeg failed (exit code {0}):\n",
    "(メッセージなし)":
        "(no message)",
    "ffmpeg が失敗しました (終了コード {0}):\n{1}":
        "ffmpeg failed (exit code {0}):\n{1}",
    "流星":
        "Meteor",
    "除外: 飛行機・衛星":
        "Rejected: aircraft/satellite",
    "除外: 長時間の光跡":
        "Rejected: long-lasting trail",
    "除外: ノイズ":
        "Rejected: noise",
    "楕円 (始点〜終点を囲む)":
        "Ellipse (around start to end)",
    "四角":
        "Rectangle",
    "1/2 (標準)":
        "1/2 (standard)",
    "1/4 (高速)":
        "1/4 (fast)",
    "等倍 (高精度・低速)":
        "Full size (accurate, slow)",
    "黄色 (標準)":
        "Yellow (standard)",
    "赤・太め":
        "Red, thick",
    "水色・控えめ":
        "Light blue, subtle",
    "白・細め":
        "White, thin",
    "黄色の四角":
        "Yellow rectangle",
    "採用":
        "Use",
    "番号":
        "No.",
    "サムネイル":
        "Thumbnail",
    "動画位置":
        "Position",
    "撮影時刻":
        "Recorded",
    "長さ":
        "Duration",
    "大きさ":
        "Size",
    "明るさ":
        "Brightness",
    "判定":
        "Class",
    "後の余白":
        "Time after",
    "自動":
        "Automatic",
    "次の {0} つを1つの流星にまとめます:\n{1}":
        "Merge these {0} into one meteor:\n{1}",
    "マスクを保存しました: {0}\n次の検出から、塗った範囲は調べません。":
        "Mask saved: {0}\nFrom the next detection on, the painted area is not searched.",
    "次の {0} 件を検出結果から削除します:\n{1}":
        "Delete these {0} items from the detection results:\n{1}",
    "まとめたため使われなくなった":
        "no longer used after merging",
    "フレームを読めませんでした":
        "Could not read the frame",
    "動画を開いてください (⌘O)":
        "Open a video (⌘O)",
    "ファイル":
        "File",
    "動画":
        "Video",
    "動画を開く…":
        "Open Video…",
    "(未選択)":
        "(none selected)",
    "検出":
        "Detection",
    "先頭から (例 3:00)":
        "From the start (e.g. 3:00)",
    "最後まで (例 15:30)":
        "To the end (e.g. 15:30)",
    "小さいほど暗い流星も拾うが誤検出が増える":
        "Smaller values catch fainter meteors but give more false detections",
    "流星の線として拾う最小の長さ(1フレームで写る線分、元の解像度)":
        "Minimum length of a line picked up as a meteor (segment in one frame, original resolution)",
    "流星とみなす最小の大きさ(流れた範囲全体の対角、元の解像度)。これより短い光は流星にしない":
        "Minimum size of a meteor (diagonal of the whole path, original resolution). Shorter lights are not counted as meteors",
    "長さを合わせる":
        "Match lengths",
    "自動 ({0})":
        "Automatic ({0})",
    "動画を区間に分けて同時に解析する数。増やすと速くなるが、そのぶん CPU とメモリを使う":
        "Number of video sections analyzed at the same time. More is faster but uses more CPU and memory",
    "動画の読み込み方式。いちばん速い方式は 「uv run meteor bench 動画」で測ると自動に設定されます":
        "How the video is read. Run \"uv run meteor bench <video>\" to measure and set the fastest method automatically",
    "飛行機・人工衛星を除外":
        "Reject aircraft and satellites",
    "開始位置":
        "Start",
    "終了位置":
        "End",
    "感度 (閾値σ)":
        "Sensitivity (threshold σ)",
    "最小の長さ (線分)":
        "Minimum length (segment)",
    "最小の長さ (流星全体)":
        "Minimum length (whole meteor)",
    "レンズの焦点距離":
        "Lens focal length",
    "解析解像度":
        "Analysis resolution",
    "並列数":
        "Parallel workers",
    "読み込み方式":
        "Reading method",
    "赤く塗った範囲(地上風景など)は流星を探しません":
        "Painted red areas (landscape etc.) are not searched for meteors",
    "マスク":
        "Mask",
    "描く・直す…":
        "Draw / Edit…",
    "動画の画面の上に、検出から除外する範囲(地上風景など)を塗ります":
        "Paint the areas to exclude from detection (landscape etc.) over the video frame",
    "ファイル…":
        "File…",
    "前に作ったマスク画像(白 = 調べる、黒 = 除外)を使います":
        "Use a mask image made earlier (white = analyze, black = exclude)",
    "使わない":
        "Don't use",
    "マスク内の候補を選ぶ":
        "Select candidates in mask",
    "いまの検出結果のうち、通り道の半分以上がマスク内にある候補を一覧で選びます(そのまま「選んだ候補を削除」で消せます)":
        "Selects candidates whose path is mostly (half or more) inside the mask (delete them with \"Delete selected\")",
    "検出後、確認せずにすべて書き出す":
        "Export everything after detection without review",
    "検出が終わると、流星と判定したものを書き出し設定に従って自動で書き出します":
        "When detection finishes, everything classified as a meteor is exported with the export settings",
    "検出開始":
        "Start Detection",
    "中止":
        "Stop",
    "カメラ時計の補正":
        "Camera clock correction",
    "補正する (正しい時刻 = カメラ時刻 + ずれ)":
        "Correct (true time = camera time + offset)",
    "ずれ":
        "Offset",
    "または、ある瞬間の正しい時刻から計算:":
        "Or calculate from the true time at one moment:",
    "動画位置 例 3:04.18":
        "Position e.g. 3:04.18",
    "再生位置":
        "Playback position",
    "動画プレビューの現在位置を入れる":
        "Use the current position of the video preview",
    "カメラ時刻":
        "Camera time",
    "例 22:45:06.50":
        "e.g. 22:45:06.50",
    "計算":
        "Calculate",
    "正しい時刻":
        "True time",
    "書き出し":
        "Export",
    "参照…":
        "Browse…",
    "開く":
        "Open",
    "Finder で出力フォルダを開く":
        "Open the output folder in Finder",
    "出力フォルダ":
        "Output folder",
    "動画クリップ (.mp4)":
        "Video clips (.mp4)",
    "静止画 (流星のフレームを比較明合成)":
        "Still image (lighten composite of the meteor frames)",
    "撮影時刻を表示 (タイムスタンプ)":
        "Show recording time (timestamp)",
    "静止画 → 動画 を1本にまとめた動画":
        "Still image → video in one file",
    "比較明合成の静止画を指定秒数表示してから、流星の動画を続けます (_combined.mp4)":
        "Shows the lighten-composite still for the given seconds, then the meteor clip (_combined.mp4)",
    "全流星を1本の動画に結合する":
        "Join all meteors into one video",
    "書き出した動画(まとめた動画があればそちら)を時刻順に結合します (_all_meteors.mp4)":
        "Joins the exported videos (combined videos if any) in time order (_all_meteors.mp4)",
    "チェックした流星だけを1本の動画に結合する":
        "Join only the checked meteors into one video",
    "明るい流星だけのまとめ動画などを作るときに。チェックした流星を時刻順に結合し、<動画名>_<名前>.mp4 に保存します。書き出し済みの流星は「作り直さない」をオンにしておくとすぐにできます":
        "For a compilation of, say, only bright meteors. Joins the checked meteors in time order and saves <video>_<name>.mp4. With \"Don't remake exported files\" on, already exported meteors are joined right away",
    "ファイル名に付ける名前 (例 bright → C0088_bright.mp4)":
        "Name added to the file name (e.g. bright → C0088_bright.mp4)",
    "　静止画の表示時間":
        "   Still image duration",
    "音声を削除 (無音で書き出す)":
        "Remove audio (export silent)",
    "　ファイル名に付ける名前":
        "   Name added to the file name",
    "静止画の形式":
        "Still image format",
    "前の余白":
        "Time before",
    "流星痕が見えているあいだ後の余白を延ばす":
        "Extend the time after while a meteor train is visible",
    "流星が消えた後も通り道に光が残っていれば、その長さを測って後の余白を延ばします(痕の無い流星はそのまま)":
        "If light stays on the path after the meteor is gone, its duration is measured and the time after is extended (meteors without a train are unchanged)",
    "測った痕の長さに加える余裕。淡い痕まで残したいときは大きく":
        "Margin added to the measured train length. Larger keeps faint trains longer",
    "流星ごとの後の余白は、一覧の「後の余白」をダブルクリックして指定できます":
        "The time after can be set per meteor by double-clicking \"Time after\" in the list",
    "書き出し済みのファイルは作り直さない":
        "Don't remake exported files",
    "中断した書き出しを続きから行うときに使います。設定を変えて作り直すときはオフにしてください":
        "Use this to continue an interrupted export. Turn it off when remaking files with new settings",
    "チェックした流星を書き出す":
        "Export Checked Meteors",
    "複数の動画を確認なしで「検出→書き出し」":
        "Detect → export several videos without review",
    "左の検出・時計補正・書き出しの設定で、全動画を最初から最後まで処理します。SDカードのフォルダ(例 CLIP)を追加すると中の動画をすべて処理します。":
        "Processes all videos from start to end with the detection, clock and export settings on the left. Adding an SD card folder (e.g. CLIP) processes every video in it.",
    "完了済みの動画はスキップ (中断した一括処理を続きから行う)":
        "Skip finished videos (continue an interrupted batch)",
    "書き出しまで終わった動画は飛ばし、途中の動画は続きから処理します。設定を変えて全部作り直すときはオフにしてください":
        "Skips videos that were exported to the end and continues videos that stopped midway. Turn it off to remake everything with new settings",
    "一括処理を開始":
        "Start Batch",
    "動画 %v / %m":
        "Video %v / %m",
    "検出結果":
        "Detection Results",
    "除外された候補も表示":
        "Show rejected candidates",
    "すべてチェック":
        "Check all",
    "すべて外す":
        "Uncheck all",
    "余白を指定した流星だけ":
        "Only meteors with a set time after",
    "一覧の「後の余白」を個別に指定した流星だけにチェックを付けます":
        "Checks only the meteors whose \"Time after\" was set individually",
    "選んだ流星を1つにまとめる":
        "Merge selected into one meteor",
    "1つの流星が2つ以上に分かれて検出されたとき、選んだものを1つの流星として扱います(⌘ / shift で複数選択)":
        "When one meteor was detected as two or more pieces, treats the selected ones as one meteor (⌘ / shift to select several)",
    "まとめを元に戻す":
        "Undo merge",
    "選んだ候補を削除":
        "Delete selected",
    "地上風景などの誤検出を、検出結果と保存済みの JSON から取り除きます(delete キーでも削除できます)":
        "Removes false detections such as landscape from the results and the saved JSON (the delete key also works)",
    "選んだ流星だけチェック":
        "Check only selected",
    "一覧で選んだ(青く反転させた)行だけをチェックします。⌘ / shift を押しながら行をクリックすると複数選べます":
        "Checks only the rows selected (highlighted in blue). ⌘ / shift-click to select several",
    "番号でチェック…":
        "Check by number…",
    "書き出しファイルの番号を入力して、その流星だけをチェックします(例 53, 85, 92-94)":
        "Enter export file numbers to check only those meteors (e.g. 53, 85, 92-94)",
    "⌘ / shift を押しながらクリックすると複数選べます":
        "⌘ / shift-click to select several",
    "「番号」「長さ」「大きさ」「明るさ」の見出しをクリックすると並べ替えます(もう一度で逆順、ほかの見出しで時刻順)":
        "Click the \"No.\", \"Duration\", \"Size\" or \"Brightness\" header to sort (again to reverse, another header for time order)",
    "一括処理":
        "Batch",
    "動画結合":
        "Join Videos",
    "流星を選択するとプレビューを表示します":
        "Select a meteor to see the preview",
    "静止画 (比較明)":
        "Still (lighten)",
    "▶ 再生":
        "▶ Play",
    "流星の前後をくり返し":
        "Loop around the meteor",
    "静止画の流星を囲む (暗い流星を見つけやすく)":
        "Circle meteors on the still (easier to find faint ones)",
    "まとめ動画の静止画に、検出した流星を楕円(または四角)で囲みます":
        "Circles each detected meteor with an ellipse (or rectangle) on the still of the combined video",
    "静止画ファイルにも付ける":
        "Also on still image files",
    "枠の色を選ぶ":
        "Choose highlight color",
    "形":
        "Shape",
    "色":
        "Color",
    "不透明度":
        "Opacity",
    "保存しておいた枠の設定を呼び出す":
        "Recall a saved highlight setting",
    "登録":
        "Save",
    "今の色・不透明度・太さをお気に入りに登録":
        "Save the current color, opacity and width as a favorite",
    "削除":
        "Delete",
    "お気に入り":
        "Favorites",
    "枠の色":
        "Highlight color",
    "選んでください…":
        "Choose…",
    "お気に入りに登録":
        "Save as favorite",
    "名前:":
        "Name:",
    "動画を開く":
        "Open Video",
    "動画 (*.mp4 *.MP4 *.mov *.MOV *.mts *.MTS *.avi);;すべて (*)":
        "Videos (*.mp4 *.MP4 *.mov *.MOV *.mts *.MTS *.avi);;All files (*)",
    "{0}×{1}  {2:.3f} fps  長さ {3}":
        "{0}×{1}  {2:.3f} fps  duration {3}",
    "{0} を開きました":
        "Opened {0}",
    "検出中…":
        "Detecting…",
    "前回、この動画を同じ設定で {0} まで検出して中断しています。\n続きから再開しますか?":
        "Detection of this video with the same settings stopped at {0} last time.\nContinue from there?",
    "続きから再開":
        "Continue",
    "最初から検出":
        "Start over",
    "キャンセル":
        "Cancel",
    "完了: 流星 {0} 件 / 除外 {1} 件 ({2:.0f} 秒)":
        "Done: {0} meteors / {1} rejected ({2:.0f} s)",
    "エラー":
        "Error",
    "検出に失敗しました:\n{0}":
        "Detection failed:\n{0}",
    "中止: 約 {0:.0f}% 検出済み (流星 {1} 件)。「検出開始」で続きから再開できます":
        "Stopped: about {0:.0f}% detected ({1} meteors). \"Start Detection\" continues from here",
    "検出結果: 流星 {0} 件 / 除外 {1} 件  —  書き出し対象 {2} 件":
        "Results: {0} meteors / {1} rejected  —  {2} to export",
    "指定 {0:.1f} 秒":
        "set {0:.1f} s",
    "自動 (痕なし)":
        "automatic (no train)",
    "この流星の後の余白(秒)。空欄にすると自動(書き出し欄の設定)に戻ります:":
        "Time after for this meteor (s). Leave empty to go back to automatic (the export setting):",
    "番号でチェック":
        "Check by number",
    "チェックする流星の番号(書き出しファイルの番号)。カンマか空白で区切り、範囲は 92-94 のように書けます:":
        "Numbers of the meteors to check (export file numbers). Separate with commas or spaces; ranges like 92-94:",
    "\n\n※ 時間が {0:.1f} 秒離れています。同じ流星か確認してください。":
        "\n\n* They are {0:.1f} s apart. Make sure this is the same meteor.",
    "{0} mm に合わせました: 線分 {1} px、流星全体 {2} px":
        "Matched {0} mm: segment {1} px, whole meteor {2} px",
    "マスク画像を選ぶ":
        "Choose mask image",
    "画像 (*.png *.jpg *.tif)":
        "Images (*.png *.jpg *.tif)",
    "\n  …ほか {0} 件":
        "\n  …and {0} more",
    "\n\n保存済みの {0} からも削除します(直す前の JSON は同じフォルダの「上書き前」フォルダに残します)。":
        "\n\nThey are also removed from the saved {0} (the JSON before the change is kept in the \"Previous versions\" folder next to it).",
    "{0}、前に書き出したファイルがあります:\n{1}\n\nゴミ箱に移動しますか?(残すと、全流星を結合した動画に入ってしまいます)":
        "{0}, there are files exported earlier:\n{1}\n\nMove them to the Trash? (If kept, they end up in the video that joins all meteors)",
    "プレビューを作成中…":
        "Making preview…",
    "{0:%H:%M:%S}.{1:02d} (補正前)":
        "{0:%H:%M:%S}.{1:02d} (uncorrected)",
    "書き出し中…":
        "Exporting…",
    "{0} ファイルを書き出しました ({1:.0f} 秒){2}<br>{3}":
        "Exported {0} files ({1:.0f} s){2}<br>{3}",
    "中止しました ({0} ファイルは書き出し済み)。<br>続きは「書き出し済みのファイルは作り直さない」をオンにしてもう一度書き出してください":
        "Stopped ({0} files already exported).<br>To continue, turn on \"Don't remake exported files\" and export again",
    "書き出しに失敗しました:\n{0}{1}":
        "Export failed:\n{0}{1}",
    "一括処理する動画":
        "Videos to process",
    "動画 (*.mp4 *.MP4 *.mov *.MOV *.mts *.MTS *.avi *.mxf *.MXF);;すべて (*)":
        "Videos (*.mp4 *.MP4 *.mov *.MOV *.mts *.MTS *.avi *.mxf *.MXF);;All files (*)",
    "動画が入ったフォルダ (SDカードなど)":
        "Folder with videos (SD card etc.)",
    "好きな動画を並べた順に1本に結合します。別の動画・別の夜の流星も混ぜられます。Finder から動画をドロップして追加、ドラッグで並べ替えできます。このアプリで書き出した動画どうしならすぐに結合できます(大きさや音声の有無が違う動画が混ざるときは、そろえて変換するので時間がかかります)。":
        "Joins any videos into one, in the order listed. Meteors from other videos or other nights can be mixed. Drop videos from Finder to add them and drag to reorder. Videos exported by this app join right away (if sizes or audio differ, they are converted to a common format first, which takes time).",
    "動画を追加…":
        "Add Videos…",
    "チェックした流星を追加":
        "Add checked meteors",
    "検出結果でチェックした流星の、書き出し済みの動画を追加します(「静止画 → 動画」がオンならそちらの動画)":
        "Adds the exported videos of the meteors checked in the detection results (the \"still → video\" files if that option is on)",
    "例 /Volumes/…/ふたご座流星群_明るい流星.mp4":
        "e.g. /Volumes/…/Geminids_bright_meteors.mp4",
    "音声を削除":
        "Remove audio",
    "結合した動画に音声を入れません(風の音などを消したいとき)":
        "No audio in the joined video (e.g. to remove wind noise)",
    "結合":
        "Join",
    "結合する動画を選ぶ":
        "Choose videos to join",
    "動画 (*.mp4 *.MP4 *.mov *.MOV *.m4v)":
        "Videos (*.mp4 *.MP4 *.mov *.MOV *.m4v)",
    "結合した動画の保存先":
        "Where to save the joined video",
    "準備しています…":
        "Preparing…",
    "結合できませんでした:\n{0}":
        "Could not join the videos:\n{0}",
    "{0}/{1}  {2} を検出中…":
        "{0}/{1}  detecting {2}…",
    "%p%   流星 {0} 件":
        "%p%   {0} meteors",
    "完了":
        "Done",
    "中止 ({0}/{1} 本まで)":
        "Stopped (after {0}/{1} videos)",
    "検出結果を保存":
        "Save Detection Results",
    "検出結果を開く":
        "Open Detection Results",
    "検出結果を開く…":
        "Open Detection Results…",
    "検出結果を保存…":
        "Save Detection Results…",
    " ・bench の結果":
        " · bench result",
    " 秒":
        " s",
    "余裕 +":
        "Margin +",
    "上限":
        "Max",
    "フォルダを追加…":
        "Add Folder…",
    "クリア":
        "Clear",
    "太さ":
        "Width",
    "録画開始 {0:%Y-%m-%d %H:%M:%S} {1}  ({2})":
        "Recording start {0:%Y-%m-%d %H:%M:%S} {1}  ({2})",
    "<span style='color:#e8a33d'>撮影時刻XMLなし (時刻表示・補正は不可)</span>":
        "<span style='color:#e8a33d'>No recording-time XML (time display and correction unavailable)</span>",
    "約 {0:.0f}%":
        "about {0:.0f}%",
    "中止しています…":
        "Stopping…",
    "{0} / {1}  ({2:.0f} fps, 残り約 {3})   流星 {4} 件":
        "{0} / {1}  ({2:.0f} fps, about {3} left)   {4} meteors",
    "{0:.2f} 秒 ({1}f)":
        "{0:.2f} s ({1}f)",
    "痕 {0:.1f} 秒 → {1:.1f} 秒":
        "train {0:.1f} s → {1:.1f} s",
    "後の余白を個別に指定した流星はありません":
        "No meteor has an individually set time after",
    "一覧で流星を選んでください":
        "Select a meteor in the list",
    "まとめる流星を2つ以上選んでください(⌘ / shift を押しながらクリック)":
        "Select two or more meteors to merge (⌘ / shift-click)",
    "先に動画を開いてください(画面の上に塗ります)":
        "Open a video first (the mask is painted over it)",
    "\n\nいまの検出結果のうち、マスク内にある候補 {0} 件を一覧で選びました。誤検出なら「選んだ候補を削除」で消せます。":
        "\n\nIn the current results, {0} candidates inside the mask are selected in the list. If they are false detections, remove them with \"Delete selected\".",
    "マスク内の候補: {0} 件を選びました":
        "Candidates in mask: {0} selected",
    "削除する候補を一覧で選んでください(⌘ / shift を押しながらクリックで複数選べます)":
        "Select the candidates to delete in the list (⌘ / shift-click for several)",
    "{0} 件を削除し、{1} を更新しました":
        "Deleted {0} and updated {1}",
    "{0} 件を削除しました":
        "Deleted {0}",
    "削除した候補の":
        "For the deleted candidates",
    "まとめた流星を選んでください(元に戻せるのは、アプリを閉じるまでにまとめたものだけです)":
        "Select a merged meteor (only merges made since the app was opened can be undone)",
    "❚❚ 一時停止":
        "❚❚ Pause",
    "<span style='color:#e8a33d'>SDカードのカメラ用フォルダは出力先にできません</span>":
        "<span style='color:#e8a33d'>The camera folders of an SD card cannot be the output</span>",
    "SDカードのカメラ用フォルダ(PRIVATE / DCIM 等)には書き出せません。\n出力フォルダを変更してください。":
        "Cannot export into the camera folders of an SD card (PRIVATE / DCIM etc.).\nPlease change the output folder.",
    "出力フォルダに、同じ名前のファイルが {0} 個あります。":
        "The output folder already has {0} files with the same names.",
    "{0}\n\n上書きする場合、前のファイルはゴミ箱へ移します(ゴミ箱が使えないドライブでは、出力フォルダの「上書き前」フォルダへ移します)。":
        "{0}\n\nIf overwritten, the previous files are moved to the Trash (on drives without a Trash, to the \"Previous versions\" folder in the output folder).",
    "上書きする":
        "Overwrite",
    "今あるファイルは残す":
        "Keep existing files",
    "やめる":
        "Cancel",
    "書き出す内容(動画・静止画・まとめた動画)を選んでください":
        "Choose what to export (clips, stills, combined videos)",
    "上書き前の {0} ファイルはゴミ箱へ移しました":
        "Moved {0} previous files to the Trash",
    "上書き前の {0} ファイルは「上書き前」フォルダへ移しました":
        "Moved {0} previous files to the \"Previous versions\" folder",
    "{0} は残し、別の名前で作りました":
        "Kept {0} and made a new one with another name",
    "上へ":
        "Up",
    "下へ":
        "Down",
    "外す":
        "Remove",
    "撮影時刻順に並べる":
        "Sort by recording time",
    "保存先":
        "Save to",
    "まだ書き出していない流星が {0} 件あります。先に「チェックした流星を書き出す」で書き出してから追加してください。":
        "{0} meteors have not been exported yet. Export them first with \"Export Checked Meteors\" and then add them.",
    "SDカードのカメラ用フォルダには保存できません":
        "Cannot save into the camera folders of an SD card",
    "結合する動画と同じファイルには保存できません":
        "Cannot save over one of the videos being joined",
    "{0} は既にあります。上書きしますか?\n前のファイルはゴミ箱へ移します(ゴミ箱が使えないドライブでは同じフォルダの「上書き前」フォルダへ移します)。":
        "{0} already exists. Overwrite it?\nThe previous file is moved to the Trash (on drives without a Trash, to the \"Previous versions\" folder next to it).",
    "前のファイルはゴミ箱へ移しました。":
        "Moved the previous file to the Trash.",
    "前のファイルは {0} に移しました。":
        "Moved the previous file to {0}.",
    "中止しました。":
        "Stopped.",
    "{0} 本を処理します → {1}":
        "Processing {0} videos → {1}",
    "保存しました: {0}":
        "Saved: {0}",
    "この動画には撮影時刻XMLが無いため使えません":
        "Not available because this video has no recording-time XML",
    "#{0} を書き出し中…":
        "Exporting #{0}…",
    "チェックした流星を1本に結合しています…":
        "Joining the checked meteors into one video…",
    "この環境では動画プレビューを利用できません":
        "Video preview is not available in this environment",
    "動画を開けません:\n{0}":
        "Cannot open the video:\n{0}",
    "開始・終了位置は 3:04 や 184.2 の形式で入力してください":
        "Enter the start and end positions like 3:04 or 184.2",
    "除外: {0}":
        "Rejected: {0}",
    "秒数を数字で入力してください (例 5 や 3.5)":
        "Enter the seconds as a number (e.g. 5 or 3.5)",
    "番号として読めない部分があります: {0}":
        "Some parts cannot be read as numbers: {0}",
    "一覧に無い番号: ":
        "Numbers not in the list: ",
    "  {0}  ({1:.2f} 秒)":
        "  {0}  ({1:.2f} s)",
    "<span style='color:#e8a33d'>見つかりません: {0}</span>":
        "<span style='color:#e8a33d'>Not found: {0}</span>",
    "マスクの画面を開けません:\n{0}":
        "Cannot open the mask editor:\n{0}",
    "ゴミ箱に移せなかったファイル:\n":
        "Files that could not be moved to the Trash:\n",
    "補正後の録画開始: {0}":
        "Corrected recording start: {0}",
    "動画位置を入力してください":
        "Enter a video position",
    "計算できません: {0}":
        "Cannot calculate: {0}",
    "この動画の出力先: {0}":
        "Output for this video: {0}",
    "動画ごとに「撮影日_ファイル名」のフォルダを作ります":
        "A 'date_filename' folder is made for each video",
    "出力フォルダを作れません:\n{0}":
        "Cannot create the output folder:\n{0}",
    "書き出す流星にチェックを入れてください":
        "Check the meteors to export",
    "書き出しを中止しました。":
        "Export stopped.",
    "そのフォルダに動画が見つかりませんでした":
        "No videos found in that folder",
    "結合した動画.mp4":
        "joined video.mp4",
    "結合しました":
        "Joined",
    "  (時計補正 {0:+.2f} 秒)":
        "  (clock correction {0:+.2f} s)",
    "検出中":
        "Detecting",
    "書き出し中":
        "Exporting",
    "読み込めません:\n{0}":
        "Cannot read:\n{0}",
    "{0} の場所を指定":
        "Locate {0}",
    "#{0} のプレビューを作れませんでした: {1}":
        "Could not make the preview of #{0}: {1}",
    "全流星を1本に結合しています…":
        "Joining all meteors into one video…",
    "  → {0}  ({1} ファイル)":
        "  → {0}  ({1} files)",
    "  中止しました (途中経過は保存済み。もう一度「一括処理を開始」で続きから)":
        "  Stopped (progress is saved; \"Start Batch\" again continues from here)",
    "  エラー: {0}: {1}":
        "  Error: {0}: {1}",
    "  番号 {0:03d}":
        "  No. {0:03d}",
    "<br>(カメラ {0:%H:%M:%S}, ずれ {1:+.2f} 秒)":
        "<br>(camera {0:%H:%M:%S}, offset {1:+.2f} s)",
    " (形式が違う動画があったため、そろえて変換しました)":
        " (converted to a common format because the videos differed)",
    "{0}: 処理 {1} 本 / 流星 {2} 件 / {3} ファイル":
        "{0}: processed {1} videos / {2} meteors / {3} files",
    " / エラー {0} 本":
        " / {0} errors",
    "(「流星の前後の動画」か「静止画 → 動画」を書き出してください)":
        "(export \"video clips\" or \"still → video\")",
    "番号 {0:03d}  ":
        "No. {0:03d}  ",
    " / スキップ {0} 本":
        " / {0} skipped",
    "結合する動画が見つかりません: 番号 ":
        "Videos to join not found: No. ",
    "ffprobe が見つかりません (brew install ffmpeg)":
        "ffprobe not found (brew install ffmpeg)",
    "動画を読めません: {0}\n{1}":
        "Cannot read the video: {0}\n{1}",
    "映像がありません: {0}":
        "No video stream: {0}",
    "結合する動画と同じファイルには保存できません: {0}":
        "Cannot save over one of the videos being joined: {0}",
    "結合しています…":
        "Joining…",
    "{0} の変換に失敗しました:\n{1}":
        "Converting {0} failed:\n{1}",
    "形式をそろえています ({0}/{1}) {2}":
        "Converting to a common format ({0}/{1}) {2}",
    "フレームを読めません: {0}":
        "Cannot read a frame: {0}",
    "マスクを読めません: {0}":
        "Cannot read the mask: {0}",
    "マスクを保存できません: {0}":
        "Cannot save the mask: {0}",
    "マスク — 検出から除外する範囲(地上風景など)を塗る":
        "Mask — paint the areas to exclude from detection (landscape etc.)",
    "赤く塗った範囲は流星を探しません。地上風景・建物・街灯など、誤検出が出る場所を塗ってください。多角形: クリックで頂点を置き、ダブルクリック(または return キー)で閉じて塗る。esc で描きかけの多角形を取り消し、⌘Z で1つ前に戻す。":
        "Areas painted red are not searched for meteors. Paint landscape, buildings, street lights and other places that cause false detections. Polygon: click to place points, double-click (or return) to close and fill. esc cancels an unfinished polygon, ⌘Z undoes.",
    "1つ戻す":
        "Undo",
    "全部消す":
        "Clear all",
    "保存して使う":
        "Save and Use",
    "除外する範囲: 画面の {0:.0f}%   保存先: {1}":
        "Excluded area: {0:.0f}% of the frame   Save to: {1}",
    "多角形で塗る":
        "Paint polygon",
    "ブラシで塗る":
        "Paint with brush",
    "消しゴム":
        "Eraser",
    "時刻の形式が不正です: {0} (例: 22:44:55.20)":
        "Invalid time format: {0} (e.g. 22:44:55.20)",
    "CreationDate がありません: {0}":
        "No CreationDate: {0}",
    "色は #RRGGBB で指定してください: {0}":
        "Specify the color as #RRGGBB: {0}",
    "ソフトウェア":
        "Software",
    "ハードウェア (VideoToolbox)":
        "Hardware (VideoToolbox)",
    "ハードウェア + GPU で縮小":
        "Hardware + GPU scaling",
    "動画を開けません: {0}":
        "Cannot open the video: {0}",
    "ffmpeg が見つかりません":
        "ffmpeg not found",
    "ffmpeg で動画を読めません: {0}":
        "ffmpeg cannot read the video: {0}",
    "OpenCV・1並列 (従来の方式)":
        "OpenCV · 1 worker (old method)",
    "。":
        ". ",
    "流星検出・切り出し・静止画作成ツール。":
        "Meteor detection, clip extraction and still-image tool.",
    "動画の基本情報を表示。":
        "Show basic information about a video.",
    "流星候補を検出して JSON に保存。Ctrl+C で中断しても、同じコマンドで続きから再開できる。":
        "Detect meteor candidates and save them to JSON. If interrupted with Ctrl+C, the same command continues where it stopped.",
    "検出結果からクリップと静止画を書き出す。\n\n時計補正は指定がなければ JSON に保存された値を使う。":
        "Export clips and still images from detection results.\n\nIf no clock correction is given, the value saved in the JSON is used.",
    "動画ファイル・フォルダ(SDカード等)をまとめて、確認なしで検出→書き出し。\n\nCtrl+C で中断しても、同じコマンドで続きから再開する(終わった動画は飛ばし、\n途中の動画は検出の途中経過・未作成のファイルから続ける)。":
        "Detect and export many video files or folders (SD card etc.) without review.\n\nIf interrupted with Ctrl+C, the same command continues where it stopped (finished videos are\nskipped; unfinished ones continue from the saved detection progress and missing files).",
    "読み込み方式・並列数ごとの検出の速さを測り、いちばん速い設定を保存する。":
        "Measure detection speed for each reading method and number of workers, and save the fastest setting.",
    "指定区間のフレームから静止画を作成。":
        "Make a still image from the frames in the given range.",
    "検出 → 切り出し → 静止画 を一括実行。":
        "Run detection → clip extraction → still images in one go.",
    "好きな動画を指定した順に1本に結合する(形式が違う動画が混ざっていてもよい)。":
        "Join any videos into one in the given order (videos of different formats can be mixed).",
    "静止画 (切り出した範囲の全フレームを比較明合成)":
        "Still image (lighten composite of all frames in the clip)",
    "前後の余白(流星痕で延ばした分も含む)の全フレームを比較明合成します (_full.tif など)。流星痕も写りますが、範囲が長いと星も線になります":
        "Lighten-composites every frame including the time before and after (and any extension for a meteor train) (_full.tif etc.). The train is included, but over a long range the stars become lines too",
    "切り出した範囲の全フレームを比較明合成した静止画も作る (_full.tif など)":
        "Also make a still image that lighten-composites all frames of the clip (_full.tif etc.)",
    '指定した範囲にフレームがありません: {0}':
        'No frames in the given range: {0}',
    'フレームを読めませんでした: {0}':
        'Could not read frames: {0}',
    '画面の大きさが違う動画は1枚に合成できません: {0}':
        'Videos with different frame sizes cannot be combined into one image: {0}',
    '{0} を合成中… ({1}/{2})':
        'Compositing {0}… ({1}/{2})',
    '検出結果でチェックした流星の、書き出し済みの動画クリップを追加します':
        'Adds the exported video clips of the meteors checked in the detection results',
    '先頭から (例 0:05)':
        'From the start (e.g. 0:05)',
    '最後まで (例 0:20)':
        'To the end (e.g. 0:20)',
    '範囲 (各動画の)':
        'Range (in each video)',
    '「全部の動画を1枚に」は、画面の大きさがそろった動画どうしで使えます':
        '"All videos in one image" works only for videos with the same frame size',
    'まとめ方':
        'Output',
    '形式':
        'Format',
    '空欄なら1本目の動画と同じフォルダ':
        'Empty = the folder of the first video',
    '保存先フォルダ':
        'Save to folder',
    '動画 (*.mp4 *.MP4 *.mov *.MOV *.m4v *.mts *.MTS *.avi)':
        'Videos (*.mp4 *.MP4 *.mov *.MOV *.m4v *.mts *.MTS *.avi)',
    '静止画の保存先フォルダ':
        'Folder for the still images',
    '動画ごとに1枚':
        'One image per video',
    '全部の動画を1枚に':
        'All videos in one image',
    '範囲の終わりは始めより後にしてください':
        'The end of the range must be after the start',
    'SDカードのカメラ用フォルダには保存できません。保存先フォルダを指定してください':
        'Cannot save into the camera folders of an SD card. Choose a folder to save to',
    '範囲は 0:05 や 12.5 のように入れてください':
        'Enter the range like 0:05 or 12.5',
    'このフォルダには保存できません。保存先フォルダを指定してください:\n{0}':
        'Cannot save in this folder. Choose a folder to save to:\n{0}',
    '保存先フォルダを作れません:\n{0}':
        'Cannot create the folder:\n{0}',
    '{0} 枚の静止画を保存しました:':
        'Saved {0} still image(s):',
    '{0} から取り出し中… ({1}/{2})':
        'Extracting from {0}… ({1}/{2})',
    '{0}_ほか{1}本_{2}':
        '{0}_and_{1}_more_{2}',
    '動画フレーム合成':
        'Frame Composite',
    'フレーム静止画抽出':
        'Extract Frames',
    '選んだ動画の全フレーム(範囲を指定すればその部分)を合成して、静止画を作ります。比較明は流星や流星痕を写し込み、平均・中央値はノイズの少ない星空(背景)になります。動画ごとに1枚、または全部の動画を1枚にできます。Finder から動画をドロップして追加できます。撮影時刻を入れて書き出した動画では、時刻の文字も重なって写ります(時刻なしで書き出した動画を使うときれいです)。':
        'Makes still images by compositing every frame of the chosen videos (or the given range). Lighten keeps meteors and meteor trains; mean and median give a low-noise starry sky (background). One image per video, or all videos in one image. Drop videos from Finder to add them. In videos exported with the recording time, the time text overlaps too (videos exported without the time give a clean result).',
    '平均・中央値はノイズが減りますが、流星のような一瞬の光は消えます。中央値は多いときは等間隔に選んだ 100 フレームで計算します':
        'Mean and median reduce noise, but brief flashes such as meteors disappear. With many frames, median uses 100 evenly spaced frames',
    '合成方法':
        'Method',
    '合成':
        'Composite',
    '選んだ動画のフレームを、そのまま1枚ずつ静止画として保存します。一定の間隔で(1 フレームごとなら全フレーム)、または時刻を指定して取り出せます。Finder から動画をドロップして追加できます。':
        'Saves frames of the chosen videos as individual still images, at a regular interval (every 1 frame = all frames) or at given times. Drop videos from Finder to add them.',
    '取り出し方':
        'How',
    ' フレームごと':
        ' frame(s)',
    '1 なら範囲内の全フレーム。24p の動画で 24 なら約1秒ごと':
        '1 = every frame in the range. 24 in a 24p video = about every second',
    '間隔':
        'Every',
    '例 0:05, 0:07.5, 1:02:03 (各動画の先頭からの時刻)':
        'e.g. 0:05, 0:07.5, 1:02:03 (time from the start of each video)',
    '時刻':
        'Times',
    '空欄なら動画と同じフォルダの「<動画名>_frames」':
        'Empty = "<video>_frames" in the folder of the video',
    '取り出す':
        'Extract',
    '中止しました。(それまでに保存した静止画は残っています)':
        'Stopped. (Images saved so far are kept)',
    '比較明 (明るいところを残す)':
        'Lighten (keep the brightest)',
    '平均':
        'Mean',
    '中央値':
        'Median',
    '合成する動画を選ぶ':
        'Choose videos to composite',
    '一定の間隔で':
        'At a regular interval',
    '時刻を指定':
        'At given times',
    '静止画を取り出す動画を選ぶ':
        'Choose videos to extract frames from',
    '合成できませんでした:\n{0}':
        'Could not make the composite:\n{0}',
    '時刻は 0:05, 0:07.5 のように入れてください':
        'Enter times like 0:05, 0:07.5',
    '静止画を取り出せませんでした:\n{0}':
        'Could not extract the frames:\n{0}',
    '{0} 枚の静止画を作ります。続けますか?':
        'This will make {0} still images. Continue?',
    '撮影したレンズの焦点距離(フルサイズ換算)。「長さを合わせる」で、35mm・24p 基準の長さ 25 px / 60 px をこの焦点距離に換算します。動画を開いていれば、フレームレートも考えます(30p なら線分を約 0.8 倍)':
        'Focal length of the lens (full-frame equivalent). "Match lengths" converts the lengths for a 35mm lens at 24p (25 px / 60 px) to this focal length. If a video is open, its frame rate is taken into account too (segments about 0.8× at 30p)',
    '{0} mm・{3:.2f} fps に合わせました: 線分 {1} px、流星全体 {2} px':
        'Matched to {0} mm, {3:.2f} fps: segment {1} px, whole meteor {2} px',
    '除外: 飛行機・鳥など':
        'Rejected: aircraft, birds, etc.',
}
