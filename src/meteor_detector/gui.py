"""流星検出 GUI (PySide6)。

起動: uv run meteor-gui  (または MeteorDetector.command をダブルクリック)

構成:
  左パネル  … 動画情報 / 検出設定・進捗 / 時計補正 / 書き出し
  右上      … 検出結果の一覧(サムネイル・採用チェック・除外理由)
  右下      … プレビュー(比較明合成の静止画 / 前後を含む動画再生)
重い処理(検出・サムネイル作成・書き出し)は別スレッドで実行し、画面は固まらない。
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import (
    QObject,
    QPointF,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QThread,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QIcon,
    QImage,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import checkpoint as ckpt
from .batch import (
    DEFAULT_OUTBASE,
    VideoResult,
    find_videos,
    is_camera_card_path,
    output_dir,
    process_video,
)
from .detect import (
    DetectionCancelled,
    DetectParams,
    classify,
    default_workers,
    detect,
    group_hits,
    resolve_end,
)
from .extract import (
    ExportCancelled,
    digest_path,
    digest_segments,
    export_event,
    find_font,
    make_digest,
)
from .meta import ClipMeta, load_meta
from .models import LineHit, MeteorEvent, load_events, load_json, save_events
from .stamp import DEFAULT_BOX_COLOR, highlight_shape
from .video import (
    HWACCEL_LABELS,
    VideoInfo,
    available_hwaccels,
    iter_frames,
    load_speed_config,
    probe,
    resolve_hwaccel,
)

try:  # 動画プレビュー(環境によっては無いこともある)
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PySide6.QtMultimediaWidgets import QVideoWidget

    HAS_MULTIMEDIA = True
except ImportError:  # pragma: no cover  (動画プレビューなしで動かす)
    HAS_MULTIMEDIA = False

APP_NAME = "Meteor Detector"
REJECT_LABELS = {
    None: "流星",
    "track": "除外: 飛行機・衛星",
    "long": "除外: 長時間の光跡",
    "noise": "除外: ノイズ",
}
FORMATS = {"TIFF (16bit)": "tif", "PNG": "png", "JPEG": "jpg"}
BOX_SHAPES = {"楕円 (始点〜終点を囲む)": "ellipse", "四角": "rect"}
DEFAULT_BOX_FAVORITES = [
    {"name": "黄色 (標準)", "shape": "ellipse", "color": "#FFD200", "opacity": 0.8, "thickness": 0},
    {"name": "赤・太め", "shape": "ellipse", "color": "#FF3B30", "opacity": 0.7, "thickness": 10},
    {"name": "水色・控えめ", "shape": "ellipse", "color": "#5AC8FA", "opacity": 0.5, "thickness": 0},
    {"name": "白・細め", "shape": "ellipse", "color": "#FFFFFF", "opacity": 0.6, "thickness": 3},
    {"name": "黄色の四角", "shape": "rect", "color": "#FFD200", "opacity": 0.8, "thickness": 0},
]
SCALES = {"1/2 (標準)": 0.5, "1/4 (高速)": 0.25, "等倍 (高精度・低速)": 1.0}


# ---------------------------------------------------------------- 時間の表記
def fmt_pos(sec: float) -> str:
    """動画上の位置 → 'm:ss.ss' (1時間以上は 'h:mm:ss.ss')。"""
    sec = max(0.0, sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}" if h >= 1 else f"{int(m)}:{s:05.2f}"


def parse_pos(text: str) -> float | None:
    """'184.2' / '3:04.2' / '1:02:03' → 秒。空欄は None。"""
    t = text.strip()
    if not t:
        return None
    sec = 0.0
    for part in t.split(":"):
        sec = sec * 60 + float(part)
    return sec


# ---------------------------------------------------------------- 画像変換
def to_pixmap(rgb: np.ndarray) -> QPixmap:
    h, w = rgb.shape[:2]
    rgb = np.ascontiguousarray(rgb)
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img.copy())


def event_images(info: VideoInfo, ev: MeteorEvent) -> tuple[np.ndarray, np.ndarray]:
    """流星区間の比較明合成から (サムネイル用の切り抜き, プレビュー用の全体縮小) を作る。"""
    acc = None
    for _, f in iter_frames(info.path, ev.start_frame, ev.end_frame + 1):
        acc = f if acc is None else np.maximum(acc, f)
    if acc is None:
        raise RuntimeError("フレームを読めませんでした")
    rgb = cv2.cvtColor(acc, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    x, y, bw, bh = ev.bbox
    cx, cy = x + bw / 2, y + bh / 2
    half = int(max(bw, bh, 240) * 0.8)
    x0, y0 = int(max(0, min(w - 2 * half, cx - half))), int(max(0, min(h - 2 * half, cy - half)))
    crop = rgb[y0:y0 + 2 * half, x0:x0 + 2 * half]
    thumb = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
    scale = min(1.0, 1600 / w)
    prev = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return thumb, prev


# ---------------------------------------------------------------- ワーカー
class DetectWorker(QObject):
    progress = Signal(int, int)
    finished = Signal(object, object)
    failed = Signal(str)
    cancelled = Signal(object, object, float)   # 途中までの流星, 除外, 検出が終わった割合

    def __init__(self, video: Path, params: DetectParams, start: int, end: int | None,
                 checkpoint: Path | None = None, resume: bool = True, workers: int = 1,
                 hwaccel: str = "auto"):
        super().__init__()
        self.video, self.params, self.start, self.end = video, params, start, end
        self.checkpoint, self.resume, self.workers = checkpoint, resume, workers
        self.hwaccel = hwaccel
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @Slot()
    def run(self) -> None:
        try:
            m, r = detect(self.video, self.params, self.start, self.end,
                          progress=self.progress.emit, cancel=lambda: self._cancel,
                          checkpoint=self.checkpoint, resume=self.resume, workers=self.workers,
                          hwaccel=self.hwaccel)
        except DetectionCancelled as c:
            pm, pr = classify(group_hits(c.hits, c.fps, self.params), self.params)
            self.cancelled.emit(pm, pr, c.fraction)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")
        else:
            self.finished.emit(m, r)


class ThumbWorker(QObject):
    image = Signal(int, object, object)   # 項目番号, サムネイル, プレビュー
    finished = Signal()

    def __init__(self, info: VideoInfo, items: list[tuple[int, MeteorEvent]]):
        super().__init__()
        self.info, self.items = info, items
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @Slot()
    def run(self) -> None:
        for uid, ev in self.items:
            if self._cancel:
                break
            try:
                thumb, prev = event_images(self.info, ev)
            except Exception as e:  # noqa: BLE001  プレビューが作れなくても続行
                print(f"#{ev.id} のプレビューを作れませんでした: {e}", file=sys.stderr)
                continue
            self.image.emit(uid, thumb, prev)
        self.finished.emit()


class ExportWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal(object)  # それまでに書き出したファイル

    def __init__(self, info: VideoInfo, events: list[MeteorEvent], outdir: Path, opts: dict,
                 meta: ClipMeta | None):
        super().__init__()
        self.info, self.events, self.outdir, self.opts, self.meta = info, events, outdir, opts, meta
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @Slot()
    def run(self) -> None:
        written: list[Path] = []
        try:
            n = len(self.events)
            for i, ev in enumerate(self.events):
                if self._cancel:
                    raise ExportCancelled()
                self.progress.emit(i, n, f"#{ev.id} を書き出し中…")
                written += export_event(self.info.path, ev, self.outdir, meta=self.meta,
                                        font=find_font(), cancel=lambda: self._cancel,
                                        **self.opts)
            if self.opts.get("digest"):
                segs = digest_segments(written)
                if segs:
                    self.progress.emit(n, n, "全流星を1本につなげています…")
                    written.append(make_digest(segs, digest_path(self.outdir, self.info.path)))
            self.progress.emit(n, n, "完了")
        except ExportCancelled:
            self.cancelled.emit(written)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")
        else:
            self.finished.emit(written)


class BatchWorker(QObject):
    file_started = Signal(int, int, str)
    progress = Signal(int, int)
    log = Signal(str)
    finished = Signal(object)

    def __init__(self, videos: list[Path], outbase: Path, params: DetectParams, opts: dict,
                 clock_offset: float | None, skip_done: bool = True, workers: int = 1,
                 hwaccel: str = "auto"):
        super().__init__()
        self.videos, self.outbase, self.params = videos, outbase, params
        self.opts, self.clock_offset, self.skip_done = opts, clock_offset, skip_done
        self.workers, self.hwaccel = workers, hwaccel
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @Slot()
    def run(self) -> None:
        results, n = [], len(self.videos)
        for i, v in enumerate(self.videos):
            if self._cancel:
                break
            self.file_started.emit(i, n, v.name)
            try:
                r = process_video(v, self.outbase, self.params, export_opts=self.opts,
                                  clock_offset=self.clock_offset, progress=self.progress.emit,
                                  cancel=lambda: self._cancel, log=self.log.emit,
                                  skip_done=self.skip_done, workers=self.workers,
                                  hwaccel=self.hwaccel)
                results.append(r)
                if not r.skipped:
                    self.log.emit(f"  → {r.outdir}  ({len(r.files)} ファイル)")
            except (DetectionCancelled, ExportCancelled):
                self.log.emit("  中止しました (途中経過は保存済み。もう一度「一括処理を開始」で続きから)")
                break
            except Exception as e:  # noqa: BLE001  1本の失敗で全体を止めない
                self.log.emit(f"  エラー: {type(e).__name__}: {e}")
                results.append(VideoResult(v, error=str(e)))
        self.finished.emit(results)


# ---------------------------------------------------------------- 部品
class ImageView(QLabel):
    """アスペクト比を保って拡縮表示するラベル。"""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self._pix: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet("background:#000; color:#888;")

    def set_image(self, pix: QPixmap | None, text: str = "") -> None:
        self._pix = pix
        if pix is None:
            self.setPixmap(QPixmap())
            self.setText(text)
        else:
            self._rescale()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self) -> None:
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))


@dataclass
class Item:
    ev: MeteorEvent
    checked: bool
    thumb: QPixmap | None = None
    preview: QPixmap | None = None


# ---------------------------------------------------------------- メイン画面
class MainWindow(QMainWindow):
    COLS = ("採用", "#", "サムネイル", "動画位置", "撮影時刻", "長さ", "大きさ", "判定")

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 950)
        self.settings = QSettings("MeteorDetector", "MeteorDetector")
        self.info: VideoInfo | None = None
        self.meta: ClipMeta | None = None
        self.items: list[Item] = []
        self.row_uids: list[int] = []
        self._threads: list[tuple[QThread, QObject]] = []
        self._detect_worker: DetectWorker | None = None
        self._export_worker: ExportWorker | None = None
        self._thumb_worker: ThumbWorker | None = None
        self._batch_worker: BatchWorker | None = None
        self._t_start = 0.0
        self._loop_range: tuple[int, int] | None = None
        self._building = False

        self._build_menu()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([490, 1010])
        self.setCentralWidget(splitter)
        self.statusBar().showMessage("動画を開いてください (⌘O)")
        self._update_enabled()

    # ---------- UI 構築
    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("ファイル")
        for text, key, slot in [("動画を開く…", "Ctrl+O", self.open_video_dialog),
                                ("検出結果を開く…", "Ctrl+Shift+O", self.open_results_dialog),
                                ("検出結果を保存…", "Ctrl+S", self.save_results_dialog)]:
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(slot)
            m.addAction(a)

    def _build_left(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        # 動画
        g = QGroupBox("動画")
        gl = QVBoxLayout(g)
        self.btn_open = QPushButton("動画を開く…")
        self.btn_open.clicked.connect(self.open_video_dialog)
        self.lbl_video = QLabel("(未選択)")
        self.lbl_video.setWordWrap(True)
        self.lbl_video.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        gl.addWidget(self.btn_open)
        gl.addWidget(self.lbl_video)
        v.addWidget(g)

        # 検出
        g = QGroupBox("検出")
        f = QFormLayout(g)
        self.ed_start = QLineEdit()
        self.ed_start.setPlaceholderText("先頭から (例 3:00)")
        self.ed_end = QLineEdit()
        self.ed_end.setPlaceholderText("最後まで (例 15:30)")
        self.sp_sigma = QDoubleSpinBox(minimum=2.0, maximum=20.0, singleStep=0.5, value=6.0)
        self.sp_sigma.setToolTip("小さいほど暗い流星も拾うが誤検出が増える")
        self.sp_minline = QSpinBox(minimum=5, maximum=500, value=25, suffix=" px")
        self.cb_scale = QComboBox()
        self.cb_scale.addItems(SCALES)
        self.sp_workers = QSpinBox(minimum=0, maximum=max(1, os.cpu_count() or 1), value=0)
        self.sp_workers.setSpecialValueText(f"自動 ({default_workers()})")
        self.sp_workers.setToolTip("動画を区間に分けて同時に解析する数。増やすと速くなるが、"
                                   "そのぶん CPU とメモリを使う")
        self.cb_hwaccel = QComboBox()
        saved = load_speed_config()
        auto_note = (f"{HWACCEL_LABELS[resolve_hwaccel('auto')]}"
                     + (" ・bench の結果" if saved.get("hwaccel") else ""))
        self.cb_hwaccel.addItem(f"自動 ({auto_note})", "auto")
        for m in available_hwaccels():
            self.cb_hwaccel.addItem(HWACCEL_LABELS[m], m)
        self.cb_hwaccel.setToolTip("動画の読み込み方式。いちばん速い方式は "
                                   "「uv run meteor bench 動画」で測ると自動に設定されます")
        self.chk_track = QCheckBox("飛行機・人工衛星を除外")
        self.chk_track.setChecked(True)
        f.addRow("開始位置", self.ed_start)
        f.addRow("終了位置", self.ed_end)
        f.addRow("感度 (閾値σ)", self.sp_sigma)
        f.addRow("最小の長さ", self.sp_minline)
        f.addRow("解析解像度", self.cb_scale)
        f.addRow("並列数", self.sp_workers)
        f.addRow("読み込み方式", self.cb_hwaccel)
        f.addRow(self.chk_track)
        self.chk_auto = QCheckBox("検出後、確認せずにすべて書き出す")
        self.chk_auto.setToolTip("検出が終わると、流星と判定したものを書き出し設定に従って自動で書き出します")
        f.addRow(self.chk_auto)
        h = QHBoxLayout()
        self.btn_detect = QPushButton("検出開始")
        self.btn_detect.clicked.connect(self.start_detect)
        self.btn_cancel = QPushButton("中止")
        self.btn_cancel.clicked.connect(self.cancel_detect)
        h.addWidget(self.btn_detect)
        h.addWidget(self.btn_cancel)
        f.addRow(h)
        self.pb_detect = QProgressBar()
        self.lbl_detect = QLabel("")
        f.addRow(self.pb_detect)
        f.addRow(self.lbl_detect)
        v.addWidget(g)

        # 時計補正
        g = QGroupBox("カメラ時計の補正")
        f = QFormLayout(g)
        self.chk_clock = QCheckBox("補正する (正しい時刻 = カメラ時刻 + ずれ)")
        self.chk_clock.toggled.connect(self._clock_changed)
        self.sp_offset = QDoubleSpinBox(minimum=-86400, maximum=86400, decimals=2,
                                        singleStep=0.1, suffix=" 秒")
        self.sp_offset.valueChanged.connect(self._clock_changed)
        f.addRow(self.chk_clock)
        f.addRow("ずれ", self.sp_offset)
        sub = QLabel("または、ある瞬間の正しい時刻から計算:")
        sub.setStyleSheet("color:#aaa;")
        f.addRow(sub)
        h = QHBoxLayout()
        self.ed_ref_pos = QLineEdit()
        self.ed_ref_pos.setPlaceholderText("動画位置 例 3:04.18")
        self.ed_ref_pos.textChanged.connect(self._show_ref_camera_time)
        self.btn_ref_here = QPushButton("再生位置")
        self.btn_ref_here.setToolTip("動画プレビューの現在位置を入れる")
        self.btn_ref_here.clicked.connect(self._ref_from_player)
        h.addWidget(self.ed_ref_pos)
        h.addWidget(self.btn_ref_here)
        f.addRow("動画位置", h)
        self.lbl_ref_cam = QLabel("")
        self.lbl_ref_cam.setStyleSheet("color:#aaa;")
        f.addRow("カメラ時刻", self.lbl_ref_cam)
        h = QHBoxLayout()
        self.ed_true = QLineEdit()
        self.ed_true.setPlaceholderText("例 22:45:06.50")
        self.btn_calc = QPushButton("計算")
        self.btn_calc.clicked.connect(self._calc_offset)
        h.addWidget(self.ed_true)
        h.addWidget(self.btn_calc)
        f.addRow("正しい時刻", h)
        self.lbl_clock = QLabel("")
        self.lbl_clock.setWordWrap(True)
        f.addRow(self.lbl_clock)
        v.addWidget(g)

        # 書き出し
        g = QGroupBox("書き出し")
        f = QFormLayout(g)
        h = QHBoxLayout()
        self.ed_out = QLineEdit()
        self.ed_out.textChanged.connect(self._update_out_hint)
        b = QPushButton("参照…")
        b.clicked.connect(self._choose_outdir)
        b_open = QPushButton("開く")
        b_open.setToolTip("Finder で出力フォルダを開く")
        b_open.clicked.connect(self._open_outdir)
        h.addWidget(self.ed_out)
        h.addWidget(b)
        h.addWidget(b_open)
        f.addRow("出力フォルダ", h)
        self.lbl_out_hint = QLabel("")
        self.lbl_out_hint.setWordWrap(True)
        self.lbl_out_hint.setStyleSheet("color:#aaa;")
        f.addRow(self.lbl_out_hint)
        self.chk_clip = QCheckBox("動画クリップ (.mp4)")
        self.chk_clip.setChecked(True)
        self.chk_still = QCheckBox("静止画 (比較明合成)")
        self.chk_still.setChecked(True)
        self.chk_stamp = QCheckBox("撮影時刻を表示 (タイムスタンプ)")
        self.chk_stamp.setChecked(True)
        self.cb_fmt = QComboBox()
        self.cb_fmt.addItems(FORMATS)
        self.sp_pre = QDoubleSpinBox(minimum=0, maximum=30, value=1.0, singleStep=0.5, suffix=" 秒")
        self.sp_post = QDoubleSpinBox(minimum=0, maximum=30, value=1.0, singleStep=0.5,
                                      suffix=" 秒")
        self.chk_combined = QCheckBox("静止画 → 動画 を1本にまとめた動画")
        self.chk_combined.setToolTip("比較明合成の静止画を指定秒数表示してから、流星の動画を続けます "
                                     "(_combined.mp4)")
        self.sp_still_sec = QDoubleSpinBox(minimum=0.1, maximum=60, value=1.0, singleStep=0.5,
                                           decimals=1, suffix=" 秒")
        self._build_box_settings()
        self.chk_digest = QCheckBox("全流星を1本の動画につなげる")
        self.chk_digest.setToolTip("書き出した動画(まとめた動画があればそちら)を時刻順につなげます "
                                   "(_all_meteors.mp4)")
        self.chk_combined.toggled.connect(self.sp_still_sec.setEnabled)
        f.addRow(self.chk_clip)
        f.addRow(self.chk_still)
        f.addRow(self.chk_combined)
        f.addRow("　静止画の表示時間", self.sp_still_sec)
        f.addRow(self.chk_box)
        f.addRow(self.box_panel)
        self.chk_mute = QCheckBox("音声を削除 (無音で書き出す)")
        f.addRow(self.chk_digest)
        f.addRow(self.chk_mute)
        f.addRow(self.chk_stamp)
        f.addRow("静止画の形式", self.cb_fmt)
        f.addRow("前の余白", self.sp_pre)
        f.addRow("後の余白", self.sp_post)
        self.chk_skip_existing = QCheckBox("書き出し済みのファイルは作り直さない")
        self.chk_skip_existing.setToolTip("中断した書き出しを続きから行うときに使います。"
                                          "設定を変えて作り直すときはオフにしてください")
        f.addRow(self.chk_skip_existing)
        h = QHBoxLayout()
        self.btn_export = QPushButton("チェックした流星を書き出す")
        self.btn_export.clicked.connect(self.start_export)
        self.btn_export_cancel = QPushButton("中止")
        self.btn_export_cancel.clicked.connect(self.cancel_export)
        h.addWidget(self.btn_export, 3)
        h.addWidget(self.btn_export_cancel, 1)
        f.addRow(h)
        self.pb_export = QProgressBar()
        self.lbl_export = QLabel("")
        self.lbl_export.setWordWrap(True)
        f.addRow(self.pb_export)
        f.addRow(self.lbl_export)
        v.addWidget(g)

        # 一括処理
        g = QGroupBox("複数の動画を確認なしで「検出→書き出し」")
        bv = QVBoxLayout(g)
        note = QLabel("左の検出・時計補正・書き出しの設定で、全動画を最初から最後まで処理します。"
                      "SDカードのフォルダ(例 CLIP)を追加すると中の動画をすべて処理します。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#aaa;")
        bv.addWidget(note)
        self.list_batch = QListWidget()
        self.list_batch.setMinimumHeight(90)
        bv.addWidget(self.list_batch)
        h = QHBoxLayout()
        for text, slot in [("動画を追加…", self._batch_add_files),
                           ("フォルダを追加…", self._batch_add_folder),
                           ("クリア", lambda: (self.list_batch.clear(), self._update_enabled()))]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            h.addWidget(b)
        bv.addLayout(h)
        self.chk_skip_done = QCheckBox("完了済みの動画はスキップ (中断した一括処理を続きから行う)")
        self.chk_skip_done.setToolTip("書き出しまで終わった動画は飛ばし、途中の動画は続きから処理します。"
                                      "設定を変えて全部作り直すときはオフにしてください")
        bv.addWidget(self.chk_skip_done)
        h = QHBoxLayout()
        self.btn_batch = QPushButton("一括処理を開始")
        self.btn_batch.clicked.connect(self.start_batch)
        self.btn_batch_cancel = QPushButton("中止")
        self.btn_batch_cancel.clicked.connect(self.cancel_batch)
        h.addWidget(self.btn_batch)
        h.addWidget(self.btn_batch_cancel)
        bv.addLayout(h)
        self.lbl_batch = QLabel("")
        self.pb_batch_files = QProgressBar()
        self.pb_batch_files.setFormat("動画 %v / %m")
        self.pb_batch = QProgressBar()
        bv.addWidget(self.lbl_batch)
        bv.addWidget(self.pb_batch_files)
        bv.addWidget(self.pb_batch)
        self.log_batch = QPlainTextEdit()
        self.log_batch.setReadOnly(True)
        self.log_batch.setMinimumHeight(140)
        bv.addWidget(self.log_batch, 1)
        self._batch_group = g  # 右側のタブに置く
        v.addStretch(1)

        self._restore_settings()
        scroll = QScrollArea()
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(470)
        return scroll

    def _build_right(self) -> QWidget:
        split = QSplitter(Qt.Orientation.Vertical)

        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        h = QHBoxLayout()
        self.lbl_count = QLabel("検出結果")
        self.chk_show_rej = QCheckBox("除外された候補も表示")
        self.chk_show_rej.toggled.connect(self._rebuild_table)
        b_all = QPushButton("すべてチェック")
        b_all.clicked.connect(lambda: self._set_all_checked(True))
        b_none = QPushButton("すべて外す")
        b_none.clicked.connect(lambda: self._set_all_checked(False))
        h.addWidget(self.lbl_count)
        h.addStretch(1)
        h.addWidget(self.chk_show_rej)
        h.addWidget(b_all)
        h.addWidget(b_none)
        tv.addLayout(h)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(list(self.COLS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setIconSize(QSize(96, 96))
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(100)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setStretchLastSection(True)
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        tv.addWidget(self.table)
        self.tabs_top = QTabWidget()
        self.tabs_top.addTab(top, "検出結果")
        self.tabs_top.addTab(self._batch_group, "一括処理")
        split.addWidget(self.tabs_top)

        self.tabs = QTabWidget()
        self.view_still = ImageView("流星を選択するとプレビューを表示します")
        self.tabs.addTab(self.view_still, "静止画 (比較明)")
        self.tabs.addTab(self._build_player(), "動画")
        split.addWidget(self.tabs)
        split.setSizes([430, 520])
        return split

    def _build_player(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        if not HAS_MULTIMEDIA:
            self.player = None
            v.addWidget(QLabel("この環境では動画プレビューを利用できません"))
            return w
        self.video_widget = QVideoWidget()
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.0)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video_widget)
        self.player.positionChanged.connect(self._player_pos)
        v.addWidget(self.video_widget, 1)
        h = QHBoxLayout()
        self.btn_play = QPushButton("▶ 再生")
        self.btn_play.clicked.connect(self._toggle_play)
        self.chk_loop = QCheckBox("流星の前後をくり返し")
        self.chk_loop.setChecked(True)
        self.lbl_pos = QLabel("")
        h.addWidget(self.btn_play)
        h.addWidget(self.chk_loop)
        h.addStretch(1)
        h.addWidget(self.lbl_pos)
        v.addLayout(h)
        return w

    # ---------- 流星を囲む枠
    def _build_box_settings(self) -> None:
        self.chk_box = QCheckBox("静止画の流星を囲む (暗い流星を見つけやすく)")
        self.chk_box.setToolTip("まとめ動画の静止画に、検出した流星を楕円(または四角)で囲みます")
        self.box_panel = QWidget()
        f = QFormLayout(self.box_panel)
        f.setContentsMargins(18, 0, 0, 0)
        self.chk_box_still = QCheckBox("静止画ファイルにも付ける")
        self.cb_box_shape = QComboBox()
        self.cb_box_shape.addItems(BOX_SHAPES)
        self._box_color = QColor(DEFAULT_BOX_COLOR)
        self.btn_box_color = QPushButton()
        self.btn_box_color.setToolTip("枠の色を選ぶ")
        self.btn_box_color.clicked.connect(self._choose_box_color)
        self.sp_box_opacity = QSpinBox(minimum=5, maximum=100, value=80, suffix=" %")
        self.sp_box_width = QSpinBox(minimum=0, maximum=60, value=0, suffix=" px")
        self.sp_box_width.setSpecialValueText("自動")
        h = QHBoxLayout()
        h.addWidget(self.sp_box_opacity)
        h.addWidget(QLabel("太さ"))
        h.addWidget(self.sp_box_width)
        f.addRow(self.chk_box_still)
        f.addRow("形", self.cb_box_shape)
        f.addRow("色", self.btn_box_color)
        f.addRow("不透明度", h)
        h = QHBoxLayout()
        self.cb_box_fav = QComboBox()
        self.cb_box_fav.setToolTip("保存しておいた枠の設定を呼び出す")
        self.cb_box_fav.activated.connect(self._apply_box_favorite)
        b_add = QPushButton("登録")
        b_add.setToolTip("今の色・不透明度・太さをお気に入りに登録")
        b_add.clicked.connect(self._add_box_favorite)
        b_del = QPushButton("削除")
        b_del.clicked.connect(self._delete_box_favorite)
        h.addWidget(self.cb_box_fav, 1)
        h.addWidget(b_add)
        h.addWidget(b_del)
        f.addRow("お気に入り", h)
        self._box_favorites: list[dict] = []
        self.chk_box.toggled.connect(self.box_panel.setEnabled)
        for sig in (self.chk_box.toggled, self.sp_box_opacity.valueChanged,
                    self.sp_box_width.valueChanged, self.cb_box_shape.currentIndexChanged):
            sig.connect(self._box_changed)
        self._update_color_button()

    def _update_color_button(self) -> None:
        c = self._box_color
        self.btn_box_color.setText(c.name().upper())
        text = "#000" if c.lightness() > 140 else "#fff"
        self.btn_box_color.setStyleSheet(f"background:{c.name()}; color:{text}; padding:3px 10px;")

    def _choose_box_color(self) -> None:
        c = QColorDialog.getColor(self._box_color, self, "枠の色")
        if c.isValid():
            self._box_color = c
            self._update_color_button()
            self._box_changed()

    def _box_settings(self) -> dict:
        return {"shape": BOX_SHAPES[self.cb_box_shape.currentText()],
                "color": self._box_color.name().upper(),
                "opacity": self.sp_box_opacity.value() / 100.0,
                "thickness": self.sp_box_width.value()}

    def _apply_box_settings(self, d: dict) -> None:
        self._box_color = QColor(d.get("color", DEFAULT_BOX_COLOR))
        shape = d.get("shape", "ellipse")
        self.cb_box_shape.setCurrentText(next(k for k, v in BOX_SHAPES.items() if v == shape)
                                         if shape in BOX_SHAPES.values() else next(iter(BOX_SHAPES)))
        self.sp_box_opacity.setValue(round(float(d.get("opacity", 0.8)) * 100))
        self.sp_box_width.setValue(int(d.get("thickness", 0)))
        self._update_color_button()
        self._box_changed()

    def _box_opts(self) -> dict | None:
        if not self.chk_box.isChecked():
            return None
        return self._box_settings() | {"on_still": self.chk_box_still.isChecked()}

    def _refresh_box_favorites(self, select: int | None = None) -> None:
        self.cb_box_fav.clear()
        self.cb_box_fav.addItem("選んでください…")
        for fav in self._box_favorites:
            pix = QPixmap(14, 14)
            pix.fill(QColor(fav["color"]))
            mark = "□" if fav.get("shape") == "rect" else "◯"
            label = (f"{fav['name']}  ({mark} {round(fav['opacity'] * 100)}%"
                     + (f", {fav['thickness']}px" if fav.get("thickness") else "") + ")")
            self.cb_box_fav.addItem(QIcon(pix), label)
        self.cb_box_fav.setCurrentIndex(0 if select is None else select + 1)

    def _apply_box_favorite(self, index: int) -> None:
        if index >= 1:
            self._apply_box_settings(self._box_favorites[index - 1])

    def _add_box_favorite(self) -> None:
        d = self._box_settings()
        default = f"{d['color']} {round(d['opacity'] * 100)}%"
        name, ok = QInputDialog.getText(self, "お気に入りに登録", "名前:", text=default)
        if not ok or not name.strip():
            return
        self._box_favorites = [f for f in self._box_favorites if f["name"] != name.strip()]
        self._box_favorites.append({"name": name.strip()} | d)
        self._refresh_box_favorites(len(self._box_favorites) - 1)
        self._save_settings()

    def _delete_box_favorite(self) -> None:
        i = self.cb_box_fav.currentIndex() - 1
        if i < 0:
            return
        del self._box_favorites[i]
        self._refresh_box_favorites()
        self._save_settings()

    def _box_changed(self, *_) -> None:
        uid = self._current_uid() if hasattr(self, "table") else None
        if uid is not None:
            self.view_still.set_image(self._preview_pixmap(self.items[uid]))

    def _preview_pixmap(self, it: Item) -> QPixmap | None:
        """プレビュー: 枠の設定がオンならその見た目で、オフなら位置の目印として細い枠を描く。"""
        if it.preview is None or self.info is None:
            return None
        pix = it.preview.copy()
        k = pix.width() / self.info.width
        if self.chk_box.isChecked():
            d = self._box_settings()
            color, alpha = QColor(d["color"]), d["opacity"]
            g = highlight_shape(it.ev.bbox, it.ev.endpoints(), self.info.width,
                                self.info.height, d["shape"], d["thickness"])
            width = max(1.0, g["thickness"] * k)
        else:  # 位置の目印として細い楕円
            color, alpha = QColor(DEFAULT_BOX_COLOR), 0.9
            g = highlight_shape(it.ev.bbox, it.ev.endpoints(), self.info.width,
                                self.info.height)
            width = 1.5
        color.setAlphaF(alpha)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(color, width))
        if g["shape"] == "rect":
            x0, y0, x1, y1 = g["rect"]
            painter.drawRect(QRectF(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k))
        else:
            (cx, cy), (a, b) = g["center"], g["axes"]
            painter.translate(cx * k, cy * k)
            painter.rotate(g["angle"])
            painter.drawEllipse(QPointF(0, 0), a * k, b * k)
        painter.end()
        return pix

    # ---------- 設定の保存・復元
    def _restore_settings(self) -> None:
        s = self.settings
        self.sp_sigma.setValue(float(s.value("sigma", 6.0)))
        self.sp_minline.setValue(int(s.value("min_line", 25)))
        self.sp_workers.setValue(int(s.value("workers", 0)))
        i = self.cb_hwaccel.findData(str(s.value("hwaccel", "auto")))
        self.cb_hwaccel.setCurrentIndex(max(0, i))
        self.cb_scale.setCurrentText(str(s.value("scale", next(iter(SCALES)))))
        self.chk_clip.setChecked(s.value("clip", "true") == "true")
        self.chk_still.setChecked(s.value("still", "true") == "true")
        self.chk_stamp.setChecked(s.value("stamp", "true") == "true")
        self.cb_fmt.setCurrentText(str(s.value("fmt", next(iter(FORMATS)))))
        self.chk_auto.setChecked(s.value("auto_export", "false") == "true")
        self.chk_combined.setChecked(s.value("combined", "false") == "true")
        self.sp_still_sec.setValue(float(s.value("still_sec", 1.0)))
        self.sp_still_sec.setEnabled(self.chk_combined.isChecked())
        self.chk_digest.setChecked(s.value("digest", "false") == "true")
        self.chk_mute.setChecked(s.value("mute", "false") == "true")
        self.chk_skip_existing.setChecked(s.value("skip_existing", "false") == "true")
        self.chk_skip_done.setChecked(s.value("skip_done", "true") == "true")
        self.chk_box.setChecked(s.value("box", "false") == "true")
        self.box_panel.setEnabled(self.chk_box.isChecked())
        self.chk_box_still.setChecked(s.value("box_still", "false") == "true")
        try:
            self._apply_box_settings(json.loads(str(s.value("box_settings", "{}"))))
            favs = json.loads(str(s.value("box_favorites", "null")))
        except ValueError:
            favs = None
        self._box_favorites = favs if isinstance(favs, list) else list(DEFAULT_BOX_FAVORITES)
        self._refresh_box_favorites()
        self.ed_out.setText(str(s.value("outbase", str(DEFAULT_OUTBASE))))

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("sigma", self.sp_sigma.value())
        s.setValue("min_line", self.sp_minline.value())
        s.setValue("workers", self.sp_workers.value())
        s.setValue("hwaccel", self.cb_hwaccel.currentData())
        s.setValue("scale", self.cb_scale.currentText())
        s.setValue("clip", "true" if self.chk_clip.isChecked() else "false")
        s.setValue("still", "true" if self.chk_still.isChecked() else "false")
        s.setValue("stamp", "true" if self.chk_stamp.isChecked() else "false")
        s.setValue("fmt", self.cb_fmt.currentText())
        s.setValue("auto_export", "true" if self.chk_auto.isChecked() else "false")
        s.setValue("combined", "true" if self.chk_combined.isChecked() else "false")
        s.setValue("still_sec", self.sp_still_sec.value())
        s.setValue("digest", "true" if self.chk_digest.isChecked() else "false")
        s.setValue("mute", "true" if self.chk_mute.isChecked() else "false")
        s.setValue("skip_existing", "true" if self.chk_skip_existing.isChecked() else "false")
        s.setValue("skip_done", "true" if self.chk_skip_done.isChecked() else "false")
        s.setValue("box", "true" if self.chk_box.isChecked() else "false")
        s.setValue("box_still", "true" if self.chk_box_still.isChecked() else "false")
        s.setValue("box_settings", json.dumps(self._box_settings()))
        s.setValue("box_favorites", json.dumps(self._box_favorites, ensure_ascii=False))
        if self.ed_out.text():
            s.setValue("outbase", self.ed_out.text())

    def closeEvent(self, e):
        self._save_settings()
        for w in (self._detect_worker, self._thumb_worker, self._export_worker,
                  self._batch_worker):
            if w is not None:
                w.cancel()
        for th, _ in list(self._threads):
            th.quit()
            th.wait(5000)
        super().closeEvent(e)

    # ---------- スレッド
    def _run(self, worker: QObject, *done_signals) -> None:
        th = QThread(self)
        worker.moveToThread(th)
        th.started.connect(worker.run)
        for sig in done_signals:
            sig.connect(th.quit)
        pair = (th, worker)
        th.finished.connect(lambda: self._threads.remove(pair) if pair in self._threads else None)
        self._threads.append(pair)
        th.start()

    # ---------- 動画
    def open_video_dialog(self) -> None:
        start = str(self.settings.value("last_dir", str(Path.home())))
        path, _ = QFileDialog.getOpenFileName(self, "動画を開く", start,
                                              "動画 (*.mp4 *.MP4 *.mov *.MOV *.mts *.MTS *.avi);;"
                                              "すべて (*)")
        if path:
            self.open_video(Path(path))

    def open_video(self, path: Path, keep_results: bool = False) -> bool:
        try:
            info = probe(path)
            meta = load_meta(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, f"動画を開けません:\n{e}")
            return False
        self._stop_thumbs()
        self.info, self.meta = info, meta
        self.settings.setValue("last_dir", str(path.parent))
        dur = info.frame_count / info.fps
        lines = [f"<b>{path.name}</b>",
                 f"{info.width}×{info.height}  {info.fps:.3f} fps  長さ {fmt_pos(dur)}"]
        if meta:
            lines.append(f"録画開始 {meta.start:%Y-%m-%d %H:%M:%S} {meta.tz_label}"
                         f"  ({meta.xml.name})")
            if meta.model:
                lines.append(f"{meta.model}  {meta.lens or ''}")
        else:
            lines.append("<span style='color:#e8a33d'>撮影時刻XMLなし (時刻表示・補正は不可)</span>")
        self.lbl_video.setText("<br>".join(lines))
        self._update_out_hint()
        if self.player is not None:
            self.player.setSource(QUrl.fromLocalFile(str(path)))
        if not keep_results:
            self.items = []
            self._rebuild_table()
        self._clock_changed()
        self._update_enabled()
        self.statusBar().showMessage(f"{path.name} を開きました")
        return True

    # ---------- 検出
    def start_detect(self) -> None:
        if self.info is None:
            return
        try:
            t0 = parse_pos(self.ed_start.text()) or 0.0
            t1 = parse_pos(self.ed_end.text())
        except ValueError:
            QMessageBox.warning(self, APP_NAME, "開始・終了位置は 3:04 や 184.2 の形式で入力してください")
            return
        p = self._detect_params()
        fps = self.info.fps
        start, end = int(t0 * fps), int(t1 * fps) if t1 else None
        # 途中経過の保存先(出力フォルダが使えないときは保存しない)
        cp = None
        if not is_camera_card_path(self._outbase()):
            cp = ckpt.checkpoint_path(self._video_outdir(), self.info.path)
        resume = True
        if cp is not None and (fr := ckpt.progress_fraction(
                cp, self.info.path, p, start, resolve_end(self.info.path, end))):
            answer = self._ask_resume(f"約 {fr * 100:.0f}%")
            if answer is None:
                return
            resume = answer == "resume"
        w = DetectWorker(self.info.path, p, start, end, checkpoint=cp, resume=resume,
                         workers=self.sp_workers.value(), hwaccel=self.cb_hwaccel.currentData())
        w.progress.connect(self._detect_progress)
        w.finished.connect(self._detect_done)
        w.failed.connect(self._detect_failed)
        w.cancelled.connect(self._detect_cancelled)
        self._detect_worker = w
        self._stop_thumbs()
        self._t_start = time.monotonic()
        self.pb_detect.setValue(0)
        self.lbl_detect.setText("検出中…")
        self._save_settings()
        self._run(w, w.finished, w.failed, w.cancelled)
        self._update_enabled()

    def _ask_resume(self, pos: str) -> str | None:
        """'resume' / 'new' / None(キャンセル)。"""
        box = QMessageBox(QMessageBox.Icon.Question, APP_NAME,
                          f"前回、この動画を同じ設定で {pos} まで検出して中断しています。\n"
                          "続きから再開しますか?", parent=self)
        b_resume = box.addButton("続きから再開", QMessageBox.ButtonRole.AcceptRole)
        b_new = box.addButton("最初から検出", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("キャンセル", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_resume)
        box.exec()
        if box.clickedButton() is b_resume:
            return "resume"
        if box.clickedButton() is b_new:
            return "new"
        return None

    def cancel_detect(self) -> None:
        if self._detect_worker is not None:
            self._detect_worker.cancel()
            self.lbl_detect.setText("中止しています…")

    @Slot(int, int)
    def _detect_progress(self, done: int, total: int) -> None:
        self.pb_detect.setMaximum(max(total, 1))
        self.pb_detect.setValue(done)
        el = time.monotonic() - self._t_start
        if done > 0 and self.info:
            rate = done / el
            remain = (total - done) / rate if rate > 0 else 0
            self.lbl_detect.setText(f"{fmt_pos(done / self.info.fps)} / "
                                    f"{fmt_pos(total / self.info.fps)}  "
                                    f"({rate:.0f} fps, 残り約 {fmt_pos(remain)[:-3]})")

    @Slot(object, object)
    def _detect_done(self, meteors: list[MeteorEvent], rejected: list[MeteorEvent]) -> None:
        self._detect_worker = None
        el = time.monotonic() - self._t_start
        self.items = ([Item(e, True) for e in meteors] + [Item(e, False) for e in rejected])
        self.items.sort(key=lambda it: it.ev.start_frame)
        self.lbl_detect.setText(f"完了: 流星 {len(meteors)} 件 / 除外 {len(rejected)} 件 "
                                f"({el:.0f} 秒)")
        self._rebuild_table()
        self._start_thumbs()
        self._update_enabled()
        if self.table.rowCount():
            self.table.selectRow(0)
        if self.chk_auto.isChecked() and meteors:
            self.start_export(confirm=False)

    @Slot(str)
    def _detect_failed(self, msg: str) -> None:
        self._detect_worker = None
        self.lbl_detect.setText("エラー")
        QMessageBox.warning(self, APP_NAME, f"検出に失敗しました:\n{msg}")
        self._update_enabled()

    @Slot(object, object, float)
    def _detect_cancelled(self, meteors: list, rejected: list, fraction: float) -> None:
        """中止: それまでに終わった区間で見つかった候補を一覧に出す(途中経過は保存済み)。"""
        self._detect_worker = None
        self.items = sorted([Item(e, True) for e in meteors] + [Item(e, False) for e in rejected],
                            key=lambda it: it.ev.start_frame)
        self.lbl_detect.setText(f"中止: 約 {fraction * 100:.0f}% 検出済み (流星 {len(meteors)} 件)。"
                                "「検出開始」で続きから再開できます")
        self.lbl_detect.setWordWrap(True)
        self._rebuild_table()
        self._start_thumbs()
        self._update_enabled()

    # ---------- サムネイル
    def _start_thumbs(self) -> None:
        if self.info is None or not self.items:
            return
        order = sorted(range(len(self.items)), key=lambda i: self.items[i].ev.reject is not None)
        todo = [(i, self.items[i].ev) for i in order if self.items[i].thumb is None]
        if not todo:
            return
        w = ThumbWorker(self.info, todo)
        w.image.connect(self._thumb_ready)
        w.finished.connect(lambda: setattr(self, "_thumb_worker", None))
        self._thumb_worker = w
        self._run(w, w.finished)

    def _stop_thumbs(self) -> None:
        if self._thumb_worker is not None:
            self._thumb_worker.cancel()
            self._thumb_worker = None

    @Slot(int, object, object)
    def _thumb_ready(self, uid: int, thumb: np.ndarray, prev: np.ndarray) -> None:
        if uid >= len(self.items):
            return
        it = self.items[uid]
        it.thumb, it.preview = to_pixmap(thumb), to_pixmap(prev)
        if uid in self.row_uids:
            row = self.row_uids.index(uid)
            cell = self.table.item(row, 2)
            if cell is not None:
                cell.setIcon(QIcon(it.thumb))
            if self._current_uid() == uid:
                self.view_still.set_image(self._preview_pixmap(it))

    # ---------- 一覧
    def _rebuild_table(self) -> None:
        self._building = True
        show_rej = self.chk_show_rej.isChecked()
        self.row_uids = [i for i, it in enumerate(self.items)
                         if show_rej or it.ev.reject is None or it.checked]
        self.table.setRowCount(len(self.row_uids))
        for row, uid in enumerate(self.row_uids):
            it = self.items[uid]
            ev = it.ev
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                         | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if it.checked else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, chk)
            cells = [str(row + 1), "", fmt_pos(ev.start_sec), "",
                     f"{ev.duration_sec:.2f} 秒 ({ev.n_frames}f)", f"{ev.extent:.0f} px",
                     REJECT_LABELS.get(ev.reject, f"除外: {ev.reject}")]
            for col, text in enumerate(cells, start=1):
                c = QTableWidgetItem(text)
                if col == 2 and it.thumb is not None:
                    c.setIcon(QIcon(it.thumb))
                if ev.reject is not None:
                    c.setForeground(QColor("#888"))
                self.table.setItem(row, col, c)
        self._building = False
        self._refresh_times()
        self._update_count()

    def _refresh_times(self) -> None:
        self._building = True
        for row, uid in enumerate(self.row_uids):
            ev = self.items[uid].ev
            text = self.meta.format_time(ev.start_sec) if self.meta else "-"
            c = self.table.item(row, 4)
            if c is not None:
                c.setText(text)
        self._building = False

    def _update_count(self) -> None:
        n_m = sum(1 for it in self.items if it.ev.reject is None)
        n_c = sum(1 for it in self.items if it.checked)
        self.lbl_count.setText(f"検出結果: 流星 {n_m} 件 / 除外 {len(self.items) - n_m} 件"
                               f"  —  書き出し対象 {n_c} 件")

    @Slot(QTableWidgetItem)
    def _item_changed(self, cell: QTableWidgetItem) -> None:
        if self._building or cell.column() != 0:
            return
        uid = self.row_uids[cell.row()]
        self.items[uid].checked = cell.checkState() == Qt.CheckState.Checked
        self._update_count()
        self._update_enabled()

    def _set_all_checked(self, on: bool) -> None:
        for uid in self.row_uids:
            self.items[uid].checked = on
        self._rebuild_table()
        self._update_enabled()

    def _current_uid(self) -> int | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return self.row_uids[rows[0].row()] if rows else None

    @Slot()
    def _selection_changed(self) -> None:
        uid = self._current_uid()
        if uid is None or self.info is None:
            return
        it = self.items[uid]
        self.view_still.set_image(self._preview_pixmap(it), "プレビューを作成中…")
        ev = it.ev
        a = max(0.0, ev.start_sec - self.sp_pre.value())
        b = ev.end_sec + self.sp_post.value()
        self._loop_range = (int(a * 1000), int(b * 1000))
        self.ed_ref_pos.setText(fmt_pos(ev.start_sec))
        if self.player is not None:
            self.player.setPosition(self._loop_range[0])
            if self.tabs.currentIndex() == 1:
                self.player.play()
                self.btn_play.setText("❚❚ 一時停止")

    # ---------- 動画プレビュー
    def _toggle_play(self) -> None:
        if self.player is None:
            return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.btn_play.setText("▶ 再生")
        else:
            self.player.play()
            self.btn_play.setText("❚❚ 一時停止")

    @Slot(int)
    def _player_pos(self, ms: int) -> None:
        sec = ms / 1000
        t = f"  {self.meta.format_time(sec)}" if self.meta else ""
        self.lbl_pos.setText(f"{fmt_pos(sec)}{t}")
        if self._loop_range and self.chk_loop.isChecked() and ms > self._loop_range[1]:
            self.player.setPosition(self._loop_range[0])

    def _ref_from_player(self) -> None:
        if self.player is not None:
            self.ed_ref_pos.setText(fmt_pos(self.player.position() / 1000))

    # ---------- 時計補正
    def _clock_changed(self, *_) -> None:
        on = self.chk_clock.isChecked()
        if self.meta is not None:
            self.meta.clock_offset = self.sp_offset.value() if on else 0.0
            self.lbl_clock.setText(f"補正後の録画開始: {self.meta.format_time(0)}"
                                   + (f"<br>(カメラ {self.meta.start:%H:%M:%S}, "
                                      f"ずれ {self.meta.clock_offset:+.2f} 秒)" if on else ""))
        else:
            self.lbl_clock.setText("")
        self._show_ref_camera_time()
        self._refresh_times()
        self._update_enabled()

    def _show_ref_camera_time(self) -> None:
        try:
            pos = parse_pos(self.ed_ref_pos.text())
        except ValueError:
            pos = None
        if self.meta is None or pos is None:
            self.lbl_ref_cam.setText("")
            return
        cam = self.meta.camera_time_at(pos)
        self.lbl_ref_cam.setText(f"{cam:%H:%M:%S}.{cam.microsecond // 10000:02d} (補正前)")

    def _calc_offset(self) -> None:
        if self.meta is None:
            return
        try:
            pos = parse_pos(self.ed_ref_pos.text())
            if pos is None:
                raise ValueError("動画位置を入力してください")
            saved = self.meta.clock_offset
            off = self.meta.set_offset_from_true_time(pos, self.ed_true.text())
            self.meta.clock_offset = saved
        except ValueError as e:
            QMessageBox.warning(self, APP_NAME, f"計算できません: {e}")
            return
        self.chk_clock.setChecked(True)
        self.sp_offset.setValue(off)
        self._clock_changed()

    # ---------- 書き出し
    def _choose_outdir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "出力フォルダ",
                                             self.ed_out.text() or str(Path.home()))
        if d:
            self.ed_out.setText(d)
            self._save_settings()

    def _outbase(self) -> Path:
        return Path(self.ed_out.text().strip() or str(DEFAULT_OUTBASE)).expanduser()

    def _video_outdir(self) -> Path | None:
        return output_dir(self._outbase(), self.info.path, self.meta) if self.info else None

    def _update_out_hint(self, *_) -> None:
        base = self._outbase()
        if is_camera_card_path(base):
            self.lbl_out_hint.setText("<span style='color:#e8a33d'>SDカードのカメラ用フォルダは"
                                      "出力先にできません</span>")
        elif self.info is not None:
            self.lbl_out_hint.setText(f"この動画の出力先: {self._video_outdir()}")
        else:
            self.lbl_out_hint.setText("動画ごとに「撮影日_ファイル名」のフォルダを作ります")

    def _open_outdir(self) -> None:
        d = self._video_outdir() if self.info else self._outbase()
        if d is not None and not d.exists():
            d = self._outbase()
        if d.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _check_outbase(self) -> Path | None:
        base = self._outbase()
        if is_camera_card_path(base):
            QMessageBox.warning(self, APP_NAME, "SDカードのカメラ用フォルダ(PRIVATE / DCIM 等)には"
                                "書き出せません。\n出力フォルダを変更してください。")
            return None
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, f"出力フォルダを作れません:\n{e}")
            return None
        return base

    def _has_output(self) -> bool:
        return any(c.isChecked() for c in (self.chk_clip, self.chk_still, self.chk_combined))

    def _export_opts(self) -> dict:
        return {"clip": self.chk_clip.isChecked(), "still": self.chk_still.isChecked(),
                "fmt": FORMATS[self.cb_fmt.currentText()], "pre": self.sp_pre.value(),
                "post": self.sp_post.value(), "timestamp": self.chk_stamp.isChecked(),
                "combined": self.chk_combined.isChecked(), "still_sec": self.sp_still_sec.value(),
                "digest": self.chk_digest.isChecked(), "audio": not self.chk_mute.isChecked(),
                "skip_existing": self.chk_skip_existing.isChecked(), "box": self._box_opts()}

    def _detect_params(self) -> DetectParams:
        p = DetectParams(scale=SCALES[self.cb_scale.currentText()], sigma=self.sp_sigma.value(),
                         min_line=self.sp_minline.value())
        if not self.chk_track.isChecked():
            p.track_min = 10 ** 9
        return p

    def _selected_events(self) -> list[MeteorEvent]:
        """チェックされた流星を時刻順に並べ、1 から番号を振り直したコピーを返す。"""
        out = []
        for n, it in enumerate(sorted((it for it in self.items if it.checked),
                                      key=lambda it: it.ev.start_frame), start=1):
            ev = MeteorEvent(**{**it.ev.__dict__, "id": n})
            out.append(ev)
        return out

    def start_export(self, confirm: bool = True) -> None:
        if self.info is None:
            return
        events = self._selected_events()
        if not events:
            if confirm:
                QMessageBox.information(self, APP_NAME, "書き出す流星にチェックを入れてください")
            return
        if not self._has_output():
            QMessageBox.information(self, APP_NAME, "書き出す内容(動画・静止画・まとめた動画)を選んでください")
            return
        if self._check_outbase() is None:
            return
        outdir = self._video_outdir()
        outdir.mkdir(parents=True, exist_ok=True)
        self._save_settings()
        self.save_results(outdir / f"{self.info.path.stem}_events.json")
        w = ExportWorker(self.info, events, outdir, self._export_opts(), self.meta)
        self._export_outdir = outdir
        w.progress.connect(self._export_progress)
        w.finished.connect(self._export_done)
        w.failed.connect(self._export_failed)
        w.cancelled.connect(self._export_cancelled)
        self._export_worker = w
        self._t_export = time.monotonic()
        self.lbl_export.setText("書き出し中…")
        self._run(w, w.finished, w.failed, w.cancelled)
        self._update_enabled()

    @Slot(int, int, str)
    def _export_progress(self, i: int, n: int, text: str) -> None:
        self.pb_export.setMaximum(n)
        self.pb_export.setValue(i)
        self.lbl_export.setText(f"{i}/{n}  {text}")

    @Slot(object)
    def _export_done(self, files: list[Path]) -> None:
        self._export_worker = None
        outdir = self._export_outdir
        self.lbl_export.setText(f"{len(files)} ファイルを書き出しました "
                                f"({time.monotonic() - self._t_export:.0f} 秒)<br>{outdir}")
        self._update_enabled()

    @Slot(str)
    def cancel_export(self) -> None:
        if self._export_worker is not None:
            self._export_worker.cancel()
            self.lbl_export.setText("中止しています…")

    @Slot(object)
    def _export_cancelled(self, files: list[Path]) -> None:
        self._export_worker = None
        self.lbl_export.setText(f"中止しました ({len(files)} ファイルは書き出し済み)。<br>"
                                "続きは「書き出し済みのファイルは作り直さない」をオンにして"
                                "もう一度書き出してください")
        self._update_enabled()

    @Slot(str)
    def _export_failed(self, msg: str) -> None:
        self._export_worker = None
        self.lbl_export.setText("エラー")
        QMessageBox.warning(self, APP_NAME, f"書き出しに失敗しました:\n{msg}")
        self._update_enabled()

    # ---------- 一括処理
    def _batch_paths(self) -> list[Path]:
        return [Path(self.list_batch.item(i).text()) for i in range(self.list_batch.count())]

    def _batch_add(self, paths: list[Path]) -> None:
        have = set(self._batch_paths())
        for v in find_videos(paths):
            if v not in have:
                self.list_batch.addItem(str(v))
                have.add(v)
        self._update_enabled()

    def _batch_add_files(self) -> None:
        start = str(self.settings.value("last_dir", str(Path.home())))
        files, _ = QFileDialog.getOpenFileNames(
            self, "一括処理する動画", start,
            "動画 (*.mp4 *.MP4 *.mov *.MOV *.mts *.MTS *.avi *.mxf *.MXF);;すべて (*)")
        self._batch_add([Path(f) for f in files])

    def _batch_add_folder(self) -> None:
        start = str(self.settings.value("last_dir", str(Path.home())))
        d = QFileDialog.getExistingDirectory(self, "動画が入ったフォルダ (SDカードなど)", start)
        if d:
            n0 = self.list_batch.count()
            self._batch_add([Path(d)])
            if self.list_batch.count() == n0:
                QMessageBox.information(self, APP_NAME, "そのフォルダに動画が見つかりませんでした")

    def start_batch(self) -> None:
        videos = self._batch_paths()
        if not videos:
            return
        if not self._has_output():
            QMessageBox.information(self, APP_NAME, "書き出す内容(動画・静止画・まとめた動画)を選んでください")
            return
        base = self._check_outbase()
        if base is None:
            return
        self._save_settings()
        offset = self.sp_offset.value() if self.chk_clock.isChecked() else None
        w = BatchWorker(videos, base, self._detect_params(), self._export_opts(), offset,
                        skip_done=self.chk_skip_done.isChecked(),
                        workers=self.sp_workers.value(),
                        hwaccel=self.cb_hwaccel.currentData())
        w.file_started.connect(self._batch_file_started)
        w.progress.connect(self._batch_progress)
        w.log.connect(self.log_batch.appendPlainText)
        w.finished.connect(self._batch_done)
        self._batch_worker = w
        self.log_batch.clear()
        self.log_batch.appendPlainText(f"{len(videos)} 本を処理します → {base}"
                                       + (f"  (時計補正 {offset:+.2f} 秒)" if offset else ""))
        self.pb_batch_files.setMaximum(len(videos))
        self.pb_batch_files.setValue(0)
        self._t_start = time.monotonic()
        self._run(w, w.finished)
        self._update_enabled()

    def cancel_batch(self) -> None:
        if self._batch_worker is not None:
            self._batch_worker.cancel()
            self.lbl_batch.setText("中止しています…")

    @Slot(int, int, str)
    def _batch_file_started(self, i: int, n: int, name: str) -> None:
        self.pb_batch_files.setValue(i)
        self.lbl_batch.setText(f"{i + 1}/{n}  {name} を検出中…")
        self._t_file = time.monotonic()
        self.pb_batch.setValue(0)

    @Slot(int, int)
    def _batch_progress(self, done: int, total: int) -> None:
        self.pb_batch.setMaximum(max(total, 1))
        self.pb_batch.setValue(done)
        if done >= total:
            self.lbl_batch.setText(self.lbl_batch.text().replace("検出中", "書き出し中"))

    @Slot(object)
    def _batch_done(self, results: list) -> None:
        self._batch_worker = None
        n_err = sum(1 for r in results if r.error)
        done = [r for r in results if not r.skipped and not r.error]
        n_skip = sum(1 for r in results if r.skipped)
        n_m = sum(r.n_meteors for r in done)
        n_f = sum(len(r.files) for r in done)
        el = time.monotonic() - self._t_start
        total = self.pb_batch_files.maximum()
        self.pb_batch_files.setValue(len(results))
        head = "完了" if len(results) == total else f"中止 ({len(results)}/{total} 本まで)"
        self.lbl_batch.setText(f"{head}: 処理 {len(done)} 本 / 流星 {n_m} 件 / {n_f} ファイル"
                               + (f" / スキップ {n_skip} 本" if n_skip else "")
                               + (f" / エラー {n_err} 本" if n_err else "")
                               + f" ({fmt_pos(el)[:-3]})")
        self.log_batch.appendPlainText(self.lbl_batch.text())
        self._update_enabled()

    # ---------- 検出結果の保存・読込
    def save_results(self, path: Path) -> None:
        if self.info is None:
            return
        chosen = [it.ev for it in self.items if it.checked]
        others = [it.ev for it in self.items if not it.checked]
        save_events(chosen, path, str(self.info.path), others,
                    clip_start=self.meta.time_at(0) if self.meta else None,
                    clock_offset=self.meta.clock_offset if self.meta else 0.0)

    def save_results_dialog(self) -> None:
        if self.info is None or not self.items:
            return
        default = Path(self.ed_out.text() or self.info.path.parent) / \
            f"{self.info.path.stem}_events.json"
        path, _ = QFileDialog.getSaveFileName(self, "検出結果を保存", str(default), "JSON (*.json)")
        if path:
            self.save_results(Path(path))
            self.statusBar().showMessage(f"保存しました: {path}")

    def open_results_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "検出結果を開く",
                                              str(self.settings.value("last_dir", Path.home())),
                                              "JSON (*.json)")
        if path:
            self.open_results(Path(path))

    def open_results(self, path: Path) -> None:
        try:
            raw = load_json(path)
            video_str, chosen = load_events(path)
            others = [MeteorEvent(**{k: v for k, v in d.items()
                                     if k not in ("start_sec", "end_sec", "start_time")})
                      for d in raw.get("rejected", [])]
            for ev in others:
                ev.bbox = tuple(ev.bbox)
                ev.hits = [LineHit(**h) if isinstance(h, dict) else h for h in ev.hits]
        except (OSError, ValueError, KeyError, TypeError) as e:
            QMessageBox.warning(self, APP_NAME, f"読み込めません:\n{e}")
            return
        video = Path(video_str)
        if not video.exists():
            alt = path.parent / video.name
            if alt.exists():
                video = alt
            else:
                p, _ = QFileDialog.getOpenFileName(self, f"{video.name} の場所を指定",
                                                   str(path.parent))
                if not p:
                    return
                video = Path(p)
        if not self.open_video(video):
            return
        self.items = sorted([Item(e, True) for e in chosen] + [Item(e, False) for e in others],
                            key=lambda it: it.ev.start_frame)
        off = float(raw.get("clock_offset", 0.0))
        self.chk_clock.setChecked(abs(off) > 0)
        self.sp_offset.setValue(off)
        self._clock_changed()
        self._rebuild_table()
        self._start_thumbs()
        self._update_enabled()

    # ---------- 有効/無効
    def _update_enabled(self) -> None:
        busy_d = self._detect_worker is not None
        busy_e = self._export_worker is not None
        busy_b = self._batch_worker is not None
        busy = busy_d or busy_e or busy_b
        has_video = self.info is not None
        self.btn_detect.setEnabled(has_video and not busy)
        self.btn_cancel.setEnabled(busy_d)
        self.btn_open.setEnabled(not busy)
        self.btn_export.setEnabled(has_video and not busy
                                   and any(it.checked for it in self.items))
        self.btn_batch.setEnabled(not busy and self.list_batch.count() > 0)
        self.btn_export_cancel.setEnabled(busy_e)
        self.btn_batch_cancel.setEnabled(busy_b)
        has_meta = self.meta is not None
        # 動画未選択でも、一括処理用に補正値・時刻表示の設定はできるようにする
        settable = has_meta or not has_video
        for wdg in (self.ed_ref_pos, self.ed_true, self.btn_calc, self.btn_ref_here):
            wdg.setEnabled(has_meta)
        self.chk_clock.setEnabled(settable)
        self.sp_offset.setEnabled(settable and self.chk_clock.isChecked())
        self.chk_stamp.setEnabled(settable)
        self.chk_stamp.setToolTip("" if settable else "この動画には撮影時刻XMLが無いため使えません")


def apply_dark_theme(app: QApplication) -> None:
    """夜の撮影現場でもまぶしくない暗いテーマ。"""
    app.setStyle("Fusion")
    p = QPalette()
    base, alt, text = QColor(30, 32, 36), QColor(42, 45, 50), QColor(225, 225, 225)
    for role, color in [
        (QPalette.ColorRole.Window, base), (QPalette.ColorRole.WindowText, text),
        (QPalette.ColorRole.Base, QColor(22, 24, 27)), (QPalette.ColorRole.AlternateBase, alt),
        (QPalette.ColorRole.ToolTipBase, alt), (QPalette.ColorRole.ToolTipText, text),
        (QPalette.ColorRole.Text, text), (QPalette.ColorRole.Button, alt),
        (QPalette.ColorRole.ButtonText, text), (QPalette.ColorRole.Highlight, QColor(70, 110, 170)),
        (QPalette.ColorRole.HighlightedText, QColor(255, 255, 255)),
        (QPalette.ColorRole.PlaceholderText, QColor(120, 120, 120)),
    ]:
        p.setColor(role, color)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(110, 110, 110))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(110, 110, 110))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(110, 110, 110))
    app.setPalette(p)


def main() -> None:
    import multiprocessing

    multiprocessing.freeze_support()  # 並列検出(別プロセス)のため
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    apply_dark_theme(app)
    win = MainWindow()
    win.show()
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args:
        p = Path(args[0])
        win.open_results(p) if p.suffix.lower() == ".json" else win.open_video(p)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

