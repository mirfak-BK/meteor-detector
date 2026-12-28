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
    QEvent,
    QFile,
    QItemSelectionModel,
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
    QActionGroup,
    QColor,
    QDesktopServices,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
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
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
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
    digest_segments_in,
    event_files,
    export_event,
    find_font,
    make_digest,
    put_aside,
    selected_digest_path,
    selected_segments,
)
from .i18n import T
from .i18n import save_choice as save_language
from .i18n import saved_choice as saved_language
from .meta import ClipMeta, load_meta
from .models import LineHit, MeteorEvent, fresh_train, load_events, load_json, save_events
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
    None: T("流星"),
    "track": T("除外: 飛行機・衛星"),
    "plane": T("除外: 飛行機・鳥など"),
    "long": T("除外: 長時間の光跡"),
    "noise": T("除外: ノイズ"),
}
FORMATS = {"TIFF (16bit)": "tif", "PNG": "png", "JPEG": "jpg"}
BOX_SHAPES = {T("楕円 (始点〜終点を囲む)"): "ellipse", T("四角"): "rect"}
DEFAULT_BOX_FAVORITES = [
    {"name": T("黄色 (標準)"), "shape": "ellipse", "color": "#FFD200", "opacity": 0.8, "thickness": 0},
    {"name": T("赤・太め"), "shape": "ellipse", "color": "#FF3B30", "opacity": 0.7, "thickness": 10},
    {"name": T("水色・控えめ"), "shape": "ellipse", "color": "#5AC8FA", "opacity": 0.5, "thickness": 0},
    {"name": T("白・細め"), "shape": "ellipse", "color": "#FFFFFF", "opacity": 0.6, "thickness": 3},
    {"name": T("黄色の四角"), "shape": "rect", "color": "#FFD200", "opacity": 0.8, "thickness": 0},
]
SCALES = {T("1/2 (標準)"): 0.5, T("1/4 (高速)"): 0.25, T("等倍 (高精度・低速)"): 1.0}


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


def parse_ids(text: str) -> set[int]:
    """'53, 085 92-94、129' → {53, 85, 92, 93, 94, 129}。範囲は - ~ 〜 で書ける。"""
    import re

    table = {ord(c): str(n) for n, c in enumerate("０１２３４５６７８９")}
    table.update({ord(c): "," for c in "、，"} | {ord(c): "-" for c in "~〜～―ー－"} | {0x3000: " "})
    t = text.translate(table)
    out: set[int] = set()
    for part in re.split(r"[,\s]+", t.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-+(\d+)", part)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            out.update(range(a, b + 1))
        elif part.isdigit():
            out.add(int(part))
        else:
            raise ValueError(part)
    return out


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
        raise RuntimeError(T("フレームを読めませんでした"))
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
    count = Signal(int)   # その時点で見つかった流星の数(目安)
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
                          hwaccel=self.hwaccel, on_count=self.count.emit)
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
                print(T("#{0} のプレビューを作れませんでした: {1}").format(ev.id, e), file=sys.stderr)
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
        self.trashed: list[Path] = []   # ゴミ箱へ移した、上書き前のファイル
        self.kept: list[Path] = []      # 「上書き前」フォルダへ移したファイル
        self.redone: set[int] = set()   # 作り直した、まとめた・元に戻した流星の番号

    def cancel(self) -> None:
        self._cancel = True

    def _file_opts(self) -> dict:
        o = self.opts
        return {"clip": bool(o.get("clip", True)), "still": bool(o.get("still", True)),
                "combined": bool(o.get("combined")), "fmt": str(o.get("fmt", "tif")),
                "full_still": bool(o.get("full_still"))}

    def _put_aside(self, files: list[Path], force: bool = False) -> None:
        """上書きする前のファイルをゴミ箱へ移す(作り直さないときは何もしない。force なら必ず)。

        ゴミ箱が使えないドライブでは、出力フォルダの中の「上書き前」フォルダへ移す。
        """
        if self.opts.get("skip_existing") and not force:
            return
        for f in files:
            if not f.is_file():
                continue
            if QFile.moveToTrash(str(f)):
                self.trashed.append(f)
            else:
                self.kept += put_aside([f])

    @Slot()
    def run(self) -> None:
        written: list[Path] = []
        try:
            n = len(self.events)
            for i, ev in enumerate(self.events):
                if self._cancel:
                    raise ExportCancelled()
                self.progress.emit(i, n, T("#{0} を書き出し中…").format(ev.id))
                # まとめた・元に戻した流星は、前のファイルが別の流星の分なので必ず作り直す
                redo = ev.id in self.opts.get("redo_ids", ())
                self._put_aside(event_files(self.outdir, self.info.path, ev.id,
                                            **self._file_opts()), force=redo)
                opts = self.opts | ({"skip_existing": False} if redo else {})
                written += export_event(self.info.path, ev, self.outdir, meta=self.meta,
                                        font=find_font(), cancel=lambda: self._cancel,
                                        **opts)
                if redo:
                    self.redone.add(ev.id)
            if self.opts.get("digest"):
                segs = (digest_segments_in(self.outdir, self.info.path,
                                           bool(self.opts.get("combined")))
                        or digest_segments(written))
                if segs:
                    self.progress.emit(n, n, T("全流星を1本に結合しています…"))
                    written.append(make_digest(segs, digest_path(self.outdir, self.info.path)))
            if self.opts.get("digest_checked"):
                segs, missing = selected_segments(
                    self.outdir, self.info.path, [ev.id for ev in self.events],
                    bool(self.opts.get("combined")))
                if missing:
                    raise RuntimeError(T("結合する動画が見つかりません: 番号 ")
                                       + ", ".join(f"{i:03d}" for i in missing)
                                       + T("(「流星の前後の動画」か「静止画 → 動画」を書き出してください)"))
                self.progress.emit(n, n, T("チェックした流星を1本に結合しています…"))
                sel = selected_digest_path(self.outdir, self.info.path,
                                           str(self.opts.get("digest_name", "")))
                self._put_aside([sel])
                written.append(make_digest(segs, sel))
            self.progress.emit(n, n, T("完了"))
        except ExportCancelled:
            self.cancelled.emit(written)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")
        else:
            self.finished.emit(written)


class JoinWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object, bool)  # 保存先, 再エンコードしたか
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, files: list[Path], out: Path, audio: bool = True):
        super().__init__()
        self.files, self.out, self.audio = files, out, audio
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @Slot()
    def run(self) -> None:
        from .join import join_videos

        try:
            path, reenc = join_videos(self.files, self.out, progress=self.progress.emit,
                                      cancel=lambda: self._cancel, audio=self.audio)
            self.finished.emit(path, reenc)
        except ExportCancelled:
            self.cancelled.emit()
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class TaskWorker(QObject):
    """fn(..., progress=, cancel=) を別スレッドで実行する(動画フレーム合成・フレーム静止画抽出)。"""

    progress = Signal(int, int, str)
    finished = Signal(object)  # fn の戻り値(保存したファイルのリスト)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn, **kwargs):
        super().__init__()
        self.fn = fn
        self.kwargs = kwargs
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @Slot()
    def run(self) -> None:
        try:
            out = self.fn(**self.kwargs, progress=self.progress.emit, cancel=lambda: self._cancel)
            self.finished.emit(out)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v")


class JoinList(QListWidget):
    """結合する動画の一覧。ドラッグで並べ替え、Finder から動画をドロップして追加できる。"""

    files_dropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            files = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
            self.files_dropped.emit([f for f in files if f.suffix.lower() in VIDEO_SUFFIXES])
            e.acceptProposedAction()
        else:
            super().dropEvent(e)

    def paths(self) -> list[Path]:
        return [Path(self.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.count())]


class BatchWorker(QObject):
    file_started = Signal(int, int, str)
    progress = Signal(int, int)
    count = Signal(int)   # 検出中の動画で、その時点で見つかった流星の数(目安)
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
                                  hwaccel=self.hwaccel, on_count=self.count.emit)
                results.append(r)
                if not r.skipped:
                    self.log.emit(T("  → {0}  ({1} ファイル)").format(r.outdir, len(r.files)))
            except (DetectionCancelled, ExportCancelled):
                self.log.emit(T("  中止しました (途中経過は保存済み。もう一度「一括処理を開始」で続きから)"))
                break
            except Exception as e:  # noqa: BLE001  1本の失敗で全体を止めない
                self.log.emit(T("  エラー: {0}: {1}").format(type(e).__name__, e))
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
    merged_from: list[Item] | None = None  # 手動でまとめる前の流星(元に戻す用。アプリを閉じるまで)


def merge_events(events: list[MeteorEvent]) -> MeteorEvent:
    """2つ以上の流星を1つにまとめる(最初から最後まで・範囲と線分を合わせる)。

    ファイル番号は番号の付いたもののうち最も小さいものを引き継ぐ。流星痕は測り直す。
    """
    evs = sorted(events, key=lambda e: e.start_frame)
    xs = [e.bbox[0] for e in evs] + [e.bbox[0] + e.bbox[2] for e in evs]
    ys = [e.bbox[1] for e in evs] + [e.bbox[1] + e.bbox[3] for e in evs]
    ids = [e.export_id for e in evs if e.export_id is not None]
    overrides = [e.post_override for e in evs if e.post_override is not None]
    return MeteorEvent(
        id=evs[0].id,
        start_frame=min(e.start_frame for e in evs),
        end_frame=max(e.end_frame for e in evs),
        fps=evs[0].fps,
        bbox=(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),
        peak_brightness=max(e.peak_brightness for e in evs),
        hits=sorted((h for e in evs for h in e.hits), key=lambda h: h.frame),
        reject=None,
        train_sec=None,
        post_override=max(overrides) if overrides else None,
        export_id=min(ids) if ids else None,
    )


class WheelGuard(QObject):
    """数値の入力欄・選択欄・スライダーは、クリックして選んだ(フォーカスがある)ときだけ
    スクロールで値を変える。

    設定欄をスクロールしている途中で、カーソルがたまたま入力欄の上で止まると、続きの
    スクロールでその値が変わってしまうのを防ぐ。そのスクロールは周りの設定欄のスクロールに回す。
    """

    TYPES = (QAbstractSpinBox, QComboBox, QSlider)

    def eventFilter(self, obj, ev):
        if ev.type() != QEvent.Type.Wheel or not isinstance(obj, QWidget):
            return False
        w = obj
        while w is not None and not isinstance(w, self.TYPES):  # 数値欄の中の文字欄なども
            if isinstance(w, QAbstractScrollArea):
                return False
            w = w.parentWidget()
        if w is None or w.hasFocus():
            return False
        area = w.parentWidget()
        while area is not None and not isinstance(area, QAbstractScrollArea):
            area = area.parentWidget()
        if area is not None:  # 値は変えずに、周りの欄をスクロールする
            QApplication.sendEvent(area.verticalScrollBar(), ev)
        return True


def guard_wheel(root: QWidget) -> None:
    """root の中の入力欄が、スクロールでフォーカスを取らないようにする(クリックかタブで選ぶ)。"""
    for w in root.findChildren(QWidget):
        if isinstance(w, WheelGuard.TYPES):
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)


# ---------------------------------------------------------------- メイン画面
# 一覧の見出しをクリックしたときの並べ替えの基準(列 → 値)。ここに無い列は時刻順
SORT_KEYS = {1: lambda ev: ev.export_id or 10 ** 9, 5: lambda ev: ev.duration_sec,
             6: lambda ev: ev.extent, 7: lambda ev: ev.peak_brightness}

class MainWindow(QMainWindow):
    COLS = (T("採用"), T("番号"), T("サムネイル"), T("動画位置"), T("撮影時刻"), T("長さ"), T("大きさ"), T("明るさ"),
            T("判定"), T("後の余白"))
    POST_COL = 9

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
        self._join_worker: JoinWorker | None = None
        self._stack_worker: TaskWorker | None = None
        self._frames_worker: TaskWorker | None = None
        self._redo_ids: set[int] = set()  # まとめた・元に戻したため、必ず作り直す番号
        self._wheel_guard = WheelGuard(self)
        QApplication.instance().installEventFilter(self._wheel_guard)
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
        guard_wheel(self)  # 右側の欄も
        self.statusBar().showMessage(T("動画を開いてください (⌘O)"))
        self._update_enabled()

    # ---------- UI 構築
    def _build_menu(self) -> None:
        m = self.menuBar().addMenu(T("ファイル"))
        for text, key, slot in [(T("動画を開く…"), "Ctrl+O", self.open_video_dialog),
                                (T("検出結果を開く…"), "Ctrl+Shift+O", self.open_results_dialog),
                                (T("検出結果を保存…"), "Ctrl+S", self.save_results_dialog)]:
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(slot)
            m.addAction(a)
        # 表示言語(どちらの言語でも読めるよう、両方の言葉で書く)
        lm = self.menuBar().addMenu("言語 / Language")
        group = QActionGroup(self)
        current = saved_language()
        for code, label in [("auto", "自動 (Mac の言語) / Automatic"), ("ja", "日本語"),
                            ("en", "English")]:
            a = QAction(label, self, checkable=True)
            a.setChecked(code == current)
            a.triggered.connect(lambda _=False, c=code: self._set_language(c))
            group.addAction(a)
            lm.addAction(a)

    def _set_language(self, code: str) -> None:
        save_language(code)
        QMessageBox.information(self, APP_NAME, "次に起動したときから、この言語で表示します。\n"
                                "The new language is used from the next launch.")

    def _build_left(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        # 動画
        g = QGroupBox(T("動画"))
        gl = QVBoxLayout(g)
        self.btn_open = QPushButton(T("動画を開く…"))
        self.btn_open.clicked.connect(self.open_video_dialog)
        self.lbl_video = QLabel(T("(未選択)"))
        self.lbl_video.setWordWrap(True)
        self.lbl_video.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        gl.addWidget(self.btn_open)
        gl.addWidget(self.lbl_video)
        v.addWidget(g)

        # 検出
        g = QGroupBox(T("検出"))
        f = QFormLayout(g)
        self.ed_start = QLineEdit()
        self.ed_start.setPlaceholderText(T("先頭から (例 3:00)"))
        self.ed_end = QLineEdit()
        self.ed_end.setPlaceholderText(T("最後まで (例 15:30)"))
        self.sp_sigma = QDoubleSpinBox(minimum=2.0, maximum=20.0, singleStep=0.5, value=6.0)
        self.sp_sigma.setToolTip(T("小さいほど暗い流星も拾うが誤検出が増える"))
        self.sp_minline = QSpinBox(minimum=5, maximum=500, value=25, suffix=" px")
        self.sp_minline.setToolTip(T("流星の線として拾う最小の長さ(1フレームで写る線分、元の解像度)"))
        self.sp_minext = QSpinBox(minimum=10, maximum=2000, value=60, suffix=" px")
        self.sp_minext.setToolTip(T("流星とみなす最小の大きさ(流れた範囲全体の対角、元の解像度)。"
                                  "これより短い光は流星にしない"))
        self.sp_focal = QSpinBox(minimum=8, maximum=600, value=35, suffix=" mm")
        self.sp_focal.setToolTip(T("撮影したレンズの焦点距離(フルサイズ換算)。"
                                 "「長さを合わせる」で、35mm・24p 基準の長さ 25 px / 60 px をこの焦点距離に換算します。"
                                 "動画を開いていれば、フレームレートも考えます(30p なら線分を約 0.8 倍)"))
        self.btn_focal = QPushButton(T("長さを合わせる"))
        self.btn_focal.clicked.connect(self._apply_focal)
        self.cb_scale = QComboBox()
        self.cb_scale.addItems(SCALES)
        self.sp_workers = QSpinBox(minimum=0, maximum=max(1, os.cpu_count() or 1), value=0)
        self.sp_workers.setSpecialValueText(T("自動 ({0})").format(default_workers()))
        self.sp_workers.setToolTip(T("動画を区間に分けて同時に解析する数。増やすと速くなるが、"
                                   "そのぶん CPU とメモリを使う"))
        self.cb_hwaccel = QComboBox()
        saved = load_speed_config()
        auto_note = (f"{HWACCEL_LABELS[resolve_hwaccel('auto')]}"
                     + (T(" ・bench の結果") if saved.get("hwaccel") else ""))
        self.cb_hwaccel.addItem(T("自動 ({0})").format(auto_note), "auto")
        for m in available_hwaccels():
            self.cb_hwaccel.addItem(HWACCEL_LABELS[m], m)
        self.cb_hwaccel.setToolTip(T("動画の読み込み方式。いちばん速い方式は "
                                   "「uv run meteor bench 動画」で測ると自動に設定されます"))
        self.chk_track = QCheckBox(T("飛行機・人工衛星を除外"))
        self.chk_track.setChecked(True)
        f.addRow(T("開始位置"), self.ed_start)
        f.addRow(T("終了位置"), self.ed_end)
        f.addRow(T("感度 (閾値σ)"), self.sp_sigma)
        f.addRow(T("最小の長さ (線分)"), self.sp_minline)
        f.addRow(T("最小の長さ (流星全体)"), self.sp_minext)
        hf = QHBoxLayout()
        hf.addWidget(self.sp_focal)
        hf.addWidget(self.btn_focal)
        f.addRow(T("レンズの焦点距離"), hf)
        f.addRow(T("解析解像度"), self.cb_scale)
        f.addRow(T("並列数"), self.sp_workers)
        f.addRow(T("読み込み方式"), self.cb_hwaccel)
        f.addRow(self.chk_track)
        self.lbl_mask = QLabel("")
        self.lbl_mask.setWordWrap(True)
        self.lbl_mask.setToolTip(T("赤く塗った範囲(地上風景など)は流星を探しません"))
        f.addRow(T("マスク"), self.lbl_mask)
        h = QHBoxLayout()
        self.btn_mask_edit = QPushButton(T("描く・直す…"))
        self.btn_mask_edit.setToolTip(T("動画の画面の上に、検出から除外する範囲(地上風景など)を塗ります"))
        self.btn_mask_edit.clicked.connect(self.edit_mask)
        b_file = QPushButton(T("ファイル…"))
        b_file.setToolTip(T("前に作ったマスク画像(白 = 調べる、黒 = 除外)を使います"))
        b_file.clicked.connect(self._choose_mask_file)
        self.btn_mask_off = QPushButton(T("使わない"))
        self.btn_mask_off.clicked.connect(lambda: self._set_mask(None))
        self.btn_mask_select = QPushButton(T("マスク内の候補を選ぶ"))
        self.btn_mask_select.setToolTip(T("いまの検出結果のうち、通り道の半分以上がマスク内にある候補を"
                                        "一覧で選びます(そのまま「選んだ候補を削除」で消せます)"))
        self.btn_mask_select.clicked.connect(self._select_masked)
        for b in (self.btn_mask_edit, b_file, self.btn_mask_off):
            h.addWidget(b)
        f.addRow(h)
        f.addRow(self.btn_mask_select)
        self.chk_auto = QCheckBox(T("検出後、確認せずにすべて書き出す"))
        self.chk_auto.setToolTip(T("検出が終わると、流星と判定したものを書き出し設定に従って自動で書き出します"))
        f.addRow(self.chk_auto)
        h = QHBoxLayout()
        self.btn_detect = QPushButton(T("検出開始"))
        self.btn_detect.clicked.connect(self.start_detect)
        self.btn_cancel = QPushButton(T("中止"))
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
        g = QGroupBox(T("カメラ時計の補正"))
        f = QFormLayout(g)
        self.chk_clock = QCheckBox(T("補正する (正しい時刻 = カメラ時刻 + ずれ)"))
        self.chk_clock.toggled.connect(self._clock_changed)
        self.sp_offset = QDoubleSpinBox(minimum=-86400, maximum=86400, decimals=2,
                                        singleStep=0.1, suffix=T(" 秒"))
        self.sp_offset.valueChanged.connect(self._clock_changed)
        f.addRow(self.chk_clock)
        f.addRow(T("ずれ"), self.sp_offset)
        sub = QLabel(T("または、ある瞬間の正しい時刻から計算:"))
        sub.setStyleSheet("color:#aaa;")
        f.addRow(sub)
        h = QHBoxLayout()
        self.ed_ref_pos = QLineEdit()
        self.ed_ref_pos.setPlaceholderText(T("動画位置 例 3:04.18"))
        self.ed_ref_pos.textChanged.connect(self._show_ref_camera_time)
        self.btn_ref_here = QPushButton(T("再生位置"))
        self.btn_ref_here.setToolTip(T("動画プレビューの現在位置を入れる"))
        self.btn_ref_here.clicked.connect(self._ref_from_player)
        h.addWidget(self.ed_ref_pos)
        h.addWidget(self.btn_ref_here)
        f.addRow(T("動画位置"), h)
        self.lbl_ref_cam = QLabel("")
        self.lbl_ref_cam.setStyleSheet("color:#aaa;")
        f.addRow(T("カメラ時刻"), self.lbl_ref_cam)
        h = QHBoxLayout()
        self.ed_true = QLineEdit()
        self.ed_true.setPlaceholderText(T("例 22:45:06.50"))
        self.btn_calc = QPushButton(T("計算"))
        self.btn_calc.clicked.connect(self._calc_offset)
        h.addWidget(self.ed_true)
        h.addWidget(self.btn_calc)
        f.addRow(T("正しい時刻"), h)
        self.lbl_clock = QLabel("")
        self.lbl_clock.setWordWrap(True)
        f.addRow(self.lbl_clock)
        v.addWidget(g)

        # 書き出し
        g = QGroupBox(T("書き出し"))
        f = QFormLayout(g)
        h = QHBoxLayout()
        self.ed_out = QLineEdit()
        self.ed_out.textChanged.connect(self._update_out_hint)
        b = QPushButton(T("参照…"))
        b.clicked.connect(self._choose_outdir)
        b_open = QPushButton(T("開く"))
        b_open.setToolTip(T("Finder で出力フォルダを開く"))
        b_open.clicked.connect(self._open_outdir)
        h.addWidget(self.ed_out)
        h.addWidget(b)
        h.addWidget(b_open)
        f.addRow(T("出力フォルダ"), h)
        self.lbl_out_hint = QLabel("")
        self.lbl_out_hint.setWordWrap(True)
        self.lbl_out_hint.setStyleSheet("color:#aaa;")
        f.addRow(self.lbl_out_hint)
        self.chk_clip = QCheckBox(T("動画クリップ (.mp4)"))
        self.chk_clip.setChecked(True)
        self.chk_still = QCheckBox(T("静止画 (流星のフレームを比較明合成)"))
        self.chk_still.setChecked(True)
        self.chk_full_still = QCheckBox(T("静止画 (切り出した範囲の全フレームを比較明合成)"))
        self.chk_full_still.setToolTip(
            T("前後の余白(流星痕で延ばした分も含む)の全フレームを比較明合成します (_full.tif など)。"
              "流星痕も写りますが、範囲が長いと星も線になります"))
        self.chk_stamp = QCheckBox(T("撮影時刻を表示 (タイムスタンプ)"))
        self.chk_stamp.setChecked(True)
        self.cb_fmt = QComboBox()
        self.cb_fmt.addItems(FORMATS)
        self.sp_pre = QDoubleSpinBox(minimum=0, maximum=30, value=1.0, singleStep=0.5, suffix=T(" 秒"))
        self.sp_post = QDoubleSpinBox(minimum=0, maximum=30, value=1.0, singleStep=0.5,
                                      suffix=T(" 秒"))
        self.chk_combined = QCheckBox(T("静止画 → 動画 を1本にまとめた動画"))
        self.chk_combined.setToolTip(T("比較明合成の静止画を指定秒数表示してから、流星の動画を続けます "
                                     "(_combined.mp4)"))
        self.sp_still_sec = QDoubleSpinBox(minimum=0.1, maximum=60, value=1.0, singleStep=0.5,
                                           decimals=1, suffix=T(" 秒"))
        self._build_box_settings()
        self.chk_digest = QCheckBox(T("全流星を1本の動画に結合する"))
        self.chk_digest.setToolTip(T("書き出した動画(まとめた動画があればそちら)を時刻順に結合します "
                                   "(_all_meteors.mp4)"))
        self.chk_digest_sel = QCheckBox(T("チェックした流星だけを1本の動画に結合する"))
        self.chk_digest_sel.setToolTip(
            T("明るい流星だけのまとめ動画などを作るときに。チェックした流星を時刻順に結合し、"
            "<動画名>_<名前>.mp4 に保存します。書き出し済みの流星は「作り直さない」をオンに"
            "しておくとすぐにできます"))
        self.ed_digest_name = QLineEdit("selected")
        self.ed_digest_name.setPlaceholderText("selected")
        self.ed_digest_name.setToolTip(T("ファイル名に付ける名前 (例 bright → C0088_bright.mp4)"))
        self.chk_digest_sel.toggled.connect(self.ed_digest_name.setEnabled)
        self.chk_combined.toggled.connect(self.sp_still_sec.setEnabled)
        f.addRow(self.chk_clip)
        f.addRow(self.chk_still)
        f.addRow(self.chk_full_still)
        f.addRow(self.chk_combined)
        f.addRow(T("　静止画の表示時間"), self.sp_still_sec)
        f.addRow(self.chk_box)
        f.addRow(self.box_panel)
        self.chk_mute = QCheckBox(T("音声を削除 (無音で書き出す)"))
        f.addRow(self.chk_digest)
        f.addRow(self.chk_digest_sel)
        f.addRow(T("　ファイル名に付ける名前"), self.ed_digest_name)
        f.addRow(self.chk_mute)
        f.addRow(self.chk_stamp)
        f.addRow(T("静止画の形式"), self.cb_fmt)
        f.addRow(T("前の余白"), self.sp_pre)
        f.addRow(T("後の余白"), self.sp_post)
        self.chk_train = QCheckBox(T("流星痕が見えているあいだ後の余白を延ばす"))
        self.chk_train.setToolTip(T("流星が消えた後も通り道に光が残っていれば、その長さを測って"
                                  "後の余白を延ばします(痕の無い流星はそのまま)"))
        self.sp_train_margin = QDoubleSpinBox(minimum=0, maximum=30, value=2.0, singleStep=0.5,
                                              suffix=T(" 秒"))
        self.sp_train_margin.setToolTip(T("測った痕の長さに加える余裕。淡い痕まで残したいときは大きく"))
        self.sp_train_max = QDoubleSpinBox(minimum=1, maximum=600, value=60, singleStep=10,
                                           decimals=0, suffix=T(" 秒"))
        h = QHBoxLayout()
        h.addWidget(QLabel(T("余裕 +")))
        h.addWidget(self.sp_train_margin)
        h.addWidget(QLabel(T("上限")))
        h.addWidget(self.sp_train_max)
        self.chk_train.toggled.connect(self.sp_train_margin.setEnabled)
        self.chk_train.toggled.connect(self.sp_train_max.setEnabled)
        f.addRow(self.chk_train)
        f.addRow("　", h)
        note = QLabel(T("流星ごとの後の余白は、一覧の「後の余白」をダブルクリックして指定できます"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#aaa;")
        f.addRow(note)
        self.chk_skip_existing = QCheckBox(T("書き出し済みのファイルは作り直さない"))
        self.chk_skip_existing.setToolTip(T("中断した書き出しを続きから行うときに使います。"
                                          "設定を変えて作り直すときはオフにしてください"))
        f.addRow(self.chk_skip_existing)
        h = QHBoxLayout()
        self.btn_export = QPushButton(T("チェックした流星を書き出す"))
        self.btn_export.clicked.connect(self.start_export)
        self.btn_export_cancel = QPushButton(T("中止"))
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
        g = QGroupBox(T("複数の動画を確認なしで「検出→書き出し」"))
        bv = QVBoxLayout(g)
        note = QLabel(T("左の検出・時計補正・書き出しの設定で、全動画を最初から最後まで処理します。"
                      "SDカードのフォルダ(例 CLIP)を追加すると中の動画をすべて処理します。"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#aaa;")
        bv.addWidget(note)
        self.list_batch = QListWidget()
        self.list_batch.setMinimumHeight(90)
        bv.addWidget(self.list_batch)
        h = QHBoxLayout()
        for text, slot in [(T("動画を追加…"), self._batch_add_files),
                           (T("フォルダを追加…"), self._batch_add_folder),
                           (T("クリア"), lambda: (self.list_batch.clear(), self._update_enabled()))]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            h.addWidget(b)
        bv.addLayout(h)
        self.chk_skip_done = QCheckBox(T("完了済みの動画はスキップ (中断した一括処理を続きから行う)"))
        self.chk_skip_done.setToolTip(T("書き出しまで終わった動画は飛ばし、途中の動画は続きから処理します。"
                                      "設定を変えて全部作り直すときはオフにしてください"))
        bv.addWidget(self.chk_skip_done)
        h = QHBoxLayout()
        self.btn_batch = QPushButton(T("一括処理を開始"))
        self.btn_batch.clicked.connect(self.start_batch)
        self.btn_batch_cancel = QPushButton(T("中止"))
        self.btn_batch_cancel.clicked.connect(self.cancel_batch)
        h.addWidget(self.btn_batch)
        h.addWidget(self.btn_batch_cancel)
        bv.addLayout(h)
        self.lbl_batch = QLabel("")
        self.pb_batch_files = QProgressBar()
        self.pb_batch_files.setFormat(T("動画 %v / %m"))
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
        guard_wheel(w)
        scroll = QScrollArea()
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(500)
        return scroll

    def _build_right(self) -> QWidget:
        split = QSplitter(Qt.Orientation.Vertical)

        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        h = QHBoxLayout()
        self.lbl_count = QLabel(T("検出結果"))
        self.chk_show_rej = QCheckBox(T("除外された候補も表示"))
        self.chk_show_rej.toggled.connect(self._rebuild_table)
        b_all = QPushButton(T("すべてチェック"))
        b_all.clicked.connect(lambda: self._set_all_checked(True))
        b_none = QPushButton(T("すべて外す"))
        b_none.clicked.connect(lambda: self._set_all_checked(False))
        b_over = QPushButton(T("余白を指定した流星だけ"))
        b_over.setToolTip(T("一覧の「後の余白」を個別に指定した流星だけにチェックを付けます"))
        b_over.clicked.connect(self._check_overridden_only)
        h.addWidget(self.lbl_count)
        h.addStretch(1)
        h.addWidget(self.chk_show_rej)
        h.addWidget(b_all)
        h.addWidget(b_none)
        h.addWidget(b_over)
        tv.addLayout(h)
        h = QHBoxLayout()
        self.btn_merge = QPushButton(T("選んだ流星を1つにまとめる"))
        self.btn_merge.setToolTip(T("1つの流星が2つ以上に分かれて検出されたとき、選んだものを1つの流星として"
                                  "扱います(⌘ / shift で複数選択)"))
        self.btn_merge.clicked.connect(self._merge_selected)
        self.btn_unmerge = QPushButton(T("まとめを元に戻す"))
        self.btn_unmerge.clicked.connect(self._unmerge_selected)
        self.btn_delete = QPushButton(T("選んだ候補を削除"))
        self.btn_delete.setToolTip(T("地上風景などの誤検出を、検出結果と保存済みの JSON から取り除きます"
                                   "(delete キーでも削除できます)"))
        self.btn_delete.clicked.connect(self._delete_selected)
        b_sel = QPushButton(T("選んだ流星だけチェック"))
        b_sel.setToolTip(T("一覧で選んだ(青く反転させた)行だけをチェックします。"
                         "⌘ / shift を押しながら行をクリックすると複数選べます"))
        b_sel.clicked.connect(self._check_selected_only)
        b_ids = QPushButton(T("番号でチェック…"))
        b_ids.setToolTip(T("書き出しファイルの番号を入力して、その流星だけをチェックします(例 53, 85, 92-94)"))
        b_ids.clicked.connect(self._check_ids_dialog)
        h.addStretch(1)
        h.addWidget(self.btn_merge)
        h.addWidget(self.btn_unmerge)
        h.addWidget(self.btn_delete)
        h.addWidget(b_sel)
        h.addWidget(b_ids)
        tv.addLayout(h)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(list(self.COLS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setToolTip(T("⌘ / shift を押しながらクリックすると複数選べます"))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for key in (QKeySequence.StandardKey.Delete, QKeySequence(Qt.Key.Key_Backspace)):
            sc = QShortcut(key, self.table)
            sc.setContext(Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(self._delete_selected)
        self.table.setIconSize(QSize(96, 96))
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(100)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setStretchLastSection(True)
        hh.setSectionsClickable(True)
        hh.sectionClicked.connect(self._header_clicked)
        hh.setToolTip(T("「番号」「長さ」「大きさ」「明るさ」の見出しをクリックすると並べ替えます"
                      "(もう一度で逆順、ほかの見出しで時刻順)"))
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.cellDoubleClicked.connect(self._cell_double_clicked)
        tv.addWidget(self.table)
        self.tabs_top = QTabWidget()
        self.tabs_top.addTab(top, T("検出結果"))
        self.tabs_top.addTab(self._batch_group, T("一括処理"))
        self.tabs_top.addTab(self._build_join_tab(), T("動画結合"))
        self.tabs_top.addTab(self._build_stack_tab(), T("動画フレーム合成"))
        self.tabs_top.addTab(self._build_frames_tab(), T("フレーム静止画抽出"))
        split.addWidget(self.tabs_top)

        self.tabs = QTabWidget()
        self.view_still = ImageView(T("流星を選択するとプレビューを表示します"))
        self.tabs.addTab(self.view_still, T("静止画 (比較明)"))
        self.tabs.addTab(self._build_player(), T("動画"))
        split.addWidget(self.tabs)
        split.setSizes([430, 520])
        return split

    def _build_player(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        if not HAS_MULTIMEDIA:
            self.player = None
            v.addWidget(QLabel(T("この環境では動画プレビューを利用できません")))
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
        self.btn_play = QPushButton(T("▶ 再生"))
        self.btn_play.clicked.connect(self._toggle_play)
        self.chk_loop = QCheckBox(T("流星の前後をくり返し"))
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
        self.chk_box = QCheckBox(T("静止画の流星を囲む (暗い流星を見つけやすく)"))
        self.chk_box.setToolTip(T("まとめ動画の静止画に、検出した流星を楕円(または四角)で囲みます"))
        self.box_panel = QWidget()
        f = QFormLayout(self.box_panel)
        f.setContentsMargins(18, 0, 0, 0)
        self.chk_box_still = QCheckBox(T("静止画ファイルにも付ける"))
        self.cb_box_shape = QComboBox()
        self.cb_box_shape.addItems(BOX_SHAPES)
        self._box_color = QColor(DEFAULT_BOX_COLOR)
        self.btn_box_color = QPushButton()
        self.btn_box_color.setToolTip(T("枠の色を選ぶ"))
        self.btn_box_color.clicked.connect(self._choose_box_color)
        self.sp_box_opacity = QSpinBox(minimum=5, maximum=100, value=80, suffix=" %")
        self.sp_box_width = QSpinBox(minimum=0, maximum=60, value=0, suffix=" px")
        self.sp_box_width.setSpecialValueText(T("自動"))
        h = QHBoxLayout()
        h.addWidget(self.sp_box_opacity)
        h.addWidget(QLabel(T("太さ")))
        h.addWidget(self.sp_box_width)
        f.addRow(self.chk_box_still)
        f.addRow(T("形"), self.cb_box_shape)
        f.addRow(T("色"), self.btn_box_color)
        f.addRow(T("不透明度"), h)
        h = QHBoxLayout()
        self.cb_box_fav = QComboBox()
        self.cb_box_fav.setToolTip(T("保存しておいた枠の設定を呼び出す"))
        self.cb_box_fav.activated.connect(self._apply_box_favorite)
        b_add = QPushButton(T("登録"))
        b_add.setToolTip(T("今の色・不透明度・太さをお気に入りに登録"))
        b_add.clicked.connect(self._add_box_favorite)
        b_del = QPushButton(T("削除"))
        b_del.clicked.connect(self._delete_box_favorite)
        h.addWidget(self.cb_box_fav, 1)
        h.addWidget(b_add)
        h.addWidget(b_del)
        f.addRow(T("お気に入り"), h)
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
        c = QColorDialog.getColor(self._box_color, self, T("枠の色"))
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
        self.cb_box_fav.addItem(T("選んでください…"))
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
        name, ok = QInputDialog.getText(self, T("お気に入りに登録"), T("名前:"), text=default)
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
        self.sp_minext.setValue(int(s.value("min_extent", 60)))
        self.sp_focal.setValue(int(s.value("focal", 35)))
        self.sp_workers.setValue(int(s.value("workers", 0)))
        i = self.cb_hwaccel.findData(str(s.value("hwaccel", "auto")))
        self.cb_hwaccel.setCurrentIndex(max(0, i))
        sv = s.value("scale_value")  # 値で覚える(表示の言語が変わっても戻せるように)
        names = [k for k, v in SCALES.items() if sv is not None and abs(v - float(sv)) < 1e-9]
        self.cb_scale.setCurrentText(names[0] if names else str(s.value("scale", next(iter(SCALES)))))
        self.chk_clip.setChecked(s.value("clip", "true") == "true")
        self.chk_still.setChecked(s.value("still", "true") == "true")
        self.chk_full_still.setChecked(s.value("full_still", "false") == "true")
        self.chk_stamp.setChecked(s.value("stamp", "true") == "true")
        self.cb_fmt.setCurrentText(str(s.value("fmt", next(iter(FORMATS)))))
        self.chk_auto.setChecked(s.value("auto_export", "false") == "true")
        self.chk_combined.setChecked(s.value("combined", "false") == "true")
        self.sp_still_sec.setValue(float(s.value("still_sec", 1.0)))
        self.sp_still_sec.setEnabled(self.chk_combined.isChecked())
        mp = str(s.value("mask_path", "") or "")
        self._set_mask(Path(mp) if mp else None)
        self.chk_digest.setChecked(s.value("digest", "false") == "true")
        self.chk_digest_sel.setChecked(s.value("digest_checked", "false") == "true")
        self.ed_digest_name.setText(str(s.value("digest_name", "selected")))
        self.ed_digest_name.setEnabled(self.chk_digest_sel.isChecked())
        self.chk_mute.setChecked(s.value("mute", "false") == "true")
        self.chk_skip_existing.setChecked(s.value("skip_existing", "false") == "true")
        self.chk_skip_done.setChecked(s.value("skip_done", "true") == "true")
        self.chk_train.setChecked(s.value("train", "false") == "true")
        self.sp_train_margin.setValue(float(s.value("train_margin", 2.0)))
        self.sp_train_max.setValue(float(s.value("train_max", 60)))
        self.sp_train_margin.setEnabled(self.chk_train.isChecked())
        self.sp_train_max.setEnabled(self.chk_train.isChecked())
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
        s.setValue("min_extent", self.sp_minext.value())
        s.setValue("focal", self.sp_focal.value())
        s.setValue("workers", self.sp_workers.value())
        s.setValue("hwaccel", self.cb_hwaccel.currentData())
        s.setValue("scale", self.cb_scale.currentText())
        s.setValue("scale_value", SCALES.get(self.cb_scale.currentText(), 0.5))
        s.setValue("clip", "true" if self.chk_clip.isChecked() else "false")
        s.setValue("still", "true" if self.chk_still.isChecked() else "false")
        s.setValue("full_still", "true" if self.chk_full_still.isChecked() else "false")
        s.setValue("stamp", "true" if self.chk_stamp.isChecked() else "false")
        s.setValue("fmt", self.cb_fmt.currentText())
        s.setValue("auto_export", "true" if self.chk_auto.isChecked() else "false")
        s.setValue("combined", "true" if self.chk_combined.isChecked() else "false")
        s.setValue("still_sec", self.sp_still_sec.value())
        s.setValue("digest", "true" if self.chk_digest.isChecked() else "false")
        s.setValue("digest_checked", "true" if self.chk_digest_sel.isChecked() else "false")
        s.setValue("digest_name", self.ed_digest_name.text())
        s.setValue("mute", "true" if self.chk_mute.isChecked() else "false")
        s.setValue("skip_existing", "true" if self.chk_skip_existing.isChecked() else "false")
        s.setValue("skip_done", "true" if self.chk_skip_done.isChecked() else "false")
        s.setValue("train", "true" if self.chk_train.isChecked() else "false")
        s.setValue("train_margin", self.sp_train_margin.value())
        s.setValue("train_max", self.sp_train_max.value())
        s.setValue("box", "true" if self.chk_box.isChecked() else "false")
        s.setValue("box_still", "true" if self.chk_box_still.isChecked() else "false")
        s.setValue("box_settings", json.dumps(self._box_settings()))
        s.setValue("box_favorites", json.dumps(self._box_favorites, ensure_ascii=False))
        if self.ed_out.text():
            s.setValue("outbase", self.ed_out.text())

    def closeEvent(self, e):
        self._save_settings()
        for w in (self._detect_worker, self._thumb_worker, self._export_worker,
                  self._batch_worker, self._join_worker, self._stack_worker,
                  self._frames_worker):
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
        path, _ = QFileDialog.getOpenFileName(self, T("動画を開く"), start,
                                              T("動画 (*.mp4 *.MP4 *.mov *.MOV *.mts *.MTS *.avi);;"
                                              "すべて (*)"))
        if path:
            self.open_video(Path(path))

    def open_video(self, path: Path, keep_results: bool = False) -> bool:
        try:
            info = probe(path)
            meta = load_meta(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, T("動画を開けません:\n{0}").format(e))
            return False
        self._stop_thumbs()
        self.info, self.meta = info, meta
        self.settings.setValue("last_dir", str(path.parent))
        dur = info.frame_count / info.fps
        lines = [f"<b>{path.name}</b>",
                 T("{0}×{1}  {2:.3f} fps  長さ {3}").format(info.width, info.height, info.fps, fmt_pos(dur))]
        if meta:
            lines.append(T("録画開始 {0:%Y-%m-%d %H:%M:%S} {1}  ({2})").format(meta.start, meta.tz_label, meta.xml.name))
            if meta.model:
                lines.append(f"{meta.model}  {meta.lens or ''}")
        else:
            lines.append(T("<span style='color:#e8a33d'>撮影時刻XMLなし (時刻表示・補正は不可)</span>"))
        self.lbl_video.setText("<br>".join(lines))
        self._update_out_hint()
        if self.player is not None:
            self.player.setSource(QUrl.fromLocalFile(str(path)))
        if not keep_results:
            self.items = []
            self._json_path = None
            self._redo_ids = set()
            self._rebuild_table()
            self._clear_preview()
        self._clock_changed()
        self._update_enabled()
        self.statusBar().showMessage(T("{0} を開きました").format(path.name))
        return True

    # ---------- 検出
    def start_detect(self) -> None:
        if self.info is None:
            return
        try:
            t0 = parse_pos(self.ed_start.text()) or 0.0
            t1 = parse_pos(self.ed_end.text())
        except ValueError:
            QMessageBox.warning(self, APP_NAME, T("開始・終了位置は 3:04 や 184.2 の形式で入力してください"))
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
            answer = self._ask_resume(T("約 {0:.0f}%").format(fr * 100))
            if answer is None:
                return
            resume = answer == "resume"
        w = DetectWorker(self.info.path, p, start, end, checkpoint=cp, resume=resume,
                         workers=self.sp_workers.value(), hwaccel=self.cb_hwaccel.currentData())
        w.progress.connect(self._detect_progress)
        w.count.connect(self._detect_count)
        self._live_count = 0
        w.finished.connect(self._detect_done)
        w.failed.connect(self._detect_failed)
        w.cancelled.connect(self._detect_cancelled)
        self._detect_worker = w
        self._stop_thumbs()
        self._clear_preview()
        self._t_start = time.monotonic()
        self.pb_detect.setValue(0)
        self.lbl_detect.setText(T("検出中…"))
        self._save_settings()
        self._run(w, w.finished, w.failed, w.cancelled)
        self._update_enabled()

    def _ask_resume(self, pos: str) -> str | None:
        """'resume' / 'new' / None(キャンセル)。"""
        box = QMessageBox(QMessageBox.Icon.Question, APP_NAME,
                          T("前回、この動画を同じ設定で {0} まで検出して中断しています。\n続きから再開しますか?").format(pos), parent=self)
        b_resume = box.addButton(T("続きから再開"), QMessageBox.ButtonRole.AcceptRole)
        b_new = box.addButton(T("最初から検出"), QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(T("キャンセル"), QMessageBox.ButtonRole.RejectRole)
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
            self.lbl_detect.setText(T("中止しています…"))

    @Slot(int, int)
    def _detect_progress(self, done: int, total: int) -> None:
        self.pb_detect.setMaximum(max(total, 1))
        self.pb_detect.setValue(done)
        el = time.monotonic() - self._t_start
        if done > 0 and self.info:
            rate = done / el
            remain = (total - done) / rate if rate > 0 else 0
            self.lbl_detect.setText(T("{0} / {1}  ({2:.0f} fps, 残り約 {3})   流星 {4} 件").format(fmt_pos(done / self.info.fps), fmt_pos(total / self.info.fps), rate, fmt_pos(remain)[:-3], self._live_count))

    @Slot(int)
    def _detect_count(self, n: int) -> None:
        self._live_count = n

    @Slot(object, object)
    def _detect_done(self, meteors: list[MeteorEvent], rejected: list[MeteorEvent]) -> None:
        self._detect_worker = None
        el = time.monotonic() - self._t_start
        self.items = ([Item(e, True) for e in meteors] + [Item(e, False) for e in rejected])
        self.items.sort(key=lambda it: it.ev.start_frame)
        self.lbl_detect.setText(T("完了: 流星 {0} 件 / 除外 {1} 件 ({2:.0f} 秒)").format(len(meteors), len(rejected), el))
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
        self.lbl_detect.setText(T("エラー"))
        QMessageBox.warning(self, APP_NAME, T("検出に失敗しました:\n{0}").format(msg))
        self._update_enabled()

    @Slot(object, object, float)
    def _detect_cancelled(self, meteors: list, rejected: list, fraction: float) -> None:
        """中止: それまでに終わった区間で見つかった候補を一覧に出す(途中経過は保存済み)。"""
        self._detect_worker = None
        self.items = sorted([Item(e, True) for e in meteors] + [Item(e, False) for e in rejected],
                            key=lambda it: it.ev.start_frame)
        self.lbl_detect.setText(T("中止: 約 {0:.0f}% 検出済み (流星 {1} 件)。「検出開始」で続きから再開できます").format(fraction * 100, len(meteors)))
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
        col, desc = getattr(self, "_sort", (None, False))
        if col in SORT_KEYS:
            key = SORT_KEYS[col]
            self.row_uids.sort(key=lambda u: key(self.items[u].ev), reverse=desc)
        self.table.setRowCount(len(self.row_uids))
        for row, uid in enumerate(self.row_uids):
            it = self.items[uid]
            ev = it.ev
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                         | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if it.checked else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, chk)
            cells = [f"{ev.export_id:03d}" if ev.export_id is not None else "—", "",
                     fmt_pos(ev.start_sec), "",
                     T("{0:.2f} 秒 ({1}f)").format(ev.duration_sec, ev.n_frames), f"{ev.extent:.0f} px",
                     f"{ev.peak_brightness:.0f}", REJECT_LABELS.get(ev.reject, T("除外: {0}").format(ev.reject)), self._post_text(ev)]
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
        self.lbl_count.setText(T("検出結果: 流星 {0} 件 / 除外 {1} 件  —  書き出し対象 {2} 件").format(n_m, len(self.items) - n_m, n_c))

    @Slot(QTableWidgetItem)
    def _item_changed(self, cell: QTableWidgetItem) -> None:
        if self._building or cell.column() != 0:
            return
        uid = self.row_uids[cell.row()]
        self.items[uid].checked = cell.checkState() == Qt.CheckState.Checked
        self._update_count()
        self._update_enabled()

    def _post_text(self, ev: MeteorEvent) -> str:
        if ev.post_override is not None:
            return T("指定 {0:.1f} 秒").format(ev.post_override)
        if ev.train_sec is not None:
            if ev.train_sec > 0.5:
                total = min(self.sp_train_max.value(), ev.train_sec + self.sp_train_margin.value())
                return T("痕 {0:.1f} 秒 → {1:.1f} 秒").format(ev.train_sec, max(self.sp_post.value(), total))
            return T("自動 (痕なし)")
        return T("自動")

    def _cell_double_clicked(self, row: int, col: int) -> None:
        if col != self.POST_COL or row >= len(self.row_uids):
            return
        ev = self.items[self.row_uids[row]].ev
        cur = "" if ev.post_override is None else f"{ev.post_override:g}"
        text, ok = QInputDialog.getText(
            self, T("後の余白"), T("この流星の後の余白(秒)。空欄にすると自動(書き出し欄の設定)に戻ります:"),
            text=cur)
        if not ok:
            return
        text = text.strip()
        try:
            ev.post_override = None if not text else max(0.0, float(text))
        except ValueError:
            QMessageBox.warning(self, APP_NAME, T("秒数を数字で入力してください (例 5 や 3.5)"))
            return
        cell = self.table.item(row, self.POST_COL)
        if cell is not None:
            cell.setText(self._post_text(ev))

    def _check_overridden_only(self) -> None:
        n = 0
        for it in self.items:
            it.checked = it.ev.post_override is not None
            n += it.checked
        self._rebuild_table()
        self._update_enabled()
        if n == 0:
            QMessageBox.information(self, APP_NAME, T("後の余白を個別に指定した流星はありません"))

    def _set_all_checked(self, on: bool) -> None:
        for uid in self.row_uids:
            self.items[uid].checked = on
        self._rebuild_table()
        self._update_enabled()

    def _selected_uids(self) -> list[int]:
        sm = self.table.selectionModel()
        rows = sorted({i.row() for i in sm.selectedRows()}) if sm else []
        return [self.row_uids[r] for r in rows if r < len(self.row_uids)]

    def _check_selected_only(self) -> None:
        sel = set(self._selected_uids())
        if not sel:
            QMessageBox.information(self, APP_NAME, T("一覧で流星を選んでください"))
            return
        for uid, it in enumerate(self.items):
            it.checked = uid in sel
        self._rebuild_table()
        self._update_enabled()

    def _header_clicked(self, col: int) -> None:
        old, desc = getattr(self, "_sort", (None, False))
        if col not in SORT_KEYS:
            self._sort = (None, False)
            self.table.horizontalHeader().setSortIndicatorShown(False)
        else:
            # 明るさ・長さ・大きさは大きい順から、番号は小さい順から
            desc = (not desc) if col == old else col != 1
            self._sort = (col, desc)
            hh = self.table.horizontalHeader()
            hh.setSortIndicatorShown(True)
            hh.setSortIndicator(col, Qt.SortOrder.DescendingOrder if desc
                                else Qt.SortOrder.AscendingOrder)
        self._rebuild_table()

    def _check_ids_dialog(self) -> None:
        text, ok = QInputDialog.getText(
            self, T("番号でチェック"),
            T("チェックする流星の番号(書き出しファイルの番号)。カンマか空白で区切り、範囲は 92-94 のように書けます:"),
            text=str(self.settings.value("check_ids", "")))
        if not ok or not text.strip():
            return
        try:
            ids = parse_ids(text)
        except ValueError as e:
            QMessageBox.warning(self, APP_NAME, T("番号として読めない部分があります: {0}").format(e))
            return
        self.settings.setValue("check_ids", text.strip())
        missing = self.check_ids(ids)
        if missing:
            QMessageBox.information(self, APP_NAME, T("一覧に無い番号: ")
                                    + ", ".join(f"{n:03d}" for n in sorted(missing)))

    def check_ids(self, ids: set[int]) -> set[int]:
        """番号 ids の流星だけをチェックする。一覧に無かった番号を返す。"""
        found = set()
        for it in self.items:
            it.checked = it.ev.export_id in ids
            if it.checked:
                found.add(it.ev.export_id)
        self._rebuild_table()
        self._update_enabled()
        return ids - found

    def _merge_selected(self) -> None:
        uids = self._selected_uids()
        if len(uids) < 2:
            QMessageBox.information(self, APP_NAME, T("まとめる流星を2つ以上選んでください(⌘ / shift を押しながら"
                                    "クリック)"))
            return
        parts = sorted((self.items[u] for u in uids), key=lambda it: it.ev.start_frame)
        gap = (parts[-1].ev.start_frame - parts[0].ev.end_frame) / parts[0].ev.fps
        lines = "\n".join(T("  {0}  ({1:.2f} 秒)").format(fmt_pos(it.ev.start_sec), it.ev.duration_sec)
                           + (T("  番号 {0:03d}").format(it.ev.export_id) if it.ev.export_id else "")
                           for it in parts)
        msg = T("次の {0} つを1つの流星にまとめます:\n{1}").format(len(parts), lines)
        if gap > 3:
            msg += T("\n\n※ 時間が {0:.1f} 秒離れています。同じ流星か確認してください。").format(gap)
        if QMessageBox.question(self, APP_NAME, msg) != QMessageBox.StandardButton.Yes:
            return
        merged = merge_events([it.ev for it in parts])
        if merged.export_id is not None:  # 引き継いだ番号のファイルは、まとめる前の一部分だけ
            self._redo_ids.add(merged.export_id)
        # 吸収される側の番号で書き出し済みのファイル
        old_ids = sorted({it.ev.export_id for it in parts if it.ev.export_id is not None}
                         - {merged.export_id})
        self._stop_thumbs()
        new_item = Item(merged, True, merged_from=parts)
        keep = [it for it in self.items if all(it is not p for p in parts)]
        self.items = sorted(keep + [new_item], key=lambda it: it.ev.start_frame)
        self._rebuild_table()
        self._select_item(new_item)
        self._start_thumbs()
        self._update_enabled()
        if old_ids:
            self._trash_old_files(old_ids)

    # 「最小の長さ」の基準(35mm レンズ・24p で撮ったときにちょうどよい値)
    BASE_FOCAL, BASE_MIN_LINE, BASE_MIN_EXTENT, BASE_FPS = 35, 25, 60, 24000 / 1001

    def _apply_focal(self) -> None:
        """焦点距離(と開いている動画のフレームレート)に合わせて最小の長さを換算する。

        写る長さは焦点距離に比例する。1フレームの線分の長さは露出時間(最長で 1/フレームレート)
        に比例するので、30p なら 24p の約 0.8 倍にする。流星全体の長さはフレームレートに関係しない。
        """
        r = self.sp_focal.value() / self.BASE_FOCAL
        fr = min(1.0, self.BASE_FPS / self.info.fps) if self.info is not None and self.info.fps else 1.0
        self.sp_minline.setValue(max(5, round(self.BASE_MIN_LINE * r * fr)))
        self.sp_minext.setValue(max(10, round(self.BASE_MIN_EXTENT * r)))
        if fr < 0.999:
            msg = T("{0} mm・{3:.2f} fps に合わせました: 線分 {1} px、流星全体 {2} px").format(
                self.sp_focal.value(), self.sp_minline.value(), self.sp_minext.value(), self.info.fps)
        else:
            msg = T("{0} mm に合わせました: 線分 {1} px、流星全体 {2} px").format(
                self.sp_focal.value(), self.sp_minline.value(), self.sp_minext.value())
        self.statusBar().showMessage(msg, 8000)

    # ---------- マスク(検出から除外する範囲)
    mask_path: Path | None = None

    def _set_mask(self, path: Path | None) -> None:
        self.mask_path = path
        self.settings.setValue("mask_path", str(path) if path else "")
        if path is None:
            self.lbl_mask.setText(T("なし"))
        elif not path.is_file():
            self.lbl_mask.setText(T("<span style='color:#e8a33d'>見つかりません: {0}</span>").format(path.name))
        else:
            self.lbl_mask.setText(path.name)
            self.lbl_mask.setToolTip(str(path))
        if hasattr(self, "btn_delete"):  # 起動中(画面を作っている途中)は後でまとめて更新する
            self._update_enabled()

    def _choose_mask_file(self) -> None:
        start = str(self.mask_path.parent if self.mask_path else self._outbase())
        p, _ = QFileDialog.getOpenFileName(self, T("マスク画像を選ぶ"), start, T("画像 (*.png *.jpg *.tif)"))
        if p:
            self._set_mask(Path(p))

    def _default_mask_path(self) -> Path:
        if self.mask_path is not None:
            return self.mask_path
        return self._outbase() / T("マスク") / f"{self.info.path.stem}_mask.png"

    def edit_mask(self) -> None:
        """動画の画面の上に除外範囲を塗る画面を開き、保存したらそのマスクを使う。"""
        if self.info is None:
            QMessageBox.information(self, APP_NAME, T("先に動画を開いてください(画面の上に塗ります)"))
            return
        from . import mask as M
        from .mask_editor import MaskDialog

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            bg = M.background(self.info.path)
            keep = None
            if self.mask_path is not None and self.mask_path.is_file():
                keep = M.load(self.mask_path, bg.shape[1], bg.shape[0])
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, T("マスクの画面を開けません:\n{0}").format(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        path = self._default_mask_path()
        if is_camera_card_path(path.parent):
            path = self._outbase() / T("マスク") / path.name
        dlg = MaskDialog(self, bg, keep, path)
        guard_wheel(dlg)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        keep = dlg.canvas.keep()
        if path.exists():  # 直す前のマスクも残しておく
            put_aside([path])
        try:
            M.save(path, keep)
        except RuntimeError as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            return
        self._set_mask(path)
        msg = T("マスクを保存しました: {0}\n次の検出から、塗った範囲は調べません。").format(path)
        if self.items:
            n = self._select_masked(quiet=True)
            if n:
                msg += (T("\n\nいまの検出結果のうち、マスク内にある候補 {0} 件を一覧で選びました。誤検出なら「選んだ候補を削除」で消せます。").format(n))
        QMessageBox.information(self, APP_NAME, msg)

    def _select_masked(self, quiet: bool = False) -> int:
        """通り道の半分以上がマスク内にある候補を一覧で選ぶ。選んだ数を返す。"""
        if self.info is None or self.mask_path is None or not self.mask_path.is_file():
            return 0
        from . import mask as M

        keep = M.load(self.mask_path, min(self.info.width, M.PREVIEW_WIDTH),
                      round(self.info.height * min(self.info.width, M.PREVIEW_WIDTH)
                            / self.info.width))
        uids = {u for u, it in enumerate(self.items)
                if M.masked_fraction(it.ev, keep, self.info.width, self.info.height) >= 0.5}
        if any(self.items[u].ev.reject and not self.items[u].checked for u in uids):
            self.chk_show_rej.setChecked(True)  # 除外された候補も見えるようにしてから選ぶ
            self._rebuild_table()
        self.table.clearSelection()
        sm = self.table.selectionModel()
        for row, u in enumerate(self.row_uids):
            if u in uids:
                sm.select(self.table.model().index(row, 0),
                          QItemSelectionModel.SelectionFlag.Select
                          | QItemSelectionModel.SelectionFlag.Rows)
        if not quiet:
            self.statusBar().showMessage(T("マスク内の候補: {0} 件を選びました").format(len(uids)), 8000)
        return len(uids)

    def _results_json(self) -> Path | None:
        """いま開いている検出結果の JSON(開いた JSON、無ければ出力フォルダの JSON)。無ければ None。"""
        for p in (getattr(self, "_json_path", None),
                  self._video_outdir() / f"{self.info.path.stem}_events.json" if self.info else None):
            if p is not None and Path(p).is_file():
                return Path(p)
        return None

    def _delete_selected(self) -> None:
        """選んだ候補(地上風景などの誤検出)を検出結果から取り除き、保存済みの JSON も直す。"""
        if self.info is None or self._export_worker is not None or self._detect_worker is not None:
            return
        targets = [self.items[u] for u in self._selected_uids()]
        if not targets:
            QMessageBox.information(self, APP_NAME, T("削除する候補を一覧で選んでください"
                                    "(⌘ / shift を押しながらクリックで複数選べます)"))
            return
        targets.sort(key=lambda it: it.ev.start_frame)
        lines = "\n".join(f"  {fmt_pos(it.ev.start_sec)}  "
                          + (T("番号 {0:03d}  ").format(it.ev.export_id) if it.ev.export_id else "")
                          + REJECT_LABELS.get(it.ev.reject, str(it.ev.reject))
                          for it in targets[:15])
        if len(targets) > 15:
            lines += T("\n  …ほか {0} 件").format(len(targets) - 15)
        js = self._results_json()
        msg = T("次の {0} 件を検出結果から削除します:\n{1}").format(len(targets), lines)
        if js is not None:
            msg += (T("\n\n保存済みの {0} からも削除します(直す前の JSON は同じフォルダの「上書き前」フォルダに残します)。").format(js.name))
        if QMessageBox.question(self, APP_NAME, msg) != QMessageBox.StandardButton.Yes:
            return
        self._stop_thumbs()
        self.items = [it for it in self.items if all(it is not t for t in targets)]
        self._rebuild_table()
        self._start_thumbs()
        self._update_enabled()
        if js is not None:
            put_aside([js])
            self.save_results(js)
            self.statusBar().showMessage(T("{0} 件を削除し、{1} を更新しました").format(len(targets), js.name), 8000)
        else:
            self.statusBar().showMessage(T("{0} 件を削除しました").format(len(targets)), 8000)
        ids = sorted({it.ev.export_id for it in targets if it.ev.export_id is not None})
        if ids:
            self._trash_old_files(ids, T("削除した候補の"))

    def _unmerge_selected(self) -> None:
        targets = [self.items[u] for u in self._selected_uids() if self.items[u].merged_from]
        if not targets:
            QMessageBox.information(self, APP_NAME, T("まとめた流星を選んでください(元に戻せるのは、"
                                    "アプリを閉じるまでにまとめたものだけです)"))
            return
        self._stop_thumbs()
        for t in targets:
            self.items = [it for it in self.items if it is not t] + list(t.merged_from)
            # まとめた後に書き出していれば、番号のファイルはまとめた流星の分になっている
            self._redo_ids |= {p.ev.export_id for p in t.merged_from if p.ev.export_id is not None}
        self.items.sort(key=lambda it: it.ev.start_frame)
        self._rebuild_table()
        self._start_thumbs()
        self._update_enabled()

    def _select_item(self, item: Item) -> None:
        for row, uid in enumerate(self.row_uids):
            if self.items[uid] is item:
                self.table.selectRow(row)
                return

    def _trash_old_files(self, ids: list[int],
                         reason: str = T("まとめたため使われなくなった")) -> None:
        """使われなくなった番号の書き出し済みファイルを(確認して)ゴミ箱へ移す。"""
        if self.info is None:
            return
        outdir = self._video_outdir()
        files = [f for i in ids for f in sorted(outdir.glob(f"{self.info.path.stem}_meteor{i:03d}*"))
                 if f.is_file()] if outdir and outdir.exists() else []
        if not files:
            return
        names = "\n".join(f"  {f.name}" for f in files[:12]) + ("\n  …" if len(files) > 12 else "")
        ans = QMessageBox.question(
            self, APP_NAME, T("{0}、前に書き出したファイルがあります:\n{1}\n\nゴミ箱に移動しますか?(残すと、全流星を結合した動画に入ってしまいます)").format(reason, names))
        if ans != QMessageBox.StandardButton.Yes:
            return
        failed = [f.name for f in files if not QFile.moveToTrash(str(f))]
        if failed:
            QMessageBox.warning(self, APP_NAME, T("ゴミ箱に移せなかったファイル:\n") + "\n".join(failed))

    def _current_uid(self) -> int | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return self.row_uids[rows[0].row()] if rows else None

    @Slot()
    def _selection_changed(self) -> None:
        uid = self._current_uid()
        if uid is None or self.info is None:
            return
        it = self.items[uid]
        self.view_still.set_image(self._preview_pixmap(it), T("プレビューを作成中…"))
        ev = it.ev
        a = max(0.0, ev.start_sec - self.sp_pre.value())
        b = ev.end_sec + self.sp_post.value()
        self._loop_range = (int(a * 1000), int(b * 1000))
        self.ed_ref_pos.setText(fmt_pos(ev.start_sec))
        if self.player is not None:
            self.player.setPosition(self._loop_range[0])
            if self.tabs.currentIndex() == 1:
                self.player.play()
                self.btn_play.setText(T("❚❚ 一時停止"))

    def _clear_preview(self) -> None:
        """右下のプレビュー(静止画・動画)を空にする。"""
        self.table.clearSelection()
        self.view_still.set_image(None, T("流星を選択するとプレビューを表示します"))
        self._loop_range = None
        if self.player is not None:
            self.player.pause()
        self.btn_play.setText(T("▶ 再生"))

    # ---------- 動画プレビュー
    def _toggle_play(self) -> None:
        if self.player is None:
            return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.btn_play.setText(T("▶ 再生"))
        else:
            self.player.play()
            self.btn_play.setText(T("❚❚ 一時停止"))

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
            self.lbl_clock.setText(T("補正後の録画開始: {0}").format(self.meta.format_time(0))
                                   + (T("<br>(カメラ {0:%H:%M:%S}, ずれ {1:+.2f} 秒)").format(self.meta.start, self.meta.clock_offset) if on else ""))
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
        self.lbl_ref_cam.setText(T("{0:%H:%M:%S}.{1:02d} (補正前)").format(cam, cam.microsecond // 10000))

    def _calc_offset(self) -> None:
        if self.meta is None:
            return
        try:
            pos = parse_pos(self.ed_ref_pos.text())
            if pos is None:
                raise ValueError(T("動画位置を入力してください"))
            saved = self.meta.clock_offset
            off = self.meta.set_offset_from_true_time(pos, self.ed_true.text())
            self.meta.clock_offset = saved
        except ValueError as e:
            QMessageBox.warning(self, APP_NAME, T("計算できません: {0}").format(e))
            return
        self.chk_clock.setChecked(True)
        self.sp_offset.setValue(off)
        self._clock_changed()

    # ---------- 書き出し
    def _choose_outdir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, T("出力フォルダ"),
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
            self.lbl_out_hint.setText(T("<span style='color:#e8a33d'>SDカードのカメラ用フォルダは"
                                      "出力先にできません</span>"))
        elif self.info is not None:
            self.lbl_out_hint.setText(T("この動画の出力先: {0}").format(self._video_outdir()))
        else:
            self.lbl_out_hint.setText(T("動画ごとに「撮影日_ファイル名」のフォルダを作ります"))

    def _open_outdir(self) -> None:
        d = self._video_outdir() if self.info else self._outbase()
        if d is not None and not d.exists():
            d = self._outbase()
        if d.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _check_outbase(self) -> Path | None:
        base = self._outbase()
        if is_camera_card_path(base):
            QMessageBox.warning(self, APP_NAME, T("SDカードのカメラ用フォルダ(PRIVATE / DCIM 等)には"
                                "書き出せません。\n出力フォルダを変更してください。"))
            return None
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, T("出力フォルダを作れません:\n{0}").format(e))
            return None
        return base

    def _has_output(self) -> bool:
        return any(c.isChecked() for c in (self.chk_clip, self.chk_still, self.chk_full_still,
                                         self.chk_combined))

    def _export_opts(self) -> dict:
        return {"clip": self.chk_clip.isChecked(), "still": self.chk_still.isChecked(),
                "full_still": self.chk_full_still.isChecked(),
                "fmt": FORMATS[self.cb_fmt.currentText()], "pre": self.sp_pre.value(),
                "post": self.sp_post.value(), "timestamp": self.chk_stamp.isChecked(),
                "combined": self.chk_combined.isChecked(), "still_sec": self.sp_still_sec.value(),
                "digest": self.chk_digest.isChecked(), "audio": not self.chk_mute.isChecked(),
                "digest_checked": self.chk_digest_sel.isChecked(),
                "digest_name": self.ed_digest_name.text(),
                "skip_existing": self.chk_skip_existing.isChecked(), "box": self._box_opts(),
                "train": ({"margin": self.sp_train_margin.value(),
                           "max_sec": self.sp_train_max.value()}
                          if self.chk_train.isChecked() else None)}

    def _detect_params(self) -> DetectParams:
        mask = self.mask_path if self.mask_path is not None and self.mask_path.is_file() else None
        p = DetectParams(scale=SCALES[self.cb_scale.currentText()], sigma=self.sp_sigma.value(),
                         min_line=self.sp_minline.value(), min_extent=self.sp_minext.value(),
                         mask=mask)
        if not self.chk_track.isChecked():
            p.track_min = 10 ** 9
            p.plane_rules = False
        return p

    def _selected_events(self) -> list[MeteorEvent]:
        """チェックされた流星のコピーを時刻順に返す。

        ファイル番号 (export_id) は一度決めたら変えない。一部だけ書き出し直しても、
        同じ流星は同じファイル名になり、ほかの流星のファイルを上書きしない。
        まだ番号の無い流星には、今ある最大の番号の次から時刻順に振る。
        """
        used = [it.ev.export_id for it in self.items if it.ev.export_id is not None]
        nxt = max(used, default=0) + 1
        out = []
        for it in sorted((it for it in self.items if it.checked), key=lambda it: it.ev.start_frame):
            if it.ev.export_id is None:
                it.ev.export_id = nxt
                nxt += 1
            out.append(MeteorEvent(**{**it.ev.__dict__, "id": it.ev.export_id}))
        return out

    def _existing_outputs(self, events: list[MeteorEvent], outdir: Path, opts: dict) -> list[Path]:
        """今回の書き出しで作り直すことになる、既にあるファイル。"""
        if not outdir.exists():
            return []
        fo = {"clip": bool(opts.get("clip")), "still": bool(opts.get("still")),
              "combined": bool(opts.get("combined")), "fmt": str(opts.get("fmt", "tif")),
              "full_still": bool(opts.get("full_still"))}
        redo = opts.get("redo_ids", ())
        files = [f for ev in events if ev.id not in redo
                 for f in event_files(outdir, self.info.path, ev.id, **fo)]
        if opts.get("digest_checked"):
            files.append(selected_digest_path(outdir, self.info.path,
                                              str(opts.get("digest_name", ""))))
        return [f for f in files if f.is_file()]

    def _confirm_overwrite(self, events: list[MeteorEvent], outdir: Path, opts: dict) -> bool:
        """既にあるファイルを作り直すときは確認する。opts は答えに合わせて書き換える。

        上書きする → 前のファイルはゴミ箱へ移してから作り直す。
        残す → 「作り直さない」と同じ。結合した動画の名前が既にあるなら、別の名前で作る。
        """
        if opts.get("skip_existing"):
            existing = []
        else:
            existing = self._existing_outputs(events, outdir, opts)
        sel = (selected_digest_path(outdir, self.info.path, str(opts.get("digest_name", "")))
               if opts.get("digest_checked") else None)
        if not existing and not (opts.get("skip_existing") and sel is not None and sel.is_file()):
            return True
        if existing:
            names = "\n".join(f"  {f.name}" for f in existing[:10])
            if len(existing) > 10:
                names += T("\n  …ほか {0} 個").format(len(existing) - 10)
            box = QMessageBox(self)
            box.setWindowTitle(APP_NAME)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText(T("出力フォルダに、同じ名前のファイルが {0} 個あります。").format(len(existing)))
            box.setInformativeText(
                T("{0}\n\n上書きする場合、前のファイルはゴミ箱へ移します(ゴミ箱が使えないドライブでは、出力フォルダの「上書き前」フォルダへ移します)。").format(names))
            b_over = box.addButton(T("上書きする"), QMessageBox.ButtonRole.DestructiveRole)
            b_keep = box.addButton(T("今あるファイルは残す"), QMessageBox.ButtonRole.AcceptRole)
            box.addButton(T("やめる"), QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(b_keep)
            box.exec()
            if box.clickedButton() is b_over:
                return True
            if box.clickedButton() is not b_keep:
                return False
            opts["skip_existing"] = True
        if sel is not None and sel.is_file():
            # 前に作った結合した動画は残し、新しい名前で作る
            base = str(opts.get("digest_name", "")).strip() or "selected"
            k = 2
            while selected_digest_path(outdir, self.info.path, f"{base}_{k}").exists():
                k += 1
            opts["digest_name"] = f"{base}_{k}"
            self.ed_digest_name.setText(opts["digest_name"])
            self._note_digest_rename = sel.name
        return True

    def start_export(self, confirm: bool = True) -> None:
        if self.info is None:
            return
        events = self._selected_events()
        if not events:
            if confirm:
                QMessageBox.information(self, APP_NAME, T("書き出す流星にチェックを入れてください"))
            return
        if not self._has_output():
            QMessageBox.information(self, APP_NAME, T("書き出す内容(動画・静止画・まとめた動画)を選んでください"))
            return
        if self._check_outbase() is None:
            return
        self._rebuild_table()  # 決まったファイル番号を一覧に出す
        outdir = self._video_outdir()
        opts = self._export_opts()
        opts["redo_ids"] = set(self._redo_ids)
        self._note_digest_rename = None
        if not self._confirm_overwrite(events, outdir, opts):
            return
        outdir.mkdir(parents=True, exist_ok=True)
        self._save_settings()
        self.save_results(outdir / f"{self.info.path.stem}_events.json")
        w = ExportWorker(self.info, events, outdir, opts, self.meta)
        self._export_events = events
        self._export_outdir = outdir
        w.progress.connect(self._export_progress)
        w.finished.connect(self._export_done)
        w.failed.connect(self._export_failed)
        w.cancelled.connect(self._export_cancelled)
        self._export_worker = w
        self._t_export = time.monotonic()
        self.lbl_export.setText(T("書き出し中…"))
        self._run(w, w.finished, w.failed, w.cancelled)
        self._update_enabled()

    @Slot(int, int, str)
    def _export_progress(self, i: int, n: int, text: str) -> None:
        self.pb_export.setMaximum(n)
        self.pb_export.setValue(i)
        self.lbl_export.setText(f"{i}/{n}  {text}")

    @Slot(object)
    def _export_done(self, files: list[Path]) -> None:
        if self._export_worker is not None and self._export_worker.redone:
            self._redo_ids -= self._export_worker.redone
            js = self._results_json()
            if js is not None:  # 作り直し済みになったことを JSON にも残す
                self.save_results(js)
        note = self._aside_note()
        self._export_worker = None
        self._sync_train_results()
        outdir = self._export_outdir
        self.lbl_export.setText(T("{0} ファイルを書き出しました ({1:.0f} 秒){2}<br>{3}").format(len(files), time.monotonic() - self._t_export, note, outdir))
        self._update_enabled()

    def _aside_note(self) -> str:
        """上書き前のファイルをどこへ移したか、結合した動画の名前を変えたか(一覧の下に出す文)。"""
        w = self._export_worker
        parts = []
        if w is not None and w.trashed:
            parts.append(T("上書き前の {0} ファイルはゴミ箱へ移しました").format(len(w.trashed)))
        if w is not None and w.kept:
            parts.append(T("上書き前の {0} ファイルは「上書き前」フォルダへ移しました").format(len(w.kept)))
        old = getattr(self, "_note_digest_rename", None)
        if old:
            parts.append(T("{0} は残し、別の名前で作りました").format(old))
        self._note_digest_rename = None
        return ("<br>" + T("。").join(parts)) if parts else ""

    @Slot(str)
    def _sync_train_results(self) -> None:
        """書き出しで測った流星痕の長さを一覧に反映し、検出結果(JSON)に保存し直す。"""
        measured = {e.start_frame: e.train_sec for e in getattr(self, "_export_events", [])
                    if e.train_sec is not None}
        if not measured:
            return
        for it in self.items:
            if it.ev.start_frame in measured:
                it.ev.train_sec = measured[it.ev.start_frame]
        self._rebuild_table()
        if self.info is not None and getattr(self, "_export_outdir", None) is not None:
            self.save_results(self._export_outdir / f"{self.info.path.stem}_events.json")

    def cancel_export(self) -> None:
        if self._export_worker is not None:
            self._export_worker.cancel()
            self.lbl_export.setText(T("中止しています…"))

    @Slot(object)
    def _export_cancelled(self, files: list[Path]) -> None:
        if self._export_worker is not None:
            self._redo_ids -= self._export_worker.redone
        note = self._aside_note()
        if note:
            QMessageBox.information(self, APP_NAME, T("書き出しを中止しました。") + note.replace("<br>", "\n"))
        self._export_worker = None
        self._sync_train_results()
        self.lbl_export.setText(T("中止しました ({0} ファイルは書き出し済み)。<br>続きは「書き出し済みのファイルは作り直さない」をオンにしてもう一度書き出してください").format(len(files)))
        self._update_enabled()

    @Slot(str)
    def _export_failed(self, msg: str) -> None:
        note = self._aside_note().replace("<br>", "\n")
        self._export_worker = None
        self.lbl_export.setText(T("エラー"))
        QMessageBox.warning(self, APP_NAME, T("書き出しに失敗しました:\n{0}{1}").format(msg, note))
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
            self, T("一括処理する動画"), start,
            T("動画 (*.mp4 *.MP4 *.mov *.MOV *.mts *.MTS *.avi *.mxf *.MXF);;すべて (*)"))
        self._batch_add([Path(f) for f in files])

    def _batch_add_folder(self) -> None:
        start = str(self.settings.value("last_dir", str(Path.home())))
        d = QFileDialog.getExistingDirectory(self, T("動画が入ったフォルダ (SDカードなど)"), start)
        if d:
            n0 = self.list_batch.count()
            self._batch_add([Path(d)])
            if self.list_batch.count() == n0:
                QMessageBox.information(self, APP_NAME, T("そのフォルダに動画が見つかりませんでした"))

    # ---------- 動画結合
    def _build_join_tab(self) -> QWidget:
        g = QWidget()
        v = QVBoxLayout(g)
        note = QLabel(T("好きな動画を並べた順に1本に結合します。別の動画・別の夜の流星も混ぜられます。"
                      "Finder から動画をドロップして追加、ドラッグで並べ替えできます。"
                      "このアプリで書き出した動画どうしならすぐに結合できます"
                      "(大きさや音声の有無が違う動画が混ざるときは、そろえて変換するので時間がかかります)。"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#aaa;")
        v.addWidget(note)
        self.list_join = JoinList()
        self.list_join.files_dropped.connect(self._join_add)
        self.list_join.model().rowsInserted.connect(lambda *_: self._update_enabled())
        self.list_join.model().rowsRemoved.connect(lambda *_: self._update_enabled())
        v.addWidget(self.list_join, 1)
        h = QHBoxLayout()
        b = QPushButton(T("動画を追加…"))
        b.clicked.connect(self._join_add_dialog)
        h.addWidget(b)
        self.btn_join_checked = QPushButton(T("チェックした流星を追加"))
        self.btn_join_checked.setToolTip(T("検出結果でチェックした流星の、書き出し済みの動画を追加します"
                                         "(「静止画 → 動画」がオンならそちらの動画)"))
        self.btn_join_checked.clicked.connect(self._join_add_checked)
        h.addWidget(self.btn_join_checked)
        for text, slot in [(T("上へ"), lambda: self._join_move(-1)), (T("下へ"), lambda: self._join_move(1)),
                           (T("外す"), self._join_remove), (T("撮影時刻順に並べる"), self._join_sort),
                           (T("クリア"), lambda: (self.list_join.clear(), self._update_enabled()))]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            h.addWidget(b)
        v.addLayout(h)
        h = QHBoxLayout()
        h.addWidget(QLabel(T("保存先")))
        self.ed_join_out = QLineEdit(str(self.settings.value("join_out", "")))
        self.ed_join_out.setPlaceholderText(T("例 /Volumes/…/ふたご座流星群_明るい流星.mp4"))
        h.addWidget(self.ed_join_out, 1)
        b = QPushButton(T("参照…"))
        b.clicked.connect(self._join_choose_out)
        h.addWidget(b)
        v.addLayout(h)
        self.chk_join_mute = QCheckBox(T("音声を削除"))
        self.chk_join_mute.setToolTip(T("結合した動画に音声を入れません(風の音などを消したいとき)"))
        self.chk_join_mute.setChecked(self.settings.value("join_mute", "false") == "true")
        self.chk_join_mute.toggled.connect(
            lambda on: self.settings.setValue("join_mute", "true" if on else "false"))
        v.addWidget(self.chk_join_mute)
        h = QHBoxLayout()
        self.btn_join = QPushButton(T("結合"))
        self.btn_join.clicked.connect(self.start_join)
        self.btn_join_cancel = QPushButton(T("中止"))
        self.btn_join_cancel.clicked.connect(lambda: self._join_worker and self._join_worker.cancel())
        h.addWidget(self.btn_join, 3)
        h.addWidget(self.btn_join_cancel, 1)
        v.addLayout(h)
        self.pb_join = QProgressBar()
        self.lbl_join = QLabel("")
        self.lbl_join.setWordWrap(True)
        v.addWidget(self.pb_join)
        v.addWidget(self.lbl_join)
        return g

    def _join_add(self, files: list[Path]) -> None:
        from .join import clip_time

        have = set(self.list_join.paths())
        for f in files:
            f = Path(f)
            if f in have or not f.is_file():
                continue
            have.add(f)
            t = clip_time(f)
            when = f"   {t.strftime('%Y-%m-%d %H:%M:%S.%f')[:-4]}" if t else ""
            it = QListWidgetItem(f"{f.name}{when}   ({f.parent.name})")
            it.setData(Qt.ItemDataRole.UserRole, str(f))
            it.setToolTip(str(f))
            self.list_join.addItem(it)
        if files:
            self.settings.setValue("join_dir", str(Path(files[-1]).parent))
        self._update_enabled()

    def _join_add_dialog(self) -> None:
        start = str(self.settings.value("join_dir", "")
                    or (self._video_outdir() if self.info else self._outbase()))
        paths, _ = QFileDialog.getOpenFileNames(self, T("結合する動画を選ぶ"), start,
                                                T("動画 (*.mp4 *.MP4 *.mov *.MOV *.m4v)"))
        self._join_add([Path(p) for p in paths])

    def _checked_clips(self, combined: bool) -> tuple[list[Path], list[int | None]]:
        """検出結果でチェックした流星の、書き出し済みの動画(時刻順)と、まだ無い番号。"""
        from .extract import event_files

        outdir = self._video_outdir()
        files, missing = [], []
        for it in sorted((it for it in self.items if it.checked), key=lambda it: it.ev.start_frame):
            n = it.ev.export_id
            cands = [] if n is None else (
                ([f for f in event_files(outdir, self.info.path, n, clip=False, still=False,
                                         combined=True)] if combined else [])
                + event_files(outdir, self.info.path, n, clip=True, still=False))
            f = next((c for c in cands if c.is_file()), None)
            if f is None:
                missing.append(n)
            else:
                files.append(f)
        return files, missing

    def _join_add_checked(self) -> None:
        if self.info is None:
            return
        files, missing = self._checked_clips(self.chk_combined.isChecked())
        self._join_add(files)
        if missing:
            QMessageBox.information(
                self, APP_NAME, T("まだ書き出していない流星が {0} 件あります。先に「チェックした流星を書き出す」で書き出してから追加してください。").format(len(missing)))

    def _join_move(self, d: int) -> None:
        lw = self.list_join
        rows = sorted({lw.row(i) for i in lw.selectedItems()}, reverse=d > 0)
        if not rows or (d < 0 and rows[0] == 0) or (d > 0 and rows[0] == lw.count() - 1):
            return
        for r in rows:
            it = lw.takeItem(r)
            lw.insertItem(r + d, it)
            it.setSelected(True)

    def _join_remove(self) -> None:
        for it in self.list_join.selectedItems():
            self.list_join.takeItem(self.list_join.row(it))
        self._update_enabled()

    def _join_sort(self) -> None:
        from .join import sort_by_time

        paths = self.list_join.paths()
        self.list_join.clear()
        self._join_add(sort_by_time(paths))

    def _join_choose_out(self) -> None:
        start = self.ed_join_out.text() or str(
            (self._video_outdir() if self.info else self._outbase()) / T("結合した動画.mp4"))
        p, _ = QFileDialog.getSaveFileName(self, T("結合した動画の保存先"), start, "MP4 (*.mp4)")
        if p:
            self.ed_join_out.setText(p if p.lower().endswith(".mp4") else p + ".mp4")

    def start_join(self) -> None:
        files = self.list_join.paths()
        if len(files) < 2:
            return
        text = self.ed_join_out.text().strip()
        if not text:
            self._join_choose_out()
            text = self.ed_join_out.text().strip()
            if not text:
                return
        out = Path(text).expanduser()
        if out.suffix.lower() != ".mp4":
            out = out.with_suffix(".mp4")
        if is_camera_card_path(out.parent):
            QMessageBox.warning(self, APP_NAME, T("SDカードのカメラ用フォルダには保存できません"))
            return
        if out in files:
            QMessageBox.warning(self, APP_NAME, T("結合する動画と同じファイルには保存できません"))
            return
        aside = ""
        if out.exists():
            r = QMessageBox.question(
                self, APP_NAME, T("{0} は既にあります。上書きしますか?\n前のファイルはゴミ箱へ移します(ゴミ箱が使えないドライブでは同じフォルダの「上書き前」フォルダへ移します)。").format(out.name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if r != QMessageBox.StandardButton.Yes:
                return
            if QFile.moveToTrash(str(out)):
                aside = T("前のファイルはゴミ箱へ移しました。")
            else:
                aside = T("前のファイルは {0} に移しました。").format(put_aside([out])[0])
        out.parent.mkdir(parents=True, exist_ok=True)
        self.settings.setValue("join_out", str(out))
        w = JoinWorker(files, out, audio=not self.chk_join_mute.isChecked())
        w.progress.connect(self._join_progress)
        # 別スレッドの合図は、この画面のメソッドで受ける(ラムダで受けると別スレッドのまま画面を
        # 触ってしまい、アプリが落ちる)
        self._join_aside, self._join_n = aside, len(files)
        w.finished.connect(self._join_done)
        w.failed.connect(self._join_failed)
        w.cancelled.connect(self._join_cancelled)
        self._join_worker = w
        self.pb_join.setRange(0, 0)
        self.lbl_join.setText(T("準備しています…"))
        self._run(w, w.finished, w.failed, w.cancelled)
        self._update_enabled()

    @Slot(int, int, str)
    def _join_progress(self, i: int, n: int, msg: str) -> None:
        self.pb_join.setRange(0, n)
        self.pb_join.setValue(i)
        self.lbl_join.setText(msg)

    @Slot(object, bool)
    def _join_done(self, path: Path, reencoded: bool) -> None:
        self._join_end(T("{0} 本を結合しました").format(self._join_n)
                       + (T(" (形式が違う動画があったため、そろえて変換しました)") if reencoded else "")
                       + T("。") + f"{self._join_aside}<br>{path}", ok=True)

    @Slot(str)
    def _join_failed(self, msg: str) -> None:
        self._join_end(T("エラー") + (T("。") + self._join_aside if self._join_aside else ""))
        QMessageBox.warning(self, APP_NAME, T("結合できませんでした:\n{0}").format(msg))

    @Slot()
    def _join_cancelled(self) -> None:
        self._join_end(T("中止しました。") + self._join_aside)

    def _join_end(self, text: str, ok: bool = False) -> None:
        self._join_worker = None
        self.pb_join.setRange(0, 1)
        self.pb_join.setValue(1 if ok else 0)
        self.lbl_join.setText(text)
        self._update_enabled()

    # ---------- 動画フレーム合成
    def _build_stack_tab(self) -> QWidget:
        g = QWidget()
        v = QVBoxLayout(g)
        note = QLabel(T("選んだ動画の全フレーム(範囲を指定すればその部分)を合成して、静止画を作ります。"
                      "比較明は流星や流星痕を写し込み、平均・中央値はノイズの少ない星空(背景)になります。"
                      "動画ごとに1枚、または全部の動画を1枚にできます。Finder から動画をドロップして追加できます。"
                      "撮影時刻を入れて書き出した動画では、時刻の文字も重なって写ります"
                      "(時刻なしで書き出した動画を使うときれいです)。"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#aaa;")
        v.addWidget(note)
        self.list_stack = JoinList()
        self.list_stack.files_dropped.connect(self._stack_add)
        self.list_stack.model().rowsInserted.connect(lambda *_: self._update_enabled())
        self.list_stack.model().rowsRemoved.connect(lambda *_: self._update_enabled())
        v.addWidget(self.list_stack, 1)
        h = QHBoxLayout()
        b = QPushButton(T("動画を追加…"))
        b.clicked.connect(self._stack_add_dialog)
        h.addWidget(b)
        self.btn_stack_checked = QPushButton(T("チェックした流星を追加"))
        self.btn_stack_checked.setToolTip(T("検出結果でチェックした流星の、書き出し済みの動画クリップを追加します"))
        self.btn_stack_checked.clicked.connect(self._stack_add_checked)
        h.addWidget(self.btn_stack_checked)
        for text, slot in [(T("外す"), self._stack_remove),
                           (T("クリア"), lambda: (self.list_stack.clear(), self._update_enabled()))]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)
        f = QFormLayout()
        hr = QHBoxLayout()
        self.ed_stack_start = QLineEdit()
        self.ed_stack_start.setPlaceholderText(T("先頭から (例 0:05)"))
        self.ed_stack_end = QLineEdit()
        self.ed_stack_end.setPlaceholderText(T("最後まで (例 0:20)"))
        hr.addWidget(self.ed_stack_start)
        hr.addWidget(QLabel("〜"))
        hr.addWidget(self.ed_stack_end)
        f.addRow(T("範囲 (各動画の)"), hr)
        self.cb_stack_method = QComboBox()
        for code, label in [("max", T("比較明 (明るいところを残す)")), ("mean", T("平均")),
                            ("median", T("中央値"))]:
            self.cb_stack_method.addItem(label, code)
        self.cb_stack_method.setToolTip(
            T("平均・中央値はノイズが減りますが、流星のような一瞬の光は消えます。"
              "中央値は多いときは等間隔に選んだ 100 フレームで計算します"))
        i = self.cb_stack_method.findData(str(self.settings.value("stack_method", "max")))
        self.cb_stack_method.setCurrentIndex(max(0, i))
        self.cb_stack_method.currentIndexChanged.connect(
            lambda _: self.settings.setValue("stack_method", self.cb_stack_method.currentData()))
        f.addRow(T("合成方法"), self.cb_stack_method)
        self.cb_stack_mode = QComboBox()
        self.cb_stack_mode.addItems([T("動画ごとに1枚"), T("全部の動画を1枚に")])
        self.cb_stack_mode.setToolTip(T("「全部の動画を1枚に」は、画面の大きさがそろった動画どうしで使えます"))
        self.cb_stack_mode.setCurrentIndex(int(self.settings.value("stack_together", 0) or 0))
        self.cb_stack_mode.currentIndexChanged.connect(
            lambda i: self.settings.setValue("stack_together", i))
        f.addRow(T("まとめ方"), self.cb_stack_mode)
        self.cb_stack_fmt = QComboBox()
        self.cb_stack_fmt.addItems(FORMATS)
        self.cb_stack_fmt.setCurrentText(str(self.settings.value("stack_fmt", next(iter(FORMATS)))))
        self.cb_stack_fmt.currentTextChanged.connect(lambda t: self.settings.setValue("stack_fmt", t))
        f.addRow(T("形式"), self.cb_stack_fmt)
        hr = QHBoxLayout()
        self.ed_stack_out = QLineEdit(str(self.settings.value("stack_out", "")))
        self.ed_stack_out.setPlaceholderText(T("空欄なら1本目の動画と同じフォルダ"))
        hr.addWidget(self.ed_stack_out, 1)
        b = QPushButton(T("参照…"))
        b.clicked.connect(self._stack_choose_out)
        hr.addWidget(b)
        f.addRow(T("保存先フォルダ"), hr)
        v.addLayout(f)
        h = QHBoxLayout()
        self.btn_stack = QPushButton(T("合成"))
        self.btn_stack.clicked.connect(self.start_stack)
        self.btn_stack_cancel = QPushButton(T("中止"))
        self.btn_stack_cancel.clicked.connect(
            lambda: self._stack_worker and self._stack_worker.cancel())
        h.addWidget(self.btn_stack, 3)
        h.addWidget(self.btn_stack_cancel, 1)
        v.addLayout(h)
        self.pb_stack = QProgressBar()
        self.lbl_stack = QLabel("")
        self.lbl_stack.setWordWrap(True)
        self.lbl_stack.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.pb_stack)
        v.addWidget(self.lbl_stack)
        return g

    def _stack_add(self, files: list[Path]) -> None:
        self._list_add(self.list_stack, files)

    def _stack_add_dialog(self) -> None:
        self._stack_add(self._pick_videos(T("合成する動画を選ぶ")))

    def _stack_add_checked(self) -> None:
        self._add_checked_to(self.list_stack)

    def _stack_remove(self) -> None:
        self._list_remove(self.list_stack)

    def _stack_choose_out(self) -> None:
        self._choose_dir_into(self.ed_stack_out)

    def start_stack(self) -> None:
        files = self.list_stack.paths()
        if not files:
            return
        try:
            t0 = parse_pos(self.ed_stack_start.text())
            t1 = parse_pos(self.ed_stack_end.text())
        except ValueError:
            QMessageBox.warning(self, APP_NAME, T("範囲は 0:05 や 12.5 のように入れてください"))
            return
        if t0 is not None and t1 is not None and t1 <= t0:
            QMessageBox.warning(self, APP_NAME, T("範囲の終わりは始めより後にしてください"))
            return
        text = self.ed_stack_out.text().strip()
        outdir = Path(text).expanduser() if text else files[0].parent
        if not self._check_out_dir(outdir):
            return
        self.settings.setValue("stack_out", text)
        from .still import stack_videos

        w = TaskWorker(stack_videos, files=files, outdir=outdir,
                       fmt=FORMATS[self.cb_stack_fmt.currentText()],
                       together=self.cb_stack_mode.currentIndex() == 1, start_sec=t0, end_sec=t1,
                       mode=self.cb_stack_method.currentData())
        w.progress.connect(self._stack_progress)
        w.finished.connect(self._stack_done)
        w.failed.connect(self._stack_failed)
        w.cancelled.connect(self._stack_cancelled)
        self._stack_worker = w
        self.pb_stack.setRange(0, 0)
        self.lbl_stack.setText(T("準備しています…"))
        self._run(w, w.finished, w.failed, w.cancelled)
        self._update_enabled()

    @Slot(int, int, str)
    def _stack_progress(self, i: int, n: int, msg: str) -> None:
        self.pb_stack.setRange(0, max(1, n))
        self.pb_stack.setValue(i)
        self.lbl_stack.setText(msg)

    @Slot(object)
    def _stack_done(self, files: list[Path]) -> None:
        self._stack_end(T("{0} 枚の静止画を保存しました:").format(len(files)) + "\n"
                        + "\n".join(str(f) for f in files), ok=True)

    @Slot(str)
    def _stack_failed(self, msg: str) -> None:
        self._stack_end(T("エラー"))
        QMessageBox.warning(self, APP_NAME, T("合成できませんでした:\n{0}").format(msg))

    @Slot()
    def _stack_cancelled(self) -> None:
        self._stack_end(T("中止しました。"))

    def _stack_end(self, text: str, ok: bool = False) -> None:
        self._stack_worker = None
        self.pb_stack.setRange(0, 1)
        self.pb_stack.setValue(1 if ok else 0)
        self.lbl_stack.setText(text)
        self._update_enabled()

    # ---------- フレーム静止画抽出
    def _build_frames_tab(self) -> QWidget:
        g = QWidget()
        v = QVBoxLayout(g)
        note = QLabel(T("選んだ動画のフレームを、そのまま1枚ずつ静止画として保存します。"
                      "一定の間隔で(1 フレームごとなら全フレーム)、または時刻を指定して取り出せます。"
                      "Finder から動画をドロップして追加できます。"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#aaa;")
        v.addWidget(note)
        self.list_frames = JoinList()
        self.list_frames.files_dropped.connect(self._frames_add)
        self.list_frames.model().rowsInserted.connect(lambda *_: self._update_enabled())
        self.list_frames.model().rowsRemoved.connect(lambda *_: self._update_enabled())
        v.addWidget(self.list_frames, 1)
        h = QHBoxLayout()
        b = QPushButton(T("動画を追加…"))
        b.clicked.connect(self._frames_add_dialog)
        h.addWidget(b)
        self.btn_frames_checked = QPushButton(T("チェックした流星を追加"))
        self.btn_frames_checked.setToolTip(T("検出結果でチェックした流星の、書き出し済みの動画クリップを追加します"))
        self.btn_frames_checked.clicked.connect(self._frames_add_checked)
        h.addWidget(self.btn_frames_checked)
        for text, slot in [(T("外す"), lambda: self._list_remove(self.list_frames)),
                           (T("クリア"), lambda: (self.list_frames.clear(), self._update_enabled()))]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)
        f = QFormLayout()
        self.cb_frames_how = QComboBox()
        self.cb_frames_how.addItems([T("一定の間隔で"), T("時刻を指定")])
        self.cb_frames_how.setCurrentIndex(int(self.settings.value("frames_how", 0) or 0))
        self.cb_frames_how.currentIndexChanged.connect(
            lambda i: (self.settings.setValue("frames_how", i), self._update_enabled()))
        f.addRow(T("取り出し方"), self.cb_frames_how)
        hr = QHBoxLayout()
        self.ed_frames_start = QLineEdit()
        self.ed_frames_start.setPlaceholderText(T("先頭から (例 0:05)"))
        self.ed_frames_end = QLineEdit()
        self.ed_frames_end.setPlaceholderText(T("最後まで (例 0:20)"))
        hr.addWidget(self.ed_frames_start)
        hr.addWidget(QLabel("〜"))
        hr.addWidget(self.ed_frames_end)
        f.addRow(T("範囲 (各動画の)"), hr)
        self.sp_frames_every = QSpinBox()
        self.sp_frames_every.setRange(1, 1_000_000)
        self.sp_frames_every.setValue(int(self.settings.value("frames_every", 1) or 1))
        self.sp_frames_every.setSuffix(T(" フレームごと"))
        self.sp_frames_every.setToolTip(T("1 なら範囲内の全フレーム。24p の動画で 24 なら約1秒ごと"))
        self.sp_frames_every.valueChanged.connect(lambda n: self.settings.setValue("frames_every", n))
        f.addRow(T("間隔"), self.sp_frames_every)
        self.ed_frames_times = QLineEdit(str(self.settings.value("frames_times", "")))
        self.ed_frames_times.setPlaceholderText(T("例 0:05, 0:07.5, 1:02:03 (各動画の先頭からの時刻)"))
        f.addRow(T("時刻"), self.ed_frames_times)
        self.cb_frames_fmt = QComboBox()
        self.cb_frames_fmt.addItems(FORMATS)
        self.cb_frames_fmt.setCurrentText(str(self.settings.value("frames_fmt", next(iter(FORMATS)))))
        self.cb_frames_fmt.currentTextChanged.connect(lambda t: self.settings.setValue("frames_fmt", t))
        f.addRow(T("形式"), self.cb_frames_fmt)
        hr = QHBoxLayout()
        self.ed_frames_out = QLineEdit(str(self.settings.value("frames_out", "")))
        self.ed_frames_out.setPlaceholderText(T("空欄なら動画と同じフォルダの「<動画名>_frames」"))
        hr.addWidget(self.ed_frames_out, 1)
        b = QPushButton(T("参照…"))
        b.clicked.connect(lambda: self._choose_dir_into(self.ed_frames_out))
        hr.addWidget(b)
        f.addRow(T("保存先フォルダ"), hr)
        v.addLayout(f)
        h = QHBoxLayout()
        self.btn_frames = QPushButton(T("取り出す"))
        self.btn_frames.clicked.connect(self.start_frames)
        self.btn_frames_cancel = QPushButton(T("中止"))
        self.btn_frames_cancel.clicked.connect(
            lambda: self._frames_worker and self._frames_worker.cancel())
        h.addWidget(self.btn_frames, 3)
        h.addWidget(self.btn_frames_cancel, 1)
        v.addLayout(h)
        self.pb_frames = QProgressBar()
        self.lbl_frames = QLabel("")
        self.lbl_frames.setWordWrap(True)
        self.lbl_frames.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.pb_frames)
        v.addWidget(self.lbl_frames)
        return g

    def _list_add(self, lst: JoinList, files: list[Path]) -> None:
        have = set(lst.paths())
        for f in files:
            f = Path(f)
            if f in have or not f.is_file():
                continue
            have.add(f)
            it = QListWidgetItem(f"{f.name}   ({f.parent.name})")
            it.setData(Qt.ItemDataRole.UserRole, str(f))
            it.setToolTip(str(f))
            lst.addItem(it)
        if files:
            self.settings.setValue("stack_dir", str(Path(files[-1]).parent))
        self._update_enabled()

    def _list_remove(self, lst: JoinList) -> None:
        for it in lst.selectedItems():
            lst.takeItem(lst.row(it))
        self._update_enabled()

    def _pick_videos(self, title: str) -> list[Path]:
        start = str(self.settings.value("stack_dir", "")
                    or (self._video_outdir() if self.info else self._outbase()))
        paths, _ = QFileDialog.getOpenFileNames(
            self, title, start, T("動画 (*.mp4 *.MP4 *.mov *.MOV *.m4v *.mts *.MTS *.avi)"))
        return [Path(p) for p in paths]

    def _add_checked_to(self, lst: JoinList) -> None:
        if self.info is None:
            return
        files, missing = self._checked_clips(combined=False)
        self._list_add(lst, files)
        if missing:
            QMessageBox.information(
                self, APP_NAME, T("まだ書き出していない流星が {0} 件あります。先に「チェックした流星を書き出す」で書き出してから追加してください。").format(len(missing)))

    def _choose_dir_into(self, ed: QLineEdit) -> None:
        start = ed.text() or str(self.settings.value("stack_dir", "") or self._outbase())
        d = QFileDialog.getExistingDirectory(self, T("静止画の保存先フォルダ"), start)
        if d:
            ed.setText(d)

    def _check_out_dir(self, outdir: Path) -> bool:
        """保存先に使えるか確かめ、だめならメッセージを出して False。"""
        if is_camera_card_path(outdir):
            QMessageBox.warning(self, APP_NAME, T("SDカードのカメラ用フォルダには保存できません。保存先フォルダを指定してください"))
            return False
        probe_dir = outdir
        while not probe_dir.exists() and probe_dir.parent != probe_dir:
            probe_dir = probe_dir.parent
        if not os.access(probe_dir, os.W_OK):
            QMessageBox.warning(self, APP_NAME, T("このフォルダには保存できません。保存先フォルダを指定してください:\n{0}").format(outdir))
            return False
        return True

    def _frames_add(self, files: list[Path]) -> None:
        self._list_add(self.list_frames, files)

    def _frames_add_dialog(self) -> None:
        self._frames_add(self._pick_videos(T("静止画を取り出す動画を選ぶ")))

    def _frames_add_checked(self) -> None:
        self._add_checked_to(self.list_frames)

    def start_frames(self) -> None:
        from .still import extract_frames, parse_times

        files = self.list_frames.paths()
        if not files:
            return
        times = None
        t0 = t1 = None
        every = self.sp_frames_every.value()
        if self.cb_frames_how.currentIndex() == 1:
            try:
                times = parse_times(self.ed_frames_times.text())
            except ValueError:
                times = []
            if not times:
                QMessageBox.warning(self, APP_NAME, T("時刻は 0:05, 0:07.5 のように入れてください"))
                return
            self.settings.setValue("frames_times", self.ed_frames_times.text())
        else:
            try:
                t0 = parse_pos(self.ed_frames_start.text())
                t1 = parse_pos(self.ed_frames_end.text())
            except ValueError:
                QMessageBox.warning(self, APP_NAME, T("範囲は 0:05 や 12.5 のように入れてください"))
                return
            if t0 is not None and t1 is not None and t1 <= t0:
                QMessageBox.warning(self, APP_NAME, T("範囲の終わりは始めより後にしてください"))
                return
            from .video import probe

            try:
                n = 0
                for p in files:
                    info = probe(p)
                    a = round((t0 or 0) * info.fps)
                    b = info.frame_count if t1 is None else min(info.frame_count, round(t1 * info.fps))
                    n += max(0, (b - a + every - 1) // every)
            except Exception:  # noqa: BLE001
                n = 0
            if n > 500 and QMessageBox.question(
                    self, APP_NAME, T("{0} 枚の静止画を作ります。続けますか?").format(n)) \
                    != QMessageBox.StandardButton.Yes:
                return
        text = self.ed_frames_out.text().strip()
        outdir = Path(text).expanduser() if text else None
        for d in ([outdir] if outdir else [p.parent for p in files]):
            if not self._check_out_dir(d):
                return
        self.settings.setValue("frames_out", text)
        w = TaskWorker(extract_frames, files=files, outdir=outdir,
                       fmt=FORMATS[self.cb_frames_fmt.currentText()],
                       start_sec=t0, end_sec=t1, every=every, times=times)
        w.progress.connect(self._frames_progress)
        w.finished.connect(self._frames_done)
        w.failed.connect(self._frames_failed)
        w.cancelled.connect(self._frames_cancelled)
        self._frames_worker = w
        self.pb_frames.setRange(0, 0)
        self.lbl_frames.setText(T("準備しています…"))
        self._run(w, w.finished, w.failed, w.cancelled)
        self._update_enabled()

    @Slot(int, int, str)
    def _frames_progress(self, i: int, n: int, msg: str) -> None:
        self.pb_frames.setRange(0, max(1, n))
        self.pb_frames.setValue(i)
        self.lbl_frames.setText(msg)

    @Slot(object)
    def _frames_done(self, files: list[Path]) -> None:
        folders = sorted({str(f.parent) for f in files})
        self._frames_end(T("{0} 枚の静止画を保存しました:").format(len(files)) + "\n"
                         + "\n".join(folders), ok=True)

    @Slot(str)
    def _frames_failed(self, msg: str) -> None:
        self._frames_end(T("エラー"))
        QMessageBox.warning(self, APP_NAME, T("静止画を取り出せませんでした:\n{0}").format(msg))

    @Slot()
    def _frames_cancelled(self) -> None:
        self._frames_end(T("中止しました。(それまでに保存した静止画は残っています)"))

    def _frames_end(self, text: str, ok: bool = False) -> None:
        self._frames_worker = None
        self.pb_frames.setRange(0, 1)
        self.pb_frames.setValue(1 if ok else 0)
        self.lbl_frames.setText(text)
        self._update_enabled()

    def start_batch(self) -> None:
        videos = self._batch_paths()
        if not videos:
            return
        if not self._has_output():
            QMessageBox.information(self, APP_NAME, T("書き出す内容(動画・静止画・まとめた動画)を選んでください"))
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
        w.count.connect(self._batch_count)
        w.log.connect(self.log_batch.appendPlainText)
        w.finished.connect(self._batch_done)
        self._batch_worker = w
        self.log_batch.clear()
        self.log_batch.appendPlainText(T("{0} 本を処理します → {1}").format(len(videos), base)
                                       + (T("  (時計補正 {0:+.2f} 秒)").format(offset) if offset else ""))
        self.pb_batch_files.setMaximum(len(videos))
        self.pb_batch_files.setValue(0)
        self._t_start = time.monotonic()
        self._run(w, w.finished)
        self._update_enabled()

    def cancel_batch(self) -> None:
        if self._batch_worker is not None:
            self._batch_worker.cancel()
            self.lbl_batch.setText(T("中止しています…"))

    @Slot(int, int, str)
    def _batch_file_started(self, i: int, n: int, name: str) -> None:
        self.pb_batch_files.setValue(i)
        self.lbl_batch.setText(T("{0}/{1}  {2} を検出中…").format(i + 1, n, name))
        self._t_file = time.monotonic()
        self.pb_batch.setValue(0)
        self.pb_batch.setFormat("%p%")

    @Slot(int)
    def _batch_count(self, n: int) -> None:
        self.pb_batch.setFormat(T("%p%   流星 {0} 件").format(n))

    @Slot(int, int)
    def _batch_progress(self, done: int, total: int) -> None:
        self.pb_batch.setMaximum(max(total, 1))
        self.pb_batch.setValue(done)
        if done >= total:
            self.lbl_batch.setText(self.lbl_batch.text().replace(T("検出中"), T("書き出し中")))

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
        head = T("完了") if len(results) == total else T("中止 ({0}/{1} 本まで)").format(len(results), total)
        self.lbl_batch.setText(T("{0}: 処理 {1} 本 / 流星 {2} 件 / {3} ファイル").format(head, len(done), n_m, n_f)
                               + (T(" / スキップ {0} 本").format(n_skip) if n_skip else "")
                               + (T(" / エラー {0} 本").format(n_err) if n_err else "")
                               + f" ({fmt_pos(el)[:-3]})")
        self.log_batch.appendPlainText(self.lbl_batch.text())
        self._update_enabled()

    # ---------- 検出結果の保存・読込
    def save_results(self, path: Path) -> None:
        if self.info is None:
            return
        self._json_path = path
        chosen = [it.ev for it in self.items if it.checked]
        others = [it.ev for it in self.items if not it.checked]
        save_events(chosen, path, str(self.info.path), others,
                    clip_start=self.meta.time_at(0) if self.meta else None,
                    clock_offset=self.meta.clock_offset if self.meta else 0.0,
                    extra={"redo_ids": sorted(self._redo_ids)} if self._redo_ids else None)

    def save_results_dialog(self) -> None:
        if self.info is None or not self.items:
            return
        default = Path(self.ed_out.text() or self.info.path.parent) / \
            f"{self.info.path.stem}_events.json"
        path, _ = QFileDialog.getSaveFileName(self, T("検出結果を保存"), str(default), "JSON (*.json)")
        if path:
            self.save_results(Path(path))
            self.statusBar().showMessage(T("保存しました: {0}").format(path))

    def open_results_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, T("検出結果を開く"),
                                              str(self.settings.value("last_dir", Path.home())),
                                              "JSON (*.json)")
        if path:
            self.open_results(Path(path))

    def open_results(self, path: Path) -> None:
        try:
            raw = load_json(path)
            video_str, chosen = load_events(path)
            others = [MeteorEvent(**fresh_train(raw, {k: v for k, v in d.items()
                                                      if k not in ("start_sec", "end_sec",
                                                                   "start_time")}))
                      for d in raw.get("rejected", [])]
            for ev in others:
                ev.bbox = tuple(ev.bbox)
                ev.hits = [LineHit(**h) if isinstance(h, dict) else h for h in ev.hits]
        except (OSError, ValueError, KeyError, TypeError) as e:
            QMessageBox.warning(self, APP_NAME, T("読み込めません:\n{0}").format(e))
            return
        video = Path(video_str)
        if not video.exists():
            alt = path.parent / video.name
            if alt.exists():
                video = alt
            else:
                p, _ = QFileDialog.getOpenFileName(self, T("{0} の場所を指定").format(video.name),
                                                   str(path.parent))
                if not p:
                    return
                video = Path(p)
        if not self.open_video(video):
            return
        if not any(e.export_id is not None for e in chosen + others):
            # 番号を保存する前の JSON: 当時はチェックした流星(= events)に時刻順で 1 から番号を振っていた
            for n, e in enumerate(sorted(chosen, key=lambda e: e.start_frame), start=1):
                e.export_id = n
        self.items = sorted([Item(e, True) for e in chosen] + [Item(e, False) for e in others],
                            key=lambda it: it.ev.start_frame)
        self._redo_ids = {int(i) for i in raw.get("redo_ids", []) if isinstance(i, int)}
        off = float(raw.get("clock_offset", 0.0))
        self.chk_clock.setChecked(abs(off) > 0)
        self.sp_offset.setValue(off)
        self._clock_changed()
        self._json_path = path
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
        self.btn_merge.setEnabled(not busy)
        self.btn_unmerge.setEnabled(not busy)
        self.btn_batch_cancel.setEnabled(busy_b)
        self.btn_delete.setEnabled(not (busy_d or busy_e) and bool(self.items))
        self.btn_mask_edit.setEnabled(has_video and not busy_d)
        self.btn_mask_off.setEnabled(self.mask_path is not None and not busy_d)
        self.btn_mask_select.setEnabled(bool(self.items) and self.mask_path is not None
                                        and self.mask_path.is_file())
        busy_j = self._join_worker is not None
        self.btn_join.setEnabled(not busy_j and self.list_join.count() >= 2)
        self.btn_join_cancel.setEnabled(busy_j)
        self.btn_join_checked.setEnabled(has_video and any(it.checked for it in self.items))
        busy_s = self._stack_worker is not None
        self.btn_stack.setEnabled(not busy_s and self.list_stack.count() >= 1)
        self.btn_stack_cancel.setEnabled(busy_s)
        self.btn_stack_checked.setEnabled(has_video and any(it.checked for it in self.items))
        busy_f = self._frames_worker is not None
        self.btn_frames.setEnabled(not busy_f and self.list_frames.count() >= 1)
        self.btn_frames_cancel.setEnabled(busy_f)
        self.btn_frames_checked.setEnabled(has_video and any(it.checked for it in self.items))
        times_mode = self.cb_frames_how.currentIndex() == 1
        for wdg in (self.ed_frames_start, self.ed_frames_end, self.sp_frames_every):
            wdg.setEnabled(not times_mode)
        self.ed_frames_times.setEnabled(times_mode)
        has_meta = self.meta is not None
        # 動画未選択でも、一括処理用に補正値・時刻表示の設定はできるようにする
        settable = has_meta or not has_video
        for wdg in (self.ed_ref_pos, self.ed_true, self.btn_calc, self.btn_ref_here):
            wdg.setEnabled(has_meta)
        self.chk_clock.setEnabled(settable)
        self.sp_offset.setEnabled(settable and self.chk_clock.isChecked())
        self.chk_stamp.setEnabled(settable)
        self.chk_stamp.setToolTip("" if settable else T("この動画には撮影時刻XMLが無いため使えません"))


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
    app.setStyleSheet(_indicator_style())


CHECK_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14">'
             '<path d="M3 7.2 L6 10 L11 4" fill="none" stroke="#ffffff" stroke-width="2" '
             'stroke-linecap="round" stroke-linejoin="round"/></svg>')


def _indicator_style() -> str:
    """チェックボックスの枠を明るい灰色にして、暗い背景でも位置が分かるようにする。"""
    import tempfile

    check = Path(tempfile.gettempdir()) / "meteor_detector_check.svg"
    try:
        if not check.exists() or check.read_text(encoding="utf-8") != CHECK_SVG:
            check.write_text(CHECK_SVG, encoding="utf-8")
        image = f'image: url("{check.as_posix()}");'
    except OSError:
        image = ""
    sel = "QCheckBox::indicator, QGroupBox::indicator, QAbstractItemView::indicator"
    def each(state: str) -> str:
        return ", ".join(f"{x.strip()}{state}" for x in sel.split(","))
    return (f"{sel} {{ width: 14px; height: 14px; border: 1px solid #a8a8a8; border-radius: 3px;"
            " background: #16181b; }"
            f"{each(':hover')} {{ border-color: #e0e0e0; }}"
            f"{each(':checked')} {{ background: #3d7fd6; border-color: #cfe0ff; {image} }}"
            f"{each(':disabled')} {{ border-color: #5a5a5a; }}"
            f"{each(':checked:disabled')} {{ background: #34495f; border-color: #5a5a5a; }}"
            "QRadioButton::indicator { width: 12px; height: 12px; border: 1px solid #a8a8a8;"
            " border-radius: 7px; background: #16181b; }"
            "QRadioButton::indicator:hover { border-color: #e0e0e0; }"
            "QRadioButton::indicator:checked { background: qradialgradient(cx:0.5, cy:0.5,"
            " radius:0.5, fx:0.5, fy:0.5, stop:0 #ffffff, stop:0.35 #ffffff, stop:0.45 #3d7fd6,"
            " stop:1 #3d7fd6); border-color: #cfe0ff; }")


def main() -> None:
    import multiprocessing

    multiprocessing.freeze_support()  # 並列検出(別プロセス)のため
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    icon = Path(__file__).with_name("icon.png")
    if icon.is_file():  # Dock とウインドウのアイコン
        app.setWindowIcon(QIcon(str(icon)))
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

