"""マスクを描く画面。地上風景など、検出から除外する範囲を赤く塗る。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .i18n import T

EXCLUDE = QColor(255, 40, 40, 255)  # 除外範囲の色(表示は半透明)


class MaskCanvas(QWidget):
    """下絵の上に除外範囲を塗る。ブラシ・消しゴム・多角形。"""

    changed = Signal()

    def __init__(self, bg_rgb: np.ndarray, keep: np.ndarray | None = None):
        super().__init__()
        h, w = bg_rgb.shape[:2]
        self._bg_data = np.ascontiguousarray(bg_rgb)
        self.bg = QImage(self._bg_data.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        # 塗った範囲 = 除外。透明 = 調べる
        self.overlay = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        self.overlay.fill(Qt.GlobalColor.transparent)
        if keep is not None:
            self.set_keep(keep)
        self.tool = "brush"
        self.brush = max(8, w // 60)
        self.poly: list[QPointF] = []
        self.undo: list[QImage] = []
        self._last: QPointF | None = None
        self._hover: QPointF | None = None
        self.setMouseTracking(True)
        self.setMinimumSize(640, 360)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ---------- 変換
    def _frame(self) -> QRectF:
        """下絵を表示する範囲(縦横比を保って中央に)。"""
        w, h = self.bg.width(), self.bg.height()
        s = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)

    def _to_img(self, p: QPointF) -> QPointF:
        r = self._frame()
        return QPointF((p.x() - r.x()) * self.bg.width() / r.width(),
                       (p.y() - r.y()) * self.bg.height() / r.height())

    # ---------- マスクの出し入れ
    def set_keep(self, keep: np.ndarray) -> None:
        """keep (255 = 調べる, 0 = 除外) を読み込む。大きさは下絵に合わせる。"""
        import cv2

        h, w = self.bg.height(), self.bg.width()
        if keep.shape != (h, w):
            keep = cv2.resize(keep, (w, h), interpolation=cv2.INTER_NEAREST)
        rgba = np.zeros((h, w, 4), np.uint8)
        ex = keep == 0
        rgba[ex] = (EXCLUDE.blue(), EXCLUDE.green(), EXCLUDE.red(), 255)  # BGRA (ARGB32)
        img = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_ARGB32_Premultiplied)
        self.overlay = img.copy()
        self.update()

    def keep(self) -> np.ndarray:
        """255 = 調べる, 0 = 除外。"""
        img = self.overlay.convertToFormat(QImage.Format.Format_ARGB32)
        h, w = img.height(), img.width()
        a = np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine())[:, :4 * w]
        alpha = a.reshape(h, w, 4)[:, :, 3]
        return np.where(alpha > 0, 0, 255).astype(np.uint8)

    def excluded_ratio(self) -> float:
        return float(np.mean(self.keep() == 0))

    # ---------- 編集
    def _push_undo(self) -> None:
        self.undo.append(self.overlay.copy())
        del self.undo[:-30]

    def undo_last(self) -> None:
        if self.undo:
            self.overlay = self.undo.pop()
            self.update()
            self.changed.emit()

    def clear(self) -> None:
        self._push_undo()
        self.overlay.fill(Qt.GlobalColor.transparent)
        self.poly.clear()
        self.update()
        self.changed.emit()

    def _stroke(self, a: QPointF, b: QPointF) -> None:
        p = QPainter(self.overlay)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if self.tool == "eraser":
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
        pen = QPen(EXCLUDE, self.brush, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                   Qt.PenJoinStyle.RoundJoin)
        if a == b:  # クリックだけのときは丸を1つ(長さ 0 の線は描かれない)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(EXCLUDE)
            p.drawEllipse(a, self.brush / 2, self.brush / 2)
        else:
            p.setPen(pen)
            p.drawLine(a, b)
        p.end()
        self.update()

    def _close_polygon(self) -> None:
        if len(self.poly) >= 3:
            self._push_undo()
            p = QPainter(self.overlay)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(EXCLUDE)
            p.drawPolygon(QPolygonF(self.poly))
            p.end()
            self.changed.emit()
        self.poly.clear()
        self.update()

    # ---------- マウス・キー
    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        q = self._to_img(e.position())
        if self.tool == "polygon":
            self.poly.append(q)
            self.update()
            return
        self._push_undo()
        self._last = q
        self._stroke(q, q)

    def mouseMoveEvent(self, e):
        q = self._to_img(e.position())
        self._hover = q
        if self._last is not None and e.buttons() & Qt.MouseButton.LeftButton:
            self._stroke(self._last, q)
            self._last = q
        else:
            self.update()

    def mouseReleaseEvent(self, e):
        if self._last is not None:
            self._last = None
            self.changed.emit()

    def mouseDoubleClickEvent(self, e):
        if self.tool == "polygon":
            self._close_polygon()

    def keyPressEvent(self, e):
        if self.tool == "polygon" and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._close_polygon()
        elif e.key() == Qt.Key.Key_Escape and self.poly:
            self.poly.clear()
            self.update()
        else:
            super().keyPressEvent(e)

    def leaveEvent(self, e):
        self._hover = None
        self.update()

    # ---------- 描画
    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(12, 12, 14))
        r = self._frame()
        p.drawImage(r, self.bg)
        p.setOpacity(0.45)
        p.drawImage(r, self.overlay)
        p.setOpacity(1.0)
        sx = r.width() / self.bg.width()

        def view(q: QPointF) -> QPointF:
            return QPointF(r.x() + q.x() * sx, r.y() + q.y() * sx)

        if self.poly:
            p.setPen(QPen(QColor(255, 220, 80), 2))
            path = QPainterPath(view(self.poly[0]))
            for q in self.poly[1:]:
                path.lineTo(view(q))
            if self._hover is not None:
                path.lineTo(view(self._hover))
            p.drawPath(path)
            for q in self.poly:
                p.drawEllipse(view(q), 3, 3)
        elif self._hover is not None and self.tool in ("brush", "eraser"):
            p.setPen(QPen(QColor(255, 255, 255, 180), 1))
            rad = self.brush * sx / 2
            p.drawEllipse(view(self._hover), rad, rad)
        p.end()


class MaskDialog(QDialog):
    """マスクを描いて保存する画面。"""

    def __init__(self, parent, bg_rgb: np.ndarray, keep: np.ndarray | None, save_path: Path):
        super().__init__(parent)
        self.setWindowTitle(T("マスク — 検出から除外する範囲(地上風景など)を塗る"))
        self.save_path = save_path
        self.canvas = MaskCanvas(bg_rgb, keep)
        v = QVBoxLayout(self)
        note = QLabel(T("赤く塗った範囲は流星を探しません。地上風景・建物・街灯など、誤検出が出る場所を塗ってください。"
                      "多角形: クリックで頂点を置き、ダブルクリック(または return キー)で閉じて塗る。"
                      "esc で描きかけの多角形を取り消し、⌘Z で1つ前に戻す。"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#aaa;")
        v.addWidget(note)
        h = QHBoxLayout()
        self.tools = QButtonGroup(self)
        for i, (key, label) in enumerate([("polygon", T("多角形で塗る")), ("brush", T("ブラシで塗る")),
                                          ("eraser", T("消しゴム"))]):
            rb = QRadioButton(label)
            rb.setProperty("tool", key)
            self.tools.addButton(rb, i)
            h.addWidget(rb)
            if key == "polygon":
                rb.setChecked(True)
                self.canvas.tool = "polygon"
        self.tools.buttonClicked.connect(self._tool_changed)
        h.addSpacing(12)
        h.addWidget(QLabel(T("太さ")))
        self.sl_brush = QSlider(Qt.Orientation.Horizontal, minimum=2, maximum=200,
                                value=self.canvas.brush)
        self.sl_brush.setFixedWidth(160)
        self.sl_brush.valueChanged.connect(lambda v: setattr(self.canvas, "brush", v))
        h.addWidget(self.sl_brush)
        h.addStretch(1)
        b = QPushButton(T("1つ戻す"))
        b.clicked.connect(self.canvas.undo_last)
        h.addWidget(b)
        b = QPushButton(T("全部消す"))
        b.clicked.connect(self.canvas.clear)
        h.addWidget(b)
        v.addLayout(h)
        v.addWidget(self.canvas, 1)
        self.lbl = QLabel("")
        v.addWidget(self.lbl)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Save).setText(T("保存して使う"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(T("やめる"))
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        sc = QShortcut(QKeySequence.StandardKey.Undo, self)
        sc.activated.connect(self.canvas.undo_last)
        self.canvas.changed.connect(self._update_label)
        self._update_label()
        self.resize(1400, 900)

    def _tool_changed(self, b) -> None:
        if self.canvas.poly:
            self.canvas.poly.clear()
        self.canvas.tool = b.property("tool")
        self.canvas.update()

    def _update_label(self) -> None:
        self.lbl.setText(T("除外する範囲: 画面の {0:.0f}%   保存先: {1}").format(self.canvas.excluded_ratio() * 100, self.save_path))
