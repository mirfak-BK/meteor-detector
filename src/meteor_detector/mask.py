"""検出から除外する範囲(地上風景など)のマスク。

マスク画像は白 = 調べる、黒 = 調べない(除外)。大きさは動画と違っていてよい(検出時に合わせる)。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .i18n import T
from .models import MeteorEvent
from .video import iter_frames, probe

PREVIEW_WIDTH = 1920  # マスクを描く画像の幅(動画がこれより大きければ縮める)


def background(video: Path, n: int = 6, width: int = PREVIEW_WIDTH) -> np.ndarray:
    """マスクを描くための下絵(RGB uint8)。動画の何か所かの平均を明るく強調する。

    夜の地上風景は暗いので、そのままでは境目が見えにくい。
    """
    info = probe(video)
    total = max(1, info.frame_count)
    acc = None
    count = 0
    for k in range(n):
        f = int(total * (k + 0.5) / n)
        frames = iter_frames(video, f, min(total, f + 1))
        try:
            _, bgr = next(frames)
        except StopIteration:
            continue
        finally:
            frames.close()
        if acc is None:
            acc = np.zeros(bgr.shape, np.float64)
        acc += bgr
        count += 1
    if acc is None:
        raise RuntimeError(T("フレームを読めません: {0}").format(video.name))
    img = (acc / count).astype(np.float32)
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.7)
    img = np.clip((img - lo) / max(1e-6, hi - lo), 0, 1) ** 0.6  # 暗い部分を持ち上げる
    return cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)


def load(path: Path, width: int, height: int) -> np.ndarray:
    """マスク画像を読み、(height, width) の uint8 (255 = 調べる, 0 = 除外) にする。"""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(T("マスクを読めません: {0}").format(path))
    if m.shape != (height, width):
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_AREA)
    return np.where(m > 127, 255, 0).astype(np.uint8)


def save(path: Path, keep: np.ndarray) -> Path:
    """keep (255 = 調べる, 0 = 除外) を PNG で保存する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), keep):
        raise RuntimeError(T("マスクを保存できません: {0}").format(path))
    return path


def signature(path: Path | None) -> str | None:
    """マスクの中身の目印。同じファイル名で描き直したら、途中経過を使わず検出し直すために使う。"""
    if path is None:
        return None
    try:
        return hashlib.md5(Path(path).read_bytes()).hexdigest()[:12]
    except OSError:
        return "missing"


def masked_fraction(ev: MeteorEvent, keep: np.ndarray, width: int, height: int) -> float:
    """流星の通り道のうち、除外範囲に入る割合(0〜1)。width, height は動画の大きさ。"""
    mh, mw = keep.shape
    sx, sy = mw / width, mh / height
    pts = []
    segs = [(h.x1, h.y1, h.x2, h.y2) for h in ev.hits]
    if not segs:
        x, y, w, h = ev.bbox
        segs = [(x, y, x + w, y + h)]
    for x1, y1, x2, y2 in segs:
        t = np.linspace(0, 1, 9)
        pts.append(np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], 1))
    p = np.concatenate(pts)
    xs = np.clip((p[:, 0] * sx).astype(int), 0, mw - 1)
    ys = np.clip((p[:, 1] * sy).astype(int), 0, mh - 1)
    return float(np.mean(keep[ys, xs] == 0))
