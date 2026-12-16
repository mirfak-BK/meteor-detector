"""流星痕(明るい流星のあとに残る光の筋)が見えている長さを測る。

方法:
  - 流星の通り道(始点〜終点の線)を 6 区間に分ける。痕は通り道の一部だけに残ることが多いため。
  - 通り道と平行に少しずらした「比較用の帯」を両側に2本ずつ用意し、通り道の明るさから比較用の帯の
    明るさを引く。空全体の明るさの変化は周辺にも同じように現れるので打ち消される。
  - 流星の前 3 秒でこの値の揺らぎ(ノイズ)を測り、流星が消えた後 0.5 秒ごとの平均が、どこかの区間で
    ノイズの THRESHOLD 倍を超えていれば「痕が見えている」とする。1 秒続けて下回ったら終わり。

誤判定を防ぐための条件(薄雲・明るい惑星の実例から):
  - 流星の前の画像で明るい星や惑星の部分を見つけ、帯から除く。木星などのまたたきを痕と取り違えないため。
  - 比較用の帯どうしでも同じ計算をし(対照)、通り道の値が対照の揺れより CONTROL_MARGIN 以上大きい
    ときだけ数える。薄雲が流れると、痕の無い場所でも同じくらい値が動くため。
  - 痕は流星の直後がいちばん明るく、だんだん薄れる。そこで流星直後の 0.5 秒で、はっきり(START_THRESHOLD 倍)
    見えていた区間だけを対象にし、その後に直後より GROW_LIMIT 以上明るくなった区間は(雲がかかってきたと
    みなして)数えない。
実際の映像で、痕のある流星3つは 1.5〜2.5 秒、痕の無い流星と薄雲・木星の例6つは 0.5 秒以下になることを確かめた。
目で見るとさらに淡い痕まで見えるので、延長には余裕を加える。
"""

from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np

from .models import MeteorEvent
from .video import iter_frames_opencv, iter_gray_frames, opencv_gray, probe

ANALYSIS_WIDTH = 960   # 判定に使う解像度(横幅)
N_SEGMENTS = 6         # 通り道を分ける区間の数
THRESHOLD = 3.0        # ノイズの何倍で「見えている」とするか
BLOCK_SEC = 0.5        # この長さごとに平均して判定
QUIET_SEC = 1.0        # この長さ続けて見えなければ終わり
PRE_SEC = 3.0          # ノイズを測る、流星の前の長さ
MARGIN_SEC = 2.0       # 延長するとき、測った長さに加える余裕(実例で 1 秒では淡い痕が切れた)
START_THRESHOLD = 5.0  # 流星直後の 0.5 秒では、ノイズのこの倍数を超えている必要がある(痕は直後が最も明るい)
CONTROL_MARGIN = 1.5   # 通り道の値が、比較用の帯どうしの揺れ(対照)をこれだけ上回る必要がある
GROW_LIMIT = 1.0       # 流星直後よりこれ以上明るくなった区間は痕とみなさない
STAR_LEVEL = 6         # 周りより これだけ明るい点を星・惑星として除く(960 幅の 8bit 輝度)


def _endpoints(ev: MeteorEvent) -> tuple[np.ndarray, np.ndarray]:
    ends = ev.endpoints()
    if ends is None:  # 線分情報が無いときは範囲の長いほうの向き
        x, y, w, h = ev.bbox
        ends = ((x, y + h / 2), (x + w, y + h / 2)) if w >= h else ((x + w / 2, y), (x + w / 2, y + h))
    return np.array(ends[0], np.float64), np.array(ends[1], np.float64)


def _strip_masks(ev: MeteorEvent, width: int, height: int, s: float):
    """通り道(ずらし量 0)と比較用の帯のマスク(区間ごと)、処理範囲の切り抜き位置を返す。"""
    t = max(3, round(height * 0.015))
    p1, p2 = (e * s for e in _endpoints(ev))
    d = p2 - p1
    length = float(np.hypot(*d)) or 1.0
    d /= length
    nrm = np.array([-d[1], d[0]])
    offsets = [0, -4 * t, 4 * t, -8 * t, 8 * t]
    # 処理する範囲(すべての帯を含む矩形)だけ切り抜く
    pts = np.array([p + nrm * o for p in (p1, p2) for o in (-9 * t, 9 * t)])
    x0, y0 = np.floor(pts.min(0)).astype(int) - t
    x1, y1 = np.ceil(pts.max(0)).astype(int) + t
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    proj = ((xx - p1[0]) * d[0] + (yy - p1[1]) * d[1]) / length
    seg = np.clip((proj * N_SEGMENTS).astype(int), 0, N_SEGMENTS - 1)
    masks = []
    for o in offsets:
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        a, b = p1 + nrm * o - (x0, y0), p2 + nrm * o - (x0, y0)
        cv2.line(m, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), 255, t,
                 cv2.LINE_AA)
        masks.append([(m > 127) & (seg == k) for k in range(N_SEGMENTS)])
    return masks, (x0, y0, x1, y1)


def _star_mask(pre: list[np.ndarray]) -> np.ndarray:
    """流星の前の画像で、周りより明るい点(星・惑星)とその周囲を True にしたマスク。"""
    med = np.median(np.array(pre), axis=0).astype(np.uint8)
    bg = cv2.medianBlur(med, 15)
    star = (med.astype(np.int16) - bg) > STAR_LEVEL
    return cv2.dilate(star.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def measure_train(video: Path, ev: MeteorEvent, *, max_sec: float = 60.0,
                  hwaccel: str = "auto", decoder: str = "auto") -> float:
    """流星が消えてから痕が見えなくなるまでの秒数(痕が無ければ 0)。max_sec で打ち切る。"""
    info = probe(video)
    fps = info.fps
    w = min(ANALYSIS_WIDTH, info.width)
    h = max(2, round(info.height * w / info.width))
    s = w / info.width
    got = _strip_masks(ev, w, h, s)
    if got is None:
        return 0.0
    masks, (x0, y0, x1, y1) = got
    f0 = max(0, ev.start_frame - round(PRE_SEC * fps))
    f1 = min(info.frame_count, ev.end_frame + 1 + round(max_sec * fps))
    block = max(1, round(BLOCK_SEC * fps))
    quiet_blocks = max(1, round(QUIET_SEC / BLOCK_SEC))
    if decoder == "opencv":
        frames = ((i, opencv_gray(f, w, h)) for i, f in iter_frames_opencv(video, f0, f1))
    else:
        frames = iter_gray_frames(video, w, h, f0, f1, hwaccel, fps)
    n_strips = len(masks)

    def values(roi: np.ndarray) -> np.ndarray:
        """[通り道, 比較帯1..4] それぞれについて「その帯 − ほかの比較帯の平均」(区間ごと)。"""
        means = np.array([[roi[m].mean() if m.any() else np.nan for m in seg_masks]
                          for seg_masks in masks], np.float64)
        out = [means[0] - np.nanmean(means[1:], axis=0)]
        for k in range(1, n_strips):
            others = [j for j in range(1, n_strips) if j != k]
            out.append(means[k] - np.nanmean(means[others], axis=0))
        return np.array(out)

    pre: list[np.ndarray] = []
    buf: list[np.ndarray] = []
    mu = sd = cand = peak = None
    n_blocks = last_on_block = quiet = 0
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for idx, g in frames:
                roi = g[y0:y1, x0:x1]
                if idx < ev.start_frame:
                    pre.append(roi.copy())
                    continue
                if idx <= ev.end_frame:
                    continue  # 流星そのもの
                if mu is None:
                    if len(pre) < 3:
                        return 0.0
                    star = _star_mask(pre)
                    masks = [[m & ~star for m in seg_masks] for seg_masks in masks]
                    base = np.array([values(r) for r in pre])
                    pre.clear()
                    mu = np.nanmedian(base, axis=0)
                    sd = np.maximum(0.05, np.nanstd(base, axis=0))
                buf.append(values(roi))
                if len(buf) < block:
                    continue
                z = (np.nanmean(buf, axis=0) - mu) / sd
                buf.clear()
                n_blocks += 1
                zp = z[0]
                zc = np.nanmax(np.abs(z[1:]), axis=0)
                ok = (zp > THRESHOLD) & (zp > zc + CONTROL_MARGIN)
                if cand is None:  # 流星直後: ここではっきり見えている区間だけを以後の対象にする
                    cand, peak = ok & (zp > START_THRESHOLD), zp.copy()
                    if not cand.any():
                        return 0.0
                ok &= cand & (zp <= peak + GROW_LIMIT)
                if ok.any():
                    last_on_block, quiet = n_blocks, 0
                else:
                    quiet += 1
                    if quiet >= quiet_blocks:
                        break
    finally:
        close = getattr(frames, "close", None)
        if close is not None:
            close()
    return min(max_sec, last_on_block * block / fps)


def effective_post(ev: MeteorEvent, post: float, train: dict | None, video: Path) -> float:
    """書き出すときの後の余白(秒)。

    流星ごとの指定 (post_override) があればそれを使う。train 設定 {"max_sec", "margin"} があれば
    痕の長さを測り(測ってあれば再利用)、痕が見えていれば「痕の長さ + margin」まで延ばす(上限 max_sec)。
    最初の 0.5 秒だけ反応したもの(流星本体の名残り)は痕とみなさない。
    """
    if ev.post_override is not None:
        return max(0.0, float(ev.post_override))
    if not train:
        return post
    max_sec = float(train.get("max_sec", 60.0))
    margin = float(train.get("margin", MARGIN_SEC))
    if ev.train_sec is None:
        ev.train_sec = round(measure_train(video, ev, max_sec=max_sec), 2)
    if ev.train_sec > BLOCK_SEC:
        return max(post, min(max_sec, ev.train_sec + margin))
    return post
