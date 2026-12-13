"""流星検出(ベースライン実装)。

方針:
  1. 前フレームとの「増光差分」を取り、静止した星・地上風景を消す
  2. ノイズレベル(MAD)に応じた閾値で二値化し、小さなノイズを除去
  3. 確率的ハフ変換で直線状の光跡を検出
  4. 時間的に近く位置も近いヒットを1イベントにまとめる
今後の改良候補: 航空機(点滅・低速)/人工衛星(低速・長時間)の除外、
  速度・継続時間によるフィルタ、ML分類。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .models import LineHit, MeteorEvent
from .video import iter_frames, probe


@dataclass
class DetectParams:
    scale: float = 0.5          # 解析時の縮小率(速度優先)
    sigma: float = 6.0          # 差分画像のノイズσに対する閾値倍率
    min_line: int = 25          # 最小線分長(元解像度px)
    max_gap: int = 6            # ハフ変換の線分ギャップ許容(縮小後px)
    blur: int = 3               # 差分前のガウシアンぼかし(奇数, 0で無効)
    join_frames: int = 3        # 何フレーム空いても同一イベントとみなすか
    join_dist: int = 150        # 同一イベントとみなす距離(元解像度px)
    min_frames: int = 1         # イベント成立に必要なヒットのフレーム数
    max_frames: int | None = None  # これより長いものは衛星・航空機として除外
    mask: Path | None = None    # 白=解析対象, 黒=除外 のマスク画像


def _prep(frame: np.ndarray, p: DetectParams) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if p.scale != 1.0:
        g = cv2.resize(g, None, fx=p.scale, fy=p.scale, interpolation=cv2.INTER_AREA)
    if p.blur and p.blur > 1:
        g = cv2.GaussianBlur(g, (p.blur, p.blur), 0)
    return g


def detect_lines(diff: np.ndarray, p: DetectParams) -> list[tuple[int, int, int, int]]:
    med = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med))) * 1.4826 + 1e-3
    thr = max(med + p.sigma * mad, 8.0)
    _, binary = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if cv2.countNonZero(binary) == 0:
        return []
    lines = cv2.HoughLinesP(binary, rho=1, theta=np.pi / 180, threshold=15,
                            minLineLength=max(5, int(p.min_line * p.scale)),
                            maxLineGap=p.max_gap)
    if lines is None:
        return []
    # OpenCV のバージョンにより (N,1,4) / (N,4) が返るため正規化
    return [tuple(int(v) for v in ln) for ln in np.asarray(lines).reshape(-1, 4)]


def detect(video: Path, params: DetectParams | None = None,
           start: int = 0, end: int | None = None) -> list[MeteorEvent]:
    p = params or DetectParams()
    info = probe(video)
    inv = 1.0 / p.scale

    mask = None
    if p.mask is not None:
        m = cv2.imread(str(p.mask), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"マスクを読めません: {p.mask}")
        mask = cv2.resize(m, (int(info.width * p.scale), int(info.height * p.scale)))

    hits: list[LineHit] = []
    prev = None
    total = max(0, (end or info.frame_count) - start)
    for idx, frame in tqdm(iter_frames(video, start, end), total=total, unit="f", desc="detect"):
        cur = _prep(frame, p)
        if prev is not None:
            diff = cv2.subtract(cur, prev)  # 増光した画素のみ残る
            if mask is not None:
                diff = cv2.bitwise_and(diff, mask)
            for x1, y1, x2, y2 in detect_lines(diff, p):
                X1, Y1, X2, Y2 = (int(v * inv) for v in (x1, y1, x2, y2))
                length = math.hypot(X2 - X1, Y2 - Y1)
                if length < p.min_line:
                    continue
                lm = np.zeros_like(diff)
                cv2.line(lm, (x1, y1), (x2, y2), 255, 2)
                bright = float(cv2.mean(diff, mask=lm)[0])
                hits.append(LineHit(idx, X1, Y1, X2, Y2, length, bright))
        prev = cur

    return group_hits(hits, info.fps, p)


def _center(h: LineHit) -> tuple[float, float]:
    return (h.x1 + h.x2) / 2, (h.y1 + h.y2) / 2


def group_hits(hits: list[LineHit], fps: float, p: DetectParams) -> list[MeteorEvent]:
    groups: list[list[LineHit]] = []
    for h in sorted(hits, key=lambda h: h.frame):
        cx, cy = _center(h)
        for g in reversed(groups):
            last = g[-1]
            if h.frame - last.frame > p.join_frames:
                continue
            lx, ly = _center(last)
            if math.hypot(cx - lx, cy - ly) <= p.join_dist + last.length / 2:
                g.append(h)
                break
        else:
            groups.append([h])

    events: list[MeteorEvent] = []
    for g in groups:
        frames = {h.frame for h in g}
        if len(frames) < p.min_frames:
            continue
        s, e = min(frames), max(frames)
        if p.max_frames and (e - s + 1) > p.max_frames:
            continue
        xs = [v for h in g for v in (h.x1, h.x2)]
        ys = [v for h in g for v in (h.y1, h.y2)]
        x0, y0 = min(xs), min(ys)
        events.append(MeteorEvent(
            id=len(events) + 1, start_frame=s, end_frame=e, fps=fps,
            bbox=(x0, y0, max(xs) - x0, max(ys) - y0),
            peak_brightness=max(h.brightness for h in g), hits=g,
        ))
    return events
