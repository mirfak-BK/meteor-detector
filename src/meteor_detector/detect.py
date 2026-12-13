"""流星検出(ベースライン実装)。

方針:
  1. 前フレームとの「増光差分」を取り、静止した星・地上風景を消す
  2. ノイズレベル(MAD)に応じた閾値で二値化し、小さなノイズを除去
  3. 確率的ハフ変換で直線状の光跡を検出
  4. 時間的に近く位置も近いヒットを1イベントにまとめる
  5. 分類: 点滅しながら一定速度で進む軌跡(航空機)・長時間続く光跡(衛星)・
     1フレームのみ/小さすぎる候補(ノイズ)を除外
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from . import checkpoint as ckpt
from .models import LineHit, MeteorEvent
from .video import iter_frames, probe


class DetectionCancelled(Exception):
    """ユーザーが検出を中止した。それまでの検出線分 hits と、次に処理するフレームを持つ。"""

    def __init__(self, hits: list[LineHit] | None = None, fps: float = 0.0,
                 next_frame: int | None = None):
        super().__init__("検出を中止しました")
        self.hits = hits or []
        self.fps = fps
        self.next_frame = next_frame


ProgressFn = Callable[[int, int], None]   # (処理済みフレーム数, 全フレーム数)
CancelFn = Callable[[], bool]


@dataclass
class DetectParams:
    scale: float = 0.5          # 解析時の縮小率(速度優先)
    sigma: float = 6.0          # 差分画像のノイズσに対する閾値倍率
    min_line: int = 25          # 最小線分長(元解像度px)
    max_gap: int = 6            # ハフ変換の線分ギャップ許容(縮小後px)
    blur: int = 3               # 差分前のガウシアンぼかし(奇数, 0で無効)
    join_frames: int = 3        # 何フレーム空いても同一イベントとみなすか
    join_dist: int = 150        # 同一イベントとみなす距離(元解像度px)
    min_frames: int = 2         # 流星とみなす最小フレーム数(1フレームのみはノイズ)
    min_extent: int = 60        # 流星とみなす最小の大きさ(bbox対角, 元解像度px)
    max_frames: int | None = None  # これより長いものは衛星・航空機として除外
    max_duration: float = 3.0   # 秒。これより長く続く光跡は衛星・航空機として除外
    track_gap: float = 3.0      # 秒。点滅の間隔としてつなぐ最大間隔
    track_speed: float = 400.0  # px/秒。軌跡としてつなぐ最大速度(流星よりずっと遅い)
    track_tol: float = 80.0     # px。軌跡の予測位置からの許容ずれ
    track_min: int = 3          # この個数以上つながった軌跡を航空機/衛星とみなす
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
           start: int = 0, end: int | None = None,
           progress: ProgressFn | None = None, cancel: CancelFn | None = None,
           checkpoint: Path | None = None, resume: bool = True,
           ) -> tuple[list[MeteorEvent], list[MeteorEvent]]:
    """(流星, 除外された候補) を返す。checkpoint を渡すと途中経過を保存・再開する。"""
    p = params or DetectParams()
    hits, fps = detect_hits(video, p, start, end, progress, cancel, checkpoint, resume)
    return classify(group_hits(hits, fps, p), p)


def resolve_end(video: Path, end: int | None) -> int:
    n = probe(video).frame_count
    return min(end, n) if end else n


def detect_hits(video: Path, p: DetectParams, start: int = 0, end: int | None = None,
                progress: ProgressFn | None = None, cancel: CancelFn | None = None,
                checkpoint: Path | None = None, resume: bool = True,
                save_every: float = 60.0) -> tuple[list[LineHit], float]:
    """フレームごとの線分検出のみ(重い処理)。progress 未指定ならコンソールに進捗表示。

    checkpoint を渡すと save_every 秒ごと・中止時・Ctrl+C 時に途中経過を保存し、
    resume=True なら一致する途中経過から続きを検出する。最後まで終われば途中経過は消す。
    """
    info = probe(video)
    inv = 1.0 / p.scale

    mask = None
    if p.mask is not None:
        m = cv2.imread(str(p.mask), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"マスクを読めません: {p.mask}")
        mask = cv2.resize(m, (int(info.width * p.scale), int(info.height * p.scale)))

    hits: list[LineHit] = []
    end = min(end, info.frame_count) if end else info.frame_count
    total = max(0, end - start)
    first = start  # このフレームから検出する(再開時は途中から)
    if (checkpoint is not None and resume
            and (r := ckpt.load(checkpoint, video, p, start, end)) is not None):
        first, hits = r
    # 再開時は直前のフレームを「前フレーム」として読むため 1 つ前から読む
    read_from = max(start, first - 1)
    frames = iter_frames(video, read_from, end)
    if progress is None:
        frames = tqdm(frames, total=total, initial=read_from - start, unit="f", desc="detect")
    prev = None
    next_frame = first
    last_save = time.monotonic()
    try:
        for idx, frame in frames:
            if cancel is not None and cancel():
                raise DetectionCancelled()
            if progress is not None and (idx - start) % 12 == 0:
                progress(idx - start, total)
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
            next_frame = idx + 1
            if checkpoint is not None and time.monotonic() - last_save >= save_every:
                ckpt.save(checkpoint, video, p, start, end, next_frame, hits)
                last_save = time.monotonic()
    except (DetectionCancelled, KeyboardInterrupt) as e:
        if checkpoint is not None and next_frame > start:
            ckpt.save(checkpoint, video, p, start, end, next_frame, hits)
        if isinstance(e, DetectionCancelled):
            raise DetectionCancelled(hits, info.fps, next_frame) from None
        raise

    if checkpoint is not None:
        ckpt.clear(checkpoint)
    if progress is not None:
        progress(total, total)
    return hits, info.fps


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
        s, e = min(frames), max(frames)
        xs = [v for h in g for v in (h.x1, h.x2)]
        ys = [v for h in g for v in (h.y1, h.y2)]
        x0, y0 = min(xs), min(ys)
        events.append(MeteorEvent(
            id=len(events) + 1, start_frame=s, end_frame=e, fps=fps,
            bbox=(x0, y0, max(xs) - x0, max(ys) - y0),
            peak_brightness=max(h.brightness for h in g), hits=g,
        ))
    return events


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def link_tracks(events: list[MeteorEvent], p: DetectParams) -> list[list[MeteorEvent]]:
    """一定速度で直線的に進む候補列(航空機の点滅など)をつなぐ。"""
    tracks: list[list[MeteorEvent]] = []
    for e in sorted(events, key=lambda e: e.start_frame):
        c, t = e.center, e.start_sec
        best, best_err = None, float("inf")
        for tr in tracks:
            last = tr[-1]
            dt = t - last.start_sec
            if dt <= 0 or dt > p.track_gap:
                continue
            lc = last.center
            if len(tr) >= 2:
                prev = tr[-2]
                pdt = last.start_sec - prev.start_sec
                vx = (lc[0] - prev.center[0]) / pdt
                vy = (lc[1] - prev.center[1]) / pdt
                err = _dist(c, (lc[0] + vx * dt, lc[1] + vy * dt))
                ok = err <= p.track_tol
            else:
                err = _dist(c, lc)
                ok = err <= p.track_speed * dt + p.track_tol
            if ok and err < best_err:
                best, best_err = tr, err
        if best is None:
            tracks.append([e])
        else:
            best.append(e)
    return tracks


def classify(events: list[MeteorEvent], p: DetectParams
             ) -> tuple[list[MeteorEvent], list[MeteorEvent]]:
    """候補を流星と除外に分ける。除外には reject に理由を入れる。"""
    for e in events:
        e.reject = None
    for tr in link_tracks(events, p):
        if len(tr) >= p.track_min and tr[-1].end_sec - tr[0].start_sec >= 1.0:
            for e in tr:
                e.reject = "track"  # 航空機・人工衛星(点滅しながら低速で移動)
    for e in events:
        if e.reject:
            continue
        if e.duration_sec > p.max_duration or (p.max_frames and e.n_frames > p.max_frames):
            e.reject = "long"   # 長時間続く光跡
        elif e.n_frames < p.min_frames or e.extent < p.min_extent:
            e.reject = "noise"
    meteors = [e for e in events if e.reject is None]
    rejected = [e for e in events if e.reject is not None]
    for i, e in enumerate(meteors, 1):
        e.id = i
    return meteors, rejected
