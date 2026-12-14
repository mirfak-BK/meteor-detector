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
import os
from collections.abc import Callable
from dataclasses import astuple, dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from . import checkpoint as ckpt
from .models import LineHit, MeteorEvent
from .video import (
    ffmpeg_exe,
    iter_frames_opencv,
    iter_gray_frames,
    load_speed_config,
    luma_gain,
    opencv_gray,
    probe,
)


class DetectionCancelled(Exception):
    """ユーザーが検出を中止した。それまでに終わった区間の検出線分 hits と進み具合を持つ。"""

    def __init__(self, hits: list[LineHit] | None = None, fps: float = 0.0,
                 done_frames: int = 0, total_frames: int = 0):
        super().__init__("検出を中止しました")
        self.hits = hits or []
        self.fps = fps
        self.done_frames = done_frames    # 検出が終わったフレーム数(区間単位)
        self.total_frames = total_frames

    @property
    def fraction(self) -> float:
        return self.done_frames / self.total_frames if self.total_frames else 0.0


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


def detect_lines(diff: np.ndarray, p: DetectParams,
                 floor: float = 8.0) -> list[tuple[int, int, int, int]]:
    """増光差分から直線状の光跡を探す。floor は閾値の下限(OpenCV のグレー尺度で 8)。"""
    med = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med))) * 1.4826 + 1e-3
    thr = max(med + p.sigma * mad, floor)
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


DECODERS = ("auto", "ffmpeg", "opencv")
CHUNK_SEC = 30.0  # 並列処理・途中保存の単位(秒)


def default_workers() -> int:
    """並列数の既定値: meteor bench でいちばん速かった並列数。測っていなければ CPU コア数の半分(最大4)。"""
    saved = load_speed_config().get("workers")
    if isinstance(saved, int) and saved >= 1:
        return min(saved, os.cpu_count() or saved)
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def detect(video: Path, params: DetectParams | None = None,
           start: int = 0, end: int | None = None,
           progress: ProgressFn | None = None, cancel: CancelFn | None = None,
           checkpoint: Path | None = None, resume: bool = True,
           workers: int = 1, decoder: str = "auto", hwaccel: str = "auto",
           ) -> tuple[list[MeteorEvent], list[MeteorEvent]]:
    """(流星, 除外された候補) を返す。checkpoint を渡すと途中経過を保存・再開する。

    workers … 並列数(0 で自動)。decoder … auto/ffmpeg/opencv。hwaccel … auto/videotoolbox/none。
    """
    p = params or DetectParams()
    hits, fps = detect_hits(video, p, start, end, progress, cancel, checkpoint, resume,
                            workers=workers, decoder=decoder, hwaccel=hwaccel)
    return classify(group_hits(hits, fps, p), p)


def resolve_end(video: Path, end: int | None) -> int:
    n = probe(video).frame_count
    return min(end, n) if end else n


def analysis_size(info, p: DetectParams) -> tuple[int, int]:
    return max(2, round(info.width * p.scale)), max(2, round(info.height * p.scale))


def _use_ffmpeg(decoder: str) -> bool:
    return decoder != "opencv" and (decoder == "ffmpeg" or ffmpeg_exe() is not None)


def scan_range(video: Path, p: DetectParams, read_from: int, end: int, *,
               decoder: str = "auto", hwaccel: str = "auto", gain: float = 1.0,
               cancel: CancelFn | None = None,
               on_frames: Callable[[int], None] | None = None) -> list[LineHit]:
    """read_from 〜 end-1 のフレームを読み、read_from+1 以降のフレームの検出線分を返す。

    gain … ffmpeg の Y を OpenCV のグレー尺度に合わせる係数(閾値の下限と明るさの換算に使う)。
    on_frames(n) … n フレーム処理するごとに呼ばれる(進み具合の表示用)。
    """
    info = probe(video)
    w, h = analysis_size(info, p)
    inv = 1.0 / p.scale
    mask = None
    if p.mask is not None:
        m = cv2.imread(str(p.mask), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"マスクを読めません: {p.mask}")
        mask = cv2.resize(m, (w, h))
    if _use_ffmpeg(decoder):
        frames = iter_gray_frames(video, w, h, read_from, end, hwaccel, info.fps)
        floor, bscale = 8.0 / gain, gain
    else:
        frames = ((i, opencv_gray(f, w, h))
                  for i, f in iter_frames_opencv(video, read_from, end))
        floor, bscale = 8.0, 1.0
    hits: list[LineHit] = []
    prev = None
    pending = 0
    try:
        for idx, gray in frames:
            if cancel is not None and cancel():
                raise DetectionCancelled()
            cur = cv2.GaussianBlur(gray, (p.blur, p.blur), 0) if p.blur and p.blur > 1 else gray
            if prev is not None:
                diff = cv2.subtract(cur, prev)  # 増光した画素のみ残る
                if mask is not None:
                    diff = cv2.bitwise_and(diff, mask)
                for x1, y1, x2, y2 in detect_lines(diff, p, floor):
                    X1, Y1, X2, Y2 = (int(v * inv) for v in (x1, y1, x2, y2))
                    length = math.hypot(X2 - X1, Y2 - Y1)
                    if length < p.min_line:
                        continue
                    lm = np.zeros_like(diff)
                    cv2.line(lm, (x1, y1), (x2, y2), 255, 2)
                    bright = float(cv2.mean(diff, mask=lm)[0]) * bscale
                    hits.append(LineHit(idx, X1, Y1, X2, Y2, length, bright))
            prev = cur
            pending += 1
            if on_frames is not None and pending >= 12:
                on_frames(pending)
                pending = 0
    finally:
        close = getattr(frames, "close", None)
        if close is not None:
            close()
    if on_frames is not None and pending:
        on_frames(pending)
    return hits


# ---- 並列処理用(別プロセスで動く)
_W_COUNTER = None
_W_STOP = None


def _worker_init(counter, stop) -> None:
    import signal

    global _W_COUNTER, _W_STOP
    _W_COUNTER, _W_STOP = counter, stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C は親プロセスが処理する


def _worker_frames(n: int) -> None:
    with _W_COUNTER.get_lock():
        _W_COUNTER.value += n


def _chunk_task(video: str, p: DetectParams, cs: int, read_from: int, ce: int, decoder: str,
                hwaccel: str, gain: float) -> tuple[int, list[tuple] | None]:
    try:
        hits = scan_range(Path(video), p, read_from, ce, decoder=decoder, hwaccel=hwaccel,
                          gain=gain, cancel=_W_STOP.is_set, on_frames=_worker_frames)
    except DetectionCancelled:
        return cs, None
    return cs, [astuple(h) for h in hits]


def detect_hits(video: Path, p: DetectParams, start: int = 0, end: int | None = None,
                progress: ProgressFn | None = None, cancel: CancelFn | None = None,
                checkpoint: Path | None = None, resume: bool = True, *,
                workers: int = 1, decoder: str = "auto", hwaccel: str = "auto",
                ) -> tuple[list[LineHit], float]:
    """フレームごとの線分検出(重い処理)。progress 未指定ならコンソールに進捗表示。

    動画を約 CHUNK_SEC 秒の区間に分け、workers 個のプロセスで並列に処理する(1 なら順番に)。
    checkpoint を渡すと区間が終わるたび・中止時・Ctrl+C 時に途中経過を保存し、resume=True なら
    終わった区間を飛ばして続きから検出する。最後まで終われば途中経過は消す。
    """
    info = probe(video)
    end = min(end, info.frame_count) if end else info.frame_count
    total = max(0, end - start)
    size = max(2, round(CHUNK_SEC * info.fps))
    chunks = [(cs, min(cs + size, end)) for cs in range(start, end, size)]
    done: dict[int, list[LineHit]] = {}
    if checkpoint is not None and resume:
        done = ckpt.load(checkpoint, video, p, start, end, size) or {}
    todo = [c for c in chunks if c[0] not in done]
    base = sum(ce - cs for cs, ce in chunks if cs in done)
    workers = workers or default_workers()
    use_ff = _use_ffmpeg(decoder)
    gain = luma_gain(video, *analysis_size(info, p), hwaccel) if use_ff else 1.0
    dec = "ffmpeg" if use_ff else "opencv"

    bar = None
    if progress is None:
        bar = tqdm(total=total, initial=base, unit="f", desc="detect")

    def report(n_done: int) -> None:
        if bar is not None:
            bar.n = n_done
            bar.refresh()
        else:
            progress(n_done, total)

    def save() -> None:
        if checkpoint is not None and done:
            ckpt.save(checkpoint, video, p, start, end, size, done)

    def all_hits() -> list[LineHit]:
        return sorted((h for cs in sorted(done) for h in done[cs]), key=lambda h: h.frame)

    def read_from(cs: int) -> int:
        return cs - 1 if cs > start else cs  # 区間の先頭は直前のフレームとの差分から

    try:
        if workers <= 1 or len(todo) <= 1:
            n_run = 0
            for cs, ce in todo:
                def on_frames(n: int) -> None:
                    nonlocal n_run
                    n_run += n
                    report(base + n_run)
                done[cs] = scan_range(video, p, read_from(cs), ce, decoder=dec, hwaccel=hwaccel,
                                      gain=gain, cancel=cancel, on_frames=on_frames)
                save()
        else:
            _run_parallel(video, p, todo, read_from, workers, dec, hwaccel, gain, done,
                          save, lambda n: report(base + n), cancel)
    except (DetectionCancelled, KeyboardInterrupt) as e:
        save()
        if bar is not None:
            bar.close()
        if isinstance(e, DetectionCancelled):
            n_done = sum(ce - cs for cs, ce in chunks if cs in done)
            raise DetectionCancelled(all_hits(), info.fps, done_frames=n_done,
                                     total_frames=total) from None
        raise

    if checkpoint is not None:
        ckpt.clear(checkpoint)
    report(total)
    if bar is not None:
        bar.close()
    return all_hits(), info.fps


def _run_parallel(video: Path, p: DetectParams, todo: list[tuple[int, int]], read_from,
                  workers: int, dec: str, hwaccel: str, gain: float,
                  done: dict[int, list[LineHit]], save, report, cancel) -> None:
    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    ctx = mp.get_context("spawn")
    counter, stop = ctx.Value("q", 0), ctx.Event()
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init,
                             initargs=(counter, stop))
    cancelled = False
    try:
        pending = {ex.submit(_chunk_task, str(video), p, cs, read_from(cs), ce, dec, hwaccel,
                             gain) for cs, ce in todo}
        while pending:
            fin, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            for f in fin:
                cs, rows = f.result()
                if rows is not None:
                    done[cs] = [LineHit(*r) for r in rows]
                    save()
            report(counter.value)
            if not cancelled and cancel is not None and cancel():
                cancelled = True
                stop.set()
                for f in pending:
                    f.cancel()
    except KeyboardInterrupt:
        stop.set()
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    if cancelled:
        raise DetectionCancelled()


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
