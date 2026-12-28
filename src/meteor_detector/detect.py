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
from .i18n import T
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
        super().__init__(T("検出を中止しました"))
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
    local_noise: bool = True    # 場所ごとのノイズに合わせて閾値を上げる(周辺の補正でノイズが多い隅など)
    plane_rules: bool = True    # 飛行機らしい光跡(並んだ灯火・遅い動き)を除外する
    lights_sep: float = 15.0    # px。同じフレームでこれ以上ずれて並ぶ光の線を「別の灯火」とみなす
    lights_min: int = 8         # 並んだ灯火が写ったフレームがこれ以上で、
    lights_frac: float = 0.4    #   全体のこの割合以上なら飛行機
    slow_frames: int = 12       # これ以上のフレーム続き、
    slow_speed: float = 4.0     #   速さ(px/秒)が min_extent のこの倍より遅ければ飛行機(35mm で 240 px/秒)
    companion_sec: float = 1.0  # 飛行機の直前・直後この秒数のうちに、
    companion_dist: float = 250.0  # 通り道からこの px 以内を
    companion_angle: float = 25.0  # この角度以内の向きで動く候補も、同じ飛行機の灯火とみなす


def _prep(frame: np.ndarray, p: DetectParams) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if p.scale != 1.0:
        g = cv2.resize(g, None, fx=p.scale, fy=p.scale, interpolation=cv2.INTER_AREA)
    if p.blur and p.blur > 1:
        g = cv2.GaussianBlur(g, (p.blur, p.blur), 0)
    return g


_NEIGHBORS = np.ones((3, 3), np.float32)


def noise_sigma(absdiff: np.ndarray, mask: np.ndarray | None = None) -> float:
    """フレーム間の差(絶対値)から、ノイズの標準偏差を見積もる。

    明るくなった所だけを残した差(cv2.subtract)は半分以上が 0 になり、そこから中央値や
    MAD を取ると 0 になってしまう(感度の設定が効かなくなる)ので、差の絶対値を使う。
    ノイズは明るくも暗くもなるので、|差| の中央値 × 1.4826 が標準偏差の目安になる。
    """
    a = absdiff[::4, ::4]
    if mask is not None:  # 除外した範囲(地上など)は数えない
        a = a[mask[::4, ::4] > 0]
    return float(np.median(a)) * 1.4826 if a.size else 0.0


def detect_lines(diff: np.ndarray, p: DetectParams, floor: float = 8.0,
                 noise_factor: np.ndarray | None = None,
                 sigma_noise: float | None = None) -> list[tuple[int, int, int, int]]:
    """増光差分から直線状の光跡を探す。floor は閾値の下限(OpenCV のグレー尺度で 8)。

    noise_factor … 場所ごとの閾値の倍率(diff と同じ大きさ、1 以上)。ノイズの多い場所ほど大きい。
    sigma_noise … ノイズの標準偏差(noise_sigma で見積もったもの)。閾値は sigma × これ。
                  None なら diff から見積もる(古い方法。diff が 0 ばかりだと下限 floor になる)。
    """
    if sigma_noise is None:
        med = float(np.median(diff))
        sigma_noise = float(np.median(np.abs(diff - med))) * 1.4826
        base = med
    else:
        base = 0.0
    thr = max(base + p.sigma * (sigma_noise + 1e-3), floor)
    if noise_factor is None:
        _, binary = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    else:
        binary = cv2.compare(diff.astype(np.float32), noise_factor * np.float32(thr), cv2.CMP_GT)
    # 孤立した点(ノイズ)だけを消す。周りに明るい点が2つ以上ある点は残すので、
    # 幅1画素の細い流星や、点線のように写った流星も消えない
    # (以前の 2×2 のオープニングは、細い線をまるごと消してしまっていた)
    # (8bit のまま数えると OpenCV の内部で丸められて正しく数えられないので、小数で数える)
    lit = (binary > 0).astype(np.float32)
    count = cv2.filter2D(lit, -1, _NEIGHBORS, borderType=cv2.BORDER_CONSTANT)
    binary[count < 2.5] = 0
    if cv2.countNonZero(binary) == 0:
        return []
    min_len = max(5, int(p.min_line * p.scale))
    # 線とみなす点の数(投票数)は線の長さに合わせる(固定の 15 では、短い線分を拾えなかった)
    lines = cv2.HoughLinesP(binary, rho=1, theta=np.pi / 180, threshold=max(6, int(min_len * 0.6)),
                            minLineLength=min_len, maxLineGap=p.max_gap)
    if lines is None:
        return []
    # OpenCV のバージョンにより (N,1,4) / (N,4) が返るため正規化
    return [tuple(int(v) for v in ln) for ln in np.asarray(lines).reshape(-1, 4)]


class NoiseMap:
    """場所ごとのノイズの大きさを、フレーム間の差から少しずつ学ぶ(画面を 32×18 に区切る)。

    レンズの周辺光量補正(シェーディング補正)などで画面の隅だけ明るさを持ち上げた動画は、
    隅のノイズが中央より大きく、同じ閾値では隅に誤検出が集中する。そこでノイズが画面の
    典型的な大きさより大きい区画ほど閾値を上げる(中央と同じくらいの区画は今まで通り)。
    流星が一瞬通っても学んだ値はほとんど動かないよう、ゆっくり平均し、大きな差は頭打ちにする。
    """

    GRID = (32, 18)
    RATE = 0.05     # 1 フレームで学ぶ割合
    MAX_FACTOR = 4.0

    def __init__(self, mask: np.ndarray | None, cap: float):
        self.mask = mask
        self.cap = cap
        self.level: np.ndarray | None = None
        self.valid: np.ndarray | None = None

    def update(self, cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
        """差を学び、diff と同じ大きさの閾値の倍率(1 以上)を返す。"""
        h, w = cur.shape
        d = np.minimum(cv2.absdiff(cur, prev), self.cap).astype(np.float32)
        gw, gh = self.GRID
        if self.mask is not None:
            if self.valid is None:  # 半分以上が調べる範囲の区画だけで「典型的な大きさ」を決める
                cover = cv2.resize(self.mask.astype(np.float32) / 255, (gw, gh),
                                   interpolation=cv2.INTER_AREA)
                self.valid = cover > 0.5
            d[self.mask == 0] = 0
        tile = cv2.resize(d, (gw, gh), interpolation=cv2.INTER_AREA)
        if self.mask is not None:
            cover = cv2.resize((self.mask > 0).astype(np.float32), (gw, gh),
                               interpolation=cv2.INTER_AREA)
            tile = np.where(cover > 0, tile / np.maximum(cover, 1e-3), 0)
        self.level = tile if self.level is None else (
            self.level * (1 - self.RATE) + tile * self.RATE)
        ref = self.level[self.valid] if self.valid is not None and self.valid.any() else self.level
        typical = float(np.median(ref)) + 1e-3
        f = np.clip(self.level / typical, 1.0, self.MAX_FACTOR).astype(np.float32)
        return cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)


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
           on_count: Callable[[int], None] | None = None,
           ) -> tuple[list[MeteorEvent], list[MeteorEvent]]:
    """(流星, 除外された候補) を返す。checkpoint を渡すと途中経過を保存・再開する。

    workers … 並列数(0 で自動)。decoder … auto/ffmpeg/opencv。hwaccel … auto/videotoolbox/none。
    on_count … 区間(約 CHUNK_SEC 秒)を調べ終わるたびに、その時点の流星の数を知らせる。
    まだ調べていない区間をまたぐ流星や航空機の判定は最後に確定するので、途中の数は目安。
    """
    p = params or DetectParams()

    def on_hits(hits: list[LineHit], fps: float) -> None:
        if on_count is not None:
            on_count(len(classify(group_hits(hits, fps, p), p)[0]))

    hits, fps = detect_hits(video, p, start, end, progress, cancel, checkpoint, resume,
                            workers=workers, decoder=decoder, hwaccel=hwaccel,
                            on_hits=on_hits if on_count is not None else None)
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
        from .mask import load as load_mask

        mask = load_mask(p.mask, w, h)  # 255 = 調べる, 0 = 除外(地上風景など)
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
    noise = NoiseMap(mask, cap=3 * floor) if p.local_noise else None
    try:
        for idx, gray in frames:
            if cancel is not None and cancel():
                raise DetectionCancelled()
            cur = cv2.GaussianBlur(gray, (p.blur, p.blur), 0) if p.blur and p.blur > 1 else gray
            if prev is not None:
                diff = cv2.subtract(cur, prev)  # 増光した画素のみ残る
                if mask is not None:
                    diff = cv2.bitwise_and(diff, mask)
                factor = noise.update(cur, prev) if noise is not None else None
                sig = noise_sigma(cv2.absdiff(cur, prev), mask)
                for x1, y1, x2, y2 in detect_lines(diff, p, floor, factor, sig):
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
                on_hits: Callable[[list[LineHit], float], None] | None = None,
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

    def chunk_done() -> None:
        """区間が終わるたび: 途中経過を保存し、その時点の線分を知らせる。"""
        save()
        if on_hits is not None:
            on_hits(all_hits(), info.fps)

    if on_hits is not None and done:  # 続きからのときは、前回までの分をまず知らせる
        on_hits(all_hits(), info.fps)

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
                chunk_done()
        else:
            _run_parallel(video, p, todo, read_from, workers, dec, hwaccel, gain, done,
                          chunk_done, lambda n: report(base + n), cancel)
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


def _point_seg_dist(px: float, py: float, h: LineHit) -> float:
    dx, dy = h.x2 - h.x1, h.y2 - h.y1
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - h.x1) * dx + (py - h.y1) * dy) / L2))
    return math.hypot(px - (h.x1 + t * dx), py - (h.y1 + t * dy))


def _seg_dist(a: LineHit, b: LineHit) -> float:
    """2つの線分のいちばん近いところの距離(端点から相手の線分までの最短)。"""
    return min(_point_seg_dist(a.x1, a.y1, b), _point_seg_dist(a.x2, a.y2, b),
               _point_seg_dist(b.x1, b.y1, a), _point_seg_dist(b.x2, b.y2, a))


def group_hits(hits: list[LineHit], fps: float, p: DetectParams) -> list[MeteorEvent]:
    """時間的に近く(join_frames 以内)、位置も近い(線分どうしの最短距離が join_dist 以内)
    検出線分を1つの流星候補にまとめる。

    線分の中心どうしではなく線分どうしの最短距離で比べる。速い流星は1フレームで長く進み、
    直前に見つかった線分が短い断片だと中心が離れてしまい、1つの流星が分かれていたため。
    """
    groups: list[list[LineHit]] = []
    for h in sorted(hits, key=lambda h: h.frame):
        for g in reversed(groups):
            if h.frame - g[-1].frame > p.join_frames:
                continue
            recent = [x for x in g if h.frame - x.frame <= p.join_frames]
            if any(_seg_dist(h, x) <= p.join_dist for x in recent):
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


def parallel_light_frames(e: MeteorEvent, sep: float) -> tuple[int, int]:
    """(並んだ光の線が写ったフレーム数, 線が写ったフレーム数)。

    光跡全体の向きに対して、同じフレームの線分の中点が横に sep 以上ずれていれば、
    別々の灯火が並んで動いている(飛行機の翼端灯・衝突防止灯など)とみなす。
    流星は1本の線なので、太く写った明るい流星でもずれは小さい。
    """
    hits = e.hits
    if len(hits) < 2:
        return 0, len({h.frame for h in hits})
    ends = np.array([(h.x1, h.y1) for h in hits] + [(h.x2, h.y2) for h in hits], np.float64)
    c = ends.mean(axis=0)
    _, _, vt = np.linalg.svd(ends - c, full_matrices=False)
    nrm = np.array([-vt[0][1], vt[0][0]])
    by_frame: dict[int, list[float]] = {}
    for h in hits:
        off = float((np.array([(h.x1 + h.x2) / 2, (h.y1 + h.y2) / 2]) - c) @ nrm)
        by_frame.setdefault(h.frame, []).append(off)
    multi = sum(1 for v in by_frame.values() if max(v) - min(v) > sep)
    return multi, len(by_frame)


def looks_like_plane(e: MeteorEvent, p: DetectParams) -> bool:
    """点滅で途切れずに写った飛行機を見分ける(点滅して途切れるものは link_tracks で見つける)。

    1) 灯火が何本か並んで写っている(近くを通る飛行機)
    2) ゆっくり動く(遠くの飛行機・人工衛星)。流星はふつう1秒に数度以上動く。
       速さの基準は焦点距離に合わせた min_extent に比例させる(35mm で約 3°/秒)。
    """
    multi, nf = parallel_light_frames(e, p.lights_sep)
    if multi >= p.lights_min and multi >= p.lights_frac * nf:
        return True
    if e.n_frames >= p.slow_frames and e.duration_sec > 0:
        speed = e.extent / (e.n_frames / e.fps)
        if speed < p.slow_speed * p.min_extent:
            return True
    return False


def _axis(e: MeteorEvent) -> tuple[np.ndarray, np.ndarray] | None:
    """光跡の中心と、動いている向き(単位ベクトル)。

    2フレーム以上に写っていれば、線分の中点がフレームごとに動いた向き(短い候補では
    線分の形より確か)。1フレームだけなら線分の向き。
    """
    if not e.hits:
        return None
    mids = np.array([((h.x1 + h.x2) / 2, (h.y1 + h.y2) / 2) for h in e.hits], np.float64)
    frames = np.array([h.frame for h in e.hits], np.float64)
    c = mids.mean(axis=0)
    if len(set(frames.tolist())) >= 2:
        t = frames - frames.mean()
        v = np.array([(t @ (mids[:, 0] - c[0])), (t @ (mids[:, 1] - c[1]))]) / float(t @ t)
        n = float(np.hypot(*v))
        if n > 1e-6:
            return c, v / n
    ends = np.array([(h.x1, h.y1) for h in e.hits] + [(h.x2, h.y2) for h in e.hits], np.float64)
    _, _, vt = np.linalg.svd(ends - ends.mean(axis=0), full_matrices=False)
    return c, vt[0]


def _plane_companion(e: MeteorEvent, plane: MeteorEvent, p: DetectParams) -> bool:
    """飛行機の直前・直後に、その通り道の延長上を同じ向きに動いている候補か(灯火が途中で
    途切れて別の候補になったもの)。"""
    gap = round(p.companion_sec * plane.fps)
    after = plane.end_frame - 2 <= e.start_frame <= plane.end_frame + gap
    before = plane.start_frame - gap <= e.end_frame <= plane.start_frame + 2
    if not (after or before):  # 飛行機の直前・直後に続くものだけ(同時に別の場所を流れた流星は残す)
        return False
    a, b = _axis(plane), _axis(e)
    if a is None or b is None:
        return False
    (pc, pd), (ec, ed) = a, b
    if abs(float(pd @ ed)) < np.cos(np.radians(p.companion_angle)):
        return False
    off = ec - pc
    return abs(float(off @ np.array([-pd[1], pd[0]]))) < p.companion_dist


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
        elif p.plane_rules and looks_like_plane(e, p):
            e.reject = "plane"  # 飛行機・鳥など(並んだ光・ゆっくりした動き)
    if p.plane_rules:  # 飛行機の続き(さらにその続き…)も飛行機
        planes = [e for e in events if e.reject == "plane"]
        while planes:
            new = [e for e in events
                   if e.reject is None and any(_plane_companion(e, pl, p) for pl in planes)]
            for e in new:
                e.reject = "plane"
            planes = new
    meteors = [e for e in events if e.reject is None]
    rejected = [e for e in events if e.reject is not None]
    for i, e in enumerate(meteors, 1):
        e.id = i
    return meteors, rejected
