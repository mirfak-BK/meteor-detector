"""動画フレームから静止画を作る(比較明・平均・中央値合成)。"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import tifffile

from .i18n import T
from .video import iter_frames

Mode = Literal["max", "mean", "median", "single"]


def composite(video: Path, start: int, end: int, mode: Mode = "max") -> np.ndarray:
    """[start, end) のフレームを合成し、float32 (0-1, RGB) で返す。"""
    if mode == "single":
        end = start + 1
    acc = None
    stack: list[np.ndarray] = []
    n = 0
    for _, frame in iter_frames(video, start, end):
        if mode == "median":
            stack.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # uint8 のまま保持
            n += 1
            continue
        f = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if acc is None:
            acc = f.copy()
        elif mode == "max":
            np.maximum(acc, f, out=acc)
        else:
            acc += f
        n += 1
    if n == 0:
        raise RuntimeError(T("フレームを読めませんでした"))
    if mode == "median":
        return _median_uint8(stack)
    if mode == "mean":
        return acc / n
    return acc


def _lighten_bgr(video: Path, start: int, end: int | None, acc: np.ndarray | None = None,
                 cancel: Callable[[], bool] | None = None,
                 step: Callable[[int], None] | None = None) -> np.ndarray | None:
    """[start, end) の全フレームを acc に比較明合成する (uint8 BGR)。step(読んだ枚数) を時々呼ぶ。"""
    i = -1
    for i, (_, frame) in enumerate(iter_frames(video, start, end)):
        if acc is None:
            acc = frame.copy()
        elif acc.shape != frame.shape:
            raise ValueError(T("画面の大きさが違う動画は1枚に合成できません: {0}").format(video.name))
        else:
            cv2.max(acc, frame, dst=acc)
        if i % 24 == 0:
            if cancel is not None and cancel():
                raise InterruptedError
            if step is not None:
                step(i + 1)
    if step is not None and i >= 0:
        step(i + 1)
    return acc


def lighten(video: Path, start: int, end: int,
            cancel: Callable[[], bool] | None = None) -> np.ndarray:
    """[start, end) の全フレームの比較明合成 (float32 0-1, RGB)。

    長い範囲でも速いよう、8bit のまま最大値を取る(比較明は 8bit でも結果は同じ)。
    """
    acc = _lighten_bgr(video, start, end, cancel=cancel)
    if acc is None:
        raise RuntimeError(T("フレームを読めませんでした"))
    return cv2.cvtColor(acc, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def free_name(path: Path) -> Path:
    """path が既にあれば _2, _3 … を付けた、まだ無い名前。"""
    if not path.exists():
        return path
    n = 2
    while (p := path.with_name(f"{path.stem}_{n}{path.suffix}")).exists():
        n += 1
    return p


STACK_MODES = ("max", "mean", "median")
STACK_SUFFIX = {"max": "lighten", "mean": "mean", "median": "median"}
MEDIAN_MAX_FRAMES = 100  # 中央値に使う最大枚数(多いときは等間隔に選ぶ)
MEDIAN_RAM_LIMIT = 1 << 30  # 中央値のフレームがこれより大きければディスク(一時ファイル)に置く


class _Stacker:
    """フレームを1枚ずつ受け取って合成する (uint8 BGR を受け取り、float32 RGB 0-1 を返す)。"""

    def __init__(self, mode: str, n_frames: int, tmpdir: Path | None = None):
        self.mode = mode
        self.acc: np.ndarray | None = None
        self.n = 0
        self.keep: set[int] | None = None  # 中央値に使うフレームの通し番号
        if mode == "median" and n_frames > MEDIAN_MAX_FRAMES:
            self.keep = set(np.linspace(0, n_frames - 1, MEDIAN_MAX_FRAMES).round().astype(int).tolist())
        self.n_keep = n_frames if self.keep is None else len(self.keep)
        self.tmpdir = tmpdir
        self.store: np.ndarray | None = None
        self.seen = 0

    def add(self, frame: np.ndarray, name: str) -> None:
        k = self.seen
        self.seen += 1
        if self.acc is not None and self.acc.shape[:2] != frame.shape[:2] \
                or self.store is not None and self.store.shape[1:3] != frame.shape[:2]:
            raise ValueError(T("画面の大きさが違う動画は1枚に合成できません: {0}").format(name))
        if self.mode == "max":
            if self.acc is None:
                self.acc = frame.copy()
            else:
                cv2.max(self.acc, frame, dst=self.acc)
        elif self.mode == "mean":
            if self.acc is None:
                self.acc = np.zeros(frame.shape, np.float64)
            self.acc += frame
        else:
            if self.keep is not None and k not in self.keep:
                return
            if self.store is None:
                shape = (self.n_keep, *frame.shape)
                if np.prod(shape) > MEDIAN_RAM_LIMIT and self.tmpdir is not None:
                    fd, name_ = tempfile.mkstemp(suffix=".median.part", dir=self.tmpdir)
                    os.close(fd)
                    self._tmpfile = Path(name_)
                    self.store = np.lib.format.open_memmap(self._tmpfile, "w+", np.uint8, shape)
                else:
                    self.store = np.empty(shape, np.uint8)
            if self.n >= self.n_keep:
                return
            self.store[self.n] = frame
        self.n += 1

    def result(self) -> np.ndarray:
        if self.n == 0:
            raise RuntimeError(T("フレームを読めませんでした"))
        try:
            if self.mode == "max":
                out = self.acc.astype(np.float32) / 255.0
            elif self.mode == "mean":
                out = (self.acc / (self.n * 255.0)).astype(np.float32)
            else:
                arr = self.store[: self.n]
                out = np.empty(arr.shape[1:], np.float32)
                rows = max(1, (256 << 20) // max(1, arr.shape[0] * arr.shape[2] * arr.shape[3]))
                for r in range(0, arr.shape[1], rows):
                    out[r:r + rows] = np.median(arr[:, r:r + rows], axis=0)
                out /= 255.0
            return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        finally:
            self.close()

    def close(self) -> None:
        self.acc = None
        self.store = None
        tmp = getattr(self, "_tmpfile", None)
        if tmp is not None:
            tmp.unlink(missing_ok=True)
            self._tmpfile = None


def _spans(files: list[Path], start_sec: float | None,
           end_sec: float | None) -> list[tuple[Path, int, int, float]]:
    from .video import probe

    spans = []
    for f in files:
        info = probe(f)
        f0 = max(0, round((start_sec or 0.0) * info.fps))
        f1 = info.frame_count if end_sec is None else min(info.frame_count, round(end_sec * info.fps))
        if f1 <= f0:
            raise ValueError(T("指定した範囲にフレームがありません: {0}").format(f.name))
        spans.append((f, f0, f1, info.fps))
    return spans


def _save_new(img: np.ndarray, out: Path) -> Path:
    """上書きせず(同じ名前があれば _2 など)、書き終わってから名前を付けて保存する。"""
    out = free_name(out)
    part = out.with_name(f"{out.stem}.part{out.suffix}")
    try:
        save_image(img, part)
        part.replace(out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return out


def stack_videos(files: list[Path], outdir: Path, fmt: str = "tif", together: bool = False,
                 start_sec: float | None = None, end_sec: float | None = None,
                 progress: Callable[[int, int, str], None] | None = None,
                 cancel: Callable[[], bool] | None = None, mode: str = "max") -> list[Path]:
    """動画の全フレーム(start_sec〜end_sec の範囲)を合成して静止画を保存する。

    mode … "max" 比較明 / "mean" 平均 / "median" 中央値(多いときは等間隔に最大 100 枚)
    together=False … 動画ごとに1枚 (<動画名>_lighten.tif など)
    together=True  … 全部の動画を1枚に (<最初の動画名>_ほかN本_lighten.tif。画面の大きさがそろっていること)
    既にある名前には上書きせず _2 などを付ける。保存したファイルを返す。
    """
    if mode not in STACK_MODES:
        raise ValueError(mode)
    spans = _spans(files, start_sec, end_sec)
    total = sum(f1 - f0 for _, f0, f1, _ in spans)
    suffix = STACK_SUFFIX[mode]
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    done = 0
    st = _Stacker(mode, total, outdir) if together else None
    try:
        for k, (f, f0, f1, _) in enumerate(spans):
            cur = st or _Stacker(mode, f1 - f0, outdir)
            msg = T("{0} を合成中… ({1}/{2})").format(f.name, k + 1, len(spans))
            try:
                i = 0
                for i, (_, frame) in enumerate(iter_frames(f, f0, f1), 1):
                    cur.add(frame, f.name)
                    if i % 24 == 0:
                        if cancel is not None and cancel():
                            raise InterruptedError
                        if progress is not None:
                            progress(done + i, total, msg)
                if i == 0:
                    raise RuntimeError(T("フレームを読めませんでした: {0}").format(f.name))
                done += f1 - f0
                if progress is not None:
                    progress(done, total, msg)
                if st is None:
                    written.append(_save_new(cur.result(), outdir / f"{f.stem}_{suffix}.{fmt}"))
            finally:
                if st is None:
                    cur.close()
        if st is not None:
            first = spans[0][0].stem
            name = f"{first}_{suffix}" if len(spans) == 1 \
                else T("{0}_ほか{1}本_{2}").format(first, len(spans) - 1, suffix)
            written.append(_save_new(st.result(), outdir / f"{name}.{fmt}"))
    finally:
        if st is not None:
            st.close()
    return written


def parse_times(text: str) -> list[float]:
    """「0:05, 0:07.5 1:02:03」のような時刻の並びを秒のリストにする。"""
    out = []
    for tok in text.replace("、", ",").replace(",", " ").split():
        parts = tok.split(":")
        if len(parts) > 3:
            raise ValueError(tok)
        sec = 0.0
        for p in parts:
            sec = sec * 60 + float(p)
        if sec < 0:
            raise ValueError(tok)
        out.append(sec)
    return out


def extract_frames(files: list[Path], outdir: Path | None, fmt: str = "tif",
                   start_sec: float | None = None, end_sec: float | None = None, every: int = 1,
                   times: list[float] | None = None,
                   progress: Callable[[int, int, str], None] | None = None,
                   cancel: Callable[[], bool] | None = None) -> list[Path]:
    """動画のフレームを1枚ずつ静止画として保存する。

    times を渡せばその時刻(秒)のフレーム、無ければ start_sec〜end_sec の範囲から every フレームごと。
    outdir が None なら動画と同じフォルダの「<動画名>_frames」へ。
    名前は <動画名>_f<フレーム番号>.tif。既にある名前には上書きせず _2 などを付ける。
    """
    from .video import probe

    every = max(1, int(every))
    plans = []
    for f in files:
        info = probe(f)
        if times:
            idx = sorted({round(t * info.fps) for t in times if round(t * info.fps) < info.frame_count})
        else:
            f0 = max(0, round((start_sec or 0.0) * info.fps))
            f1 = info.frame_count if end_sec is None else min(info.frame_count, round(end_sec * info.fps))
            idx = list(range(f0, f1, every))
        if not idx:
            raise ValueError(T("指定した範囲にフレームがありません: {0}").format(f.name))
        plans.append((f, idx))
    total = sum(len(idx) for _, idx in plans)
    written: list[Path] = []
    done = 0
    for k, (f, idx) in enumerate(plans):
        d = outdir if outdir is not None else f.parent / f"{f.stem}_frames"
        d.mkdir(parents=True, exist_ok=True)
        msg = T("{0} から取り出し中… ({1}/{2})").format(f.name, k + 1, len(plans))
        want = set(idx)
        # 間が空いているときは1枚ずつ飛んで読み、詰まっているときは続けて読む
        runs = [(i, i + 1) for i in idx] if times or every >= 48 else [(idx[0], idx[-1] + 1)]
        for a, b in runs:
            for n, frame in iter_frames(f, a, b):
                if n not in want:
                    continue
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                written.append(_save_new(img, d / f"{f.stem}_f{n:06d}.{fmt}"))
                done += 1
                if cancel is not None and cancel():
                    raise InterruptedError
                if progress is not None:
                    progress(done, total, msg)
    return written


def _median_uint8(frames: list[np.ndarray], rows: int = 128) -> np.ndarray:
    """4K でもメモリを食わないよう、行ブロックごとに中央値を取る。"""
    arr = np.stack(frames)  # (枚数, 高さ, 幅, 3) の uint8
    out = np.empty(arr.shape[1:], np.float32)
    for r in range(0, arr.shape[1], rows):
        out[r:r + rows] = np.median(arr[:, r:r + rows], axis=0)
    return out / 255.0


def meteor_over_background(video: Path, start: int, end: int, bg_frames: int = 24) -> np.ndarray:
    """流星区間の比較明合成を、直前区間の中央値背景(ノイズ低減)に重ねる。"""
    bg_start = max(0, start - bg_frames)
    bg = composite(video, bg_start, max(bg_start + 1, start), "median")
    fg = composite(video, start, end, "max")
    return np.maximum(bg, fg)


def save_image(img: np.ndarray, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    img = np.clip(img, 0.0, 1.0)
    if out.suffix.lower() in (".tif", ".tiff"):
        tifffile.imwrite(out, (img * 65535).round().astype(np.uint16), photometric="rgb")
    else:
        bgr = cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out), bgr)
    return out
