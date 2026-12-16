"""動画フレームから静止画を作る(比較明・平均・中央値合成)。"""

from __future__ import annotations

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


def stack_videos(files: list[Path], outdir: Path, fmt: str = "tif", together: bool = False,
                 start_sec: float | None = None, end_sec: float | None = None,
                 progress: Callable[[int, int, str], None] | None = None,
                 cancel: Callable[[], bool] | None = None) -> list[Path]:
    """動画の全フレーム(start_sec〜end_sec の範囲)を比較明合成して静止画を保存する。

    together=False … 動画ごとに1枚 (<動画名>_lighten.tif)
    together=True  … 全部の動画を1枚に (<最初の動画名>_ほかN本_lighten.tif。画面の大きさがそろっていること)
    既にある名前には上書きせず _2 などを付ける。保存したファイルを返す。
    """
    from .video import probe

    spans = []
    for f in files:
        info = probe(f)
        f0 = max(0, round((start_sec or 0.0) * info.fps))
        f1 = info.frame_count if end_sec is None else min(info.frame_count, round(end_sec * info.fps))
        if f1 <= f0:
            raise ValueError(T("指定した範囲にフレームがありません: {0}").format(f.name))
        spans.append((f, f0, f1))
    total = sum(f1 - f0 for _, f0, f1 in spans)
    done = 0
    outdir.mkdir(parents=True, exist_ok=True)

    def save(acc: np.ndarray, name: str) -> Path:
        out = free_name(outdir / f"{name}.{fmt}")
        part = out.with_name(f"{out.stem}.part{out.suffix}")
        try:
            save_image(cv2.cvtColor(acc, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, part)
            part.replace(out)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        return out

    written: list[Path] = []
    acc = None
    for k, (f, f0, f1) in enumerate(spans):
        def step(i: int, f=f, k=k, base=done) -> None:
            if progress is not None:
                progress(base + i, total, T("{0} を合成中… ({1}/{2})").format(f.name, k + 1, len(spans)))

        cur = _lighten_bgr(f, f0, f1, acc if together else None, cancel=cancel, step=step)
        done += f1 - f0
        if cur is None:
            raise RuntimeError(T("フレームを読めませんでした: {0}").format(f.name))
        if together:
            acc = cur
        else:
            written.append(save(cur, f"{f.stem}_lighten"))
    if together and acc is not None:
        first = spans[0][0].stem
        name = f"{first}_lighten" if len(spans) == 1 else T("{0}_ほか{1}本_lighten").format(first, len(spans) - 1)
        written.append(save(acc, name))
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
