"""動画フレームから静止画を作る(比較明・平均・中央値合成)。"""

from __future__ import annotations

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
