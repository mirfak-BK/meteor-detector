"""動画フレームから静止画を作る(比較明・平均・中央値合成)。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import tifffile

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
        f = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if mode == "median":
            stack.append(f)
        elif acc is None:
            acc = f.copy()
        elif mode == "max":
            np.maximum(acc, f, out=acc)
        else:
            acc += f
        n += 1
    if n == 0:
        raise RuntimeError("フレームを読めませんでした")
    if mode == "median":
        return np.median(np.stack(stack), axis=0).astype(np.float32)
    if mode == "mean":
        return acc / n
    return acc


def meteor_over_background(video: Path, start: int, end: int, bg_frames: int = 30) -> np.ndarray:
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
