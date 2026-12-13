"""撮影時刻などの文字を画像の下部中央に描く(動画フレーム・静止画 共通)。

ffmpeg の drawtext フィルタは Homebrew 版などに含まれないことがあるため使わず、
Pillow で文字を描いて OpenCV/numpy で合成する。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

# 等幅フォント候補(数字の幅が揃い、時刻表示が揺れない)
FONT_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Monaco.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]
BOX_ALPHA = 0.45


def find_font() -> str | None:
    return next((f for f in FONT_CANDIDATES if Path(f).is_file()), None)


@lru_cache(maxsize=8)
def _font(path: str | None, size: int):
    from PIL import ImageFont

    try:
        return ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)
    except OSError:
        return ImageFont.load_default(size=size)


@dataclass
class Stamp:
    """描画位置 (x0, y0) と、帯・文字の不透明度マスク(帯の大きさ)。"""

    x0: int
    y0: int
    box: np.ndarray   # float32 (h, w, 1)  0..1
    text: np.ndarray  # float32 (h, w, 1)  0..1


def render(text: str, width: int, height: int, font: str | None = None) -> Stamp:
    from PIL import Image, ImageDraw

    size = max(16, round(height * 0.032))
    f = _font(font, size)
    l, t, r, b = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=f)
    pad = round(size * 0.35)
    bw, bh = (r - l) + 2 * pad, (b - t) + 2 * pad
    x0 = max(0, (width - bw) // 2)
    y0 = max(0, int(height - (b - t) - height * 0.04) - pad)
    bw, bh = min(bw, width - x0), min(bh, height - y0)
    img = Image.new("L", (bw, bh), 0)
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=f, fill=255)
    txt = np.asarray(img, np.float32)[..., None] / 255.0
    box = np.full_like(txt, BOX_ALPHA)
    return Stamp(x0, y0, box, txt)


def apply_uint8(frame: np.ndarray, text: str, font: str | None = None) -> np.ndarray:
    """uint8 BGR/RGB フレームに描く(その場で書き換えて返す)。"""
    h, w = frame.shape[:2]
    s = render(text, w, h, font)
    bh, bw = s.text.shape[:2]
    roi = frame[s.y0:s.y0 + bh, s.x0:s.x0 + bw].astype(np.float32)
    roi = roi * (1.0 - s.box)
    roi = roi * (1.0 - s.text) + 255.0 * s.text
    frame[s.y0:s.y0 + bh, s.x0:s.x0 + bw] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)
    return frame


def apply_float(img: np.ndarray, text: str, font: str | None = None) -> np.ndarray:
    """float (0..1) RGB 画像に描く(コピーを返す)。"""
    out = img.copy()
    h, w = out.shape[:2]
    s = render(text, w, h, font)
    bh, bw = s.text.shape[:2]
    roi = out[s.y0:s.y0 + bh, s.x0:s.x0 + bw] * (1.0 - s.box)
    out[s.y0:s.y0 + bh, s.x0:s.x0 + bw] = roi * (1.0 - s.text) + s.text
    return out
