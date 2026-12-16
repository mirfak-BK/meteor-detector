"""撮影時刻などの文字を画像に描く(動画フレーム・静止画 共通)。

ふだんは下部中央に描き、流星と重なるときは重ならない位置(左下・右下・上部…)へ移す。

ffmpeg の drawtext フィルタは Homebrew 版などに含まれないことがあるため使わず、
Pillow で文字を描いて OpenCV/numpy で合成する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .i18n import T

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
    box: np.ndarray   # 帯の不透明度 float32 (高さ, 幅, 1) 0〜1
    text: np.ndarray  # 文字の不透明度 float32 (高さ, 幅, 1) 0〜1


# 時刻を置く位置の候補(この順に、流星と重ならないものを選ぶ)
POSITIONS = ("bottom", "bottom-left", "bottom-right", "top", "top-left", "top-right")


def _layout(text: str, width: int, height: int, font: str | None, pos: str = "bottom"):
    """文字の大きさと描く位置。(フォント, 文字の範囲, 余白, x0, y0, 帯の幅, 帯の高さ)"""
    from PIL import Image, ImageDraw

    size = max(16, round(height * 0.032))
    f = _font(font, size)
    l, t, r, b = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=f)
    pad = round(size * 0.35)
    bw, bh = (r - l) + 2 * pad, (b - t) + 2 * pad
    side = round(width * 0.03)
    if pos.endswith("left"):
        x0 = side
    elif pos.endswith("right"):
        x0 = width - side - bw
    else:
        x0 = (width - bw) // 2
    if pos.startswith("top"):
        y0 = round(height * 0.04)
    else:
        y0 = int(height - (b - t) - height * 0.04) - pad
    x0, y0 = max(0, x0), max(0, y0)
    return f, (l, t), pad, x0, y0, min(bw, width - x0), min(bh, height - y0)


def render(text: str, width: int, height: int, font: str | None = None,
           pos: str = "bottom") -> Stamp:
    from PIL import Image, ImageDraw

    f, (l, t), pad, x0, y0, bw, bh = _layout(text, width, height, font, pos)
    img = Image.new("L", (bw, bh), 0)
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=f, fill=255)
    txt = np.asarray(img, np.float32)[..., None] / 255.0
    box = np.full_like(txt, BOX_ALPHA)
    return Stamp(x0, y0, box, txt)


def choose_position(text: str, width: int, height: int, points: np.ndarray,
                    font: str | None = None) -> str:
    """時刻の帯(少し広げた範囲)に入る点 points (N, 2) が最も少ない位置。0 個なら候補順で最初のもの。"""
    if len(points) == 0:
        return POSITIONS[0]
    m = round(height * 0.02)
    best, best_n = POSITIONS[0], None
    for pos in POSITIONS:
        _, _, _, x0, y0, bw, bh = _layout(text, width, height, font, pos)
        inside = ((points[:, 0] >= x0 - m) & (points[:, 0] <= x0 + bw + m)
                  & (points[:, 1] >= y0 - m) & (points[:, 1] <= y0 + bh + m))
        n = int(inside.sum())
        if n == 0:
            return pos
        if best_n is None or n < best_n:
            best, best_n = pos, n
    return best


def avoid_points(bbox: tuple[int, int, int, int], segments: list[tuple[float, float, float, float]],
                 ends: tuple[tuple[float, float], tuple[float, float]] | None,
                 width: int, height: int, box: dict | None = None) -> np.ndarray:
    """時刻と重ねたくない点: 流星の線分の上の点と、枠を描くならその枠の上の点。"""
    pts = []
    if ends is not None:  # 始点〜終点の全体(途中で検出が途切れた部分も)
        segments = [*segments, (*ends[0], *ends[1])]
    for x1, y1, x2, y2 in segments:
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 4))
        t = np.linspace(0, 1, n)
        pts.append(np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], 1))
    if not segments:  # 線分が無ければ範囲の四角
        x, y, bw, bh = bbox
        gx, gy = np.meshgrid(np.linspace(x, x + bw, 12), np.linspace(y, y + bh, 12))
        pts.append(np.stack([gx.ravel(), gy.ravel()], 1))
    if box is not None:
        g = highlight_shape(bbox, ends, width, height, box.get("shape", "ellipse"),
                            int(box.get("thickness", 0)))
        if g["shape"] == "rect":
            x0, y0, x1, y1 = g["rect"]
            t = np.linspace(0, 1, 50)
            pts += [np.stack([x0 + (x1 - x0) * t, np.full_like(t, yv)], 1) for yv in (y0, y1)]
            pts += [np.stack([np.full_like(t, xv), y0 + (y1 - y0) * t], 1) for xv in (x0, x1)]
        else:
            (cx, cy), (a, b), ang = g["center"], g["axes"], g["angle"]
            th = np.linspace(0, 2 * math.pi, 180)
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            ex, ey = a * np.cos(th), b * np.sin(th)
            pts.append(np.stack([cx + ex * c - ey * s, cy + ex * s + ey * c], 1))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def apply_uint8(frame: np.ndarray, text: str, font: str | None = None,
                pos: str = "bottom") -> np.ndarray:
    """uint8 BGR/RGB フレームに描く(その場で書き換えて返す)。"""
    h, w = frame.shape[:2]
    s = render(text, w, h, font, pos)
    bh, bw = s.text.shape[:2]
    roi = frame[s.y0:s.y0 + bh, s.x0:s.x0 + bw].astype(np.float32)
    roi = roi * (1.0 - s.box)
    roi = roi * (1.0 - s.text) + 255.0 * s.text
    frame[s.y0:s.y0 + bh, s.x0:s.x0 + bw] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)
    return frame


def apply_float(img: np.ndarray, text: str, font: str | None = None,
                pos: str = "bottom") -> np.ndarray:
    """float (0..1) RGB 画像に描く(コピーを返す)。"""
    out = img.copy()
    h, w = out.shape[:2]
    s = render(text, w, h, font, pos)
    bh, bw = s.text.shape[:2]
    roi = out[s.y0:s.y0 + bh, s.x0:s.x0 + bw] * (1.0 - s.box)
    out[s.y0:s.y0 + bh, s.x0:s.x0 + bw] = roi * (1.0 - s.text) + s.text
    return out


# ---------------------------------------------------------------- 流星を囲む枠
DEFAULT_BOX_COLOR = "#FFD200"


def parse_color(color: str | tuple) -> tuple[float, float, float]:
    """'#RRGGBB' または (r, g, b) 0-255 → RGB 0..1。"""
    if isinstance(color, str):
        c = color.lstrip("#")
        if len(c) != 6:
            raise ValueError(T("色は #RRGGBB で指定してください: {0}").format(color))
        return tuple(int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    return tuple(v / 255.0 for v in color)  # type: ignore[return-value]


def box_geometry(bbox: tuple[int, int, int, int], width: int, height: int,
                 thickness: int = 0) -> tuple[int, int, int, int, int]:
    """流星の範囲 bbox (x, y, w, h) を少し広げた枠 (x0, y0, x1, y1, 線の太さ)。thickness=0 は自動。"""
    x, y, bw, bh = bbox
    t = thickness if thickness > 0 else max(2, round(height * 0.003))
    pad = max(round(height * 0.012), int(0.15 * max(bw, bh))) + t
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width - 1, x + bw + pad), min(height - 1, y + bh + pad)
    return x0, y0, x1, y1, t


def ellipse_geometry(p1: tuple[float, float], p2: tuple[float, float], height: int,
                     thickness: int = 0) -> tuple[tuple[float, float], tuple[float, float], float, int]:
    """始点 p1・終点 p2 を囲む、流星の向きに沿った楕円 (中心, (長半径, 短半径), 角度[度], 線の太さ)。"""
    t = thickness if thickness > 0 else max(2, round(height * 0.003))
    margin = max(round(height * 0.02), 12) + t
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    half = math.hypot(dx, dy) / 2
    a = half + margin            # 端点の外側に余白
    b = max(margin, a * 0.28)    # 細長すぎないように
    center = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
    return center, (a, b), math.degrees(math.atan2(dy, dx)), t


def highlight_shape(bbox: tuple[int, int, int, int],
                    ends: tuple[tuple[float, float], tuple[float, float]] | None,
                    width: int, height: int, shape: str = "ellipse", thickness: int = 0) -> dict:
    """描く形を決める。楕円は始点・終点が分かればその向きに、分からなければ bbox を囲む楕円。"""
    if shape == "rect":
        x0, y0, x1, y1, t = box_geometry(bbox, width, height, thickness)
        return {"shape": "rect", "rect": (x0, y0, x1, y1), "thickness": t}
    if ends is None:
        # 向きが分からないときは、範囲 bbox 全体を囲む楕円(四角の外接楕円 + 余白)
        x, y, bw, bh = bbox
        t = thickness if thickness > 0 else max(2, round(height * 0.003))
        margin = max(round(height * 0.02), 12) + t
        axes = (bw / 2 * math.sqrt(2) + margin, bh / 2 * math.sqrt(2) + margin)
        return {"shape": "ellipse", "center": (x + bw / 2, y + bh / 2), "axes": axes,
                "angle": 0.0, "thickness": t}
    center, axes, angle, t = ellipse_geometry(ends[0], ends[1], height, thickness)
    return {"shape": "ellipse", "center": center, "axes": axes, "angle": angle, "thickness": t}


def draw_highlight_float(img: np.ndarray, bbox: tuple[int, int, int, int],
                         ends: tuple[tuple[float, float], tuple[float, float]] | None = None,
                         color: str | tuple = DEFAULT_BOX_COLOR, opacity: float = 0.8,
                         thickness: int = 0, shape: str = "ellipse") -> np.ndarray:
    """float (0..1) RGB 画像に、流星を囲む楕円(または四角)を半透明で描く(コピーを返す)。"""
    import cv2

    h, w = img.shape[:2]
    g = highlight_shape(bbox, ends, w, h, shape, thickness)
    t = g["thickness"]
    if g["shape"] == "rect":
        x0, y0, x1, y1 = g["rect"]
    else:
        (cx, cy), (a, b), ang = g["center"], g["axes"], g["angle"]
        r = max(a, b)
        x0, y0, x1, y1 = int(cx - r), int(cy - r), int(cx + r) + 1, int(cy + r) + 1
    m = t + 2
    ya, yb = max(0, y0 - m), min(h, y1 + m + 1)
    xa, xb = max(0, x0 - m), min(w, x1 + m + 1)
    if ya >= yb or xa >= xb:
        return img.copy()
    mask = np.zeros((yb - ya, xb - xa), np.uint8)
    if g["shape"] == "rect":
        cv2.rectangle(mask, (x0 - xa, y0 - ya), (x1 - xa, y1 - ya), 255, t, cv2.LINE_AA)
    else:
        sh = 4  # 1/16 px 精度で描く
        c = (round((cx - xa) * 2 ** sh), round((cy - ya) * 2 ** sh))
        ax = (round(a * 2 ** sh), round(b * 2 ** sh))
        cv2.ellipse(mask, c, ax, ang, 0, 360, 255, t, cv2.LINE_AA, sh)
    al = mask.astype(np.float32)[..., None] * (float(np.clip(opacity, 0, 1)) / 255.0)
    out = img.copy()
    roi = out[ya:yb, xa:xb]
    out[ya:yb, xa:xb] = roi * (1.0 - al) + np.asarray(parse_color(color), np.float32) * al
    return out


def draw_box_float(img: np.ndarray, bbox: tuple[int, int, int, int],
                   color: str | tuple = DEFAULT_BOX_COLOR, opacity: float = 0.8,
                   thickness: int = 0) -> np.ndarray:
    """四角い枠(互換用)。"""
    return draw_highlight_float(img, bbox, None, color, opacity, thickness, shape="rect")
