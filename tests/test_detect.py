"""合成動画(星+ノイズ+流星1本)で検出と静止画作成を確認する。"""

from pathlib import Path

import cv2
import numpy as np

from meteor_detector.detect import DetectParams, detect
from meteor_detector.still import composite


def make_video(path: Path, n=40, w=640, h=360, meteor=range(15, 20)) -> None:
    rng = np.random.default_rng(0)
    stars = np.zeros((h, w), np.uint8)
    for _ in range(200):
        cv2.circle(stars, (int(rng.integers(w)), int(rng.integers(h))), 1, 200, -1)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    for i in range(n):
        f = stars.astype(np.int16) + rng.normal(10, 3, (h, w)).astype(np.int16)
        if i in meteor:
            k = i - meteor.start
            x0, y0 = 100 + k * 60, 80 + k * 30
            cv2.line(f, (x0, y0), (x0 + 60, y0 + 30), 230, 2)
        f = np.clip(f, 0, 255).astype(np.uint8)
        vw.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    vw.release()


def test_detect_single_meteor(tmp_path):
    v = tmp_path / "synthetic.avi"
    make_video(v)
    events = detect(v, DetectParams(scale=1.0))
    assert len(events) == 1
    e = events[0]
    assert 14 <= e.start_frame <= 16 and 18 <= e.end_frame <= 21


def test_composite_max(tmp_path):
    v = tmp_path / "synthetic.avi"
    make_video(v)
    img = composite(v, 15, 20, "max")
    assert img.shape == (360, 640, 3) and img.max() > 0.8
