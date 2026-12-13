"""合成動画(星+ノイズ+流星1本)で検出と静止画作成を確認する。"""

from pathlib import Path

import cv2
import numpy as np

from meteor_detector.detect import DetectParams, classify, detect
from meteor_detector.models import MeteorEvent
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
    events, _ = detect(v, DetectParams(scale=1.0))
    assert len(events) == 1
    e = events[0]
    assert 14 <= e.start_frame <= 16 and 18 <= e.end_frame <= 21


def test_composite_max(tmp_path):
    v = tmp_path / "synthetic.avi"
    make_video(v)
    img = composite(v, 15, 20, "max")
    assert img.shape == (360, 640, 3) and img.max() > 0.8


def _ev(frame, x, y, w=30, h=30, n=1, fps=24.0):
    return MeteorEvent(id=0, start_frame=frame, end_frame=frame + n - 1, fps=fps,
                       bbox=(x, y, w, h), peak_brightness=50.0)


def test_classify_rejects_blinking_aircraft_keeps_meteor():
    p = DetectParams()
    # 航空機: 0.5秒ごとに点滅しながら 60px/秒 で右へ移動 (12回)
    plane = [_ev(12 * i, 1000 + 30 * i, 100) for i in range(12)]
    meteor = _ev(60, 300, 800, w=200, h=150, n=10)
    noise = _ev(90, 2000, 700, w=40, h=16)
    meteors, rejected = classify(plane + [meteor, noise], p)
    assert [m.bbox for m in meteors] == [meteor.bbox]
    assert sum(e.reject == "track" for e in rejected) == 12
    assert noise.reject == "noise"


def test_classify_rejects_long_trail():
    meteors, rejected = classify([_ev(0, 100, 100, w=600, h=50, n=24 * 5)], DetectParams())
    assert not meteors and rejected[0].reject == "long"
