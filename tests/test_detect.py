"""合成動画(星+ノイズ+流星1本)で検出と静止画作成を確認する。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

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


def test_sony_sidecar_xml(tmp_path):
    from meteor_detector.meta import load_meta

    v = tmp_path / "C0085.MP4"
    v.write_bytes(b"")
    (tmp_path / "C0085M01.XML").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<NonRealTimeMeta xmlns="urn:schemas-professionalDisc:nonRealTimeMeta:ver.2.20">'
        '<Duration value="61668"/><LtcChangeTable tcFps="24" halfStep="false">'
        '<LtcChange frameCount="0" value="00214202" status="increment"/></LtcChangeTable>'
        '<CreationDate value="2026-12-12T22:41:50+09:00"/>'
        '<Device manufacturer="Sony" modelName="ZV-E1"/></NonRealTimeMeta>',
        encoding="utf-8")
    m = load_meta(v)
    assert m.tz_label == "JST" and m.model == "ZV-E1"
    assert m.timecode_start == "02:42:21:00"
    assert m.time_at(184.184).strftime("%H:%M:%S.%f")[:11] == "22:44:54.18"


def test_clock_offset_from_true_time():
    from datetime import datetime

    from meteor_detector.meta import ClipMeta, parse_true_time

    m = ClipMeta(xml=None, start=datetime.fromisoformat("2026-12-12T22:41:50+09:00"))
    # 動画 184.184 秒 (カメラ 22:44:54.184) の正しい時刻が 22:45:06.50 → +12.316 秒
    off = m.set_offset_from_true_time(184.184, "22:45:06.50")
    assert abs(off - 12.316) < 1e-6
    assert m.format_time(184.184) == "2026-12-12 22:45:06.50 JST"
    # 日付省略で日付またぎ: 23:59:59 付近に対して 00:00:05 は翌日
    near = datetime.fromisoformat("2026-12-12T23:59:59+09:00")
    assert parse_true_time("00:00:05", near).day == 13


def test_batch_helpers(tmp_path):
    from datetime import datetime

    from meteor_detector.batch import find_videos, is_camera_card_path, output_dir
    from meteor_detector.meta import ClipMeta

    clip = tmp_path / "PRIVATE" / "M4ROOT" / "CLIP"
    clip.mkdir(parents=True)
    for name in ("C0084.MP4", "C0085.MP4", "._C0085.MP4", "C0085M01.XML"):
        (clip / name).write_bytes(b"x")
    assert [v.name for v in find_videos([tmp_path])] == ["C0084.MP4", "C0085.MP4"]
    assert is_camera_card_path(clip)
    assert not is_camera_card_path(tmp_path / "out")
    m = ClipMeta(xml=None, start=datetime.fromisoformat("2026-12-12T22:41:50+09:00"))
    assert output_dir(tmp_path, clip / "C0085.MP4", m).name == "20261212_C0085"
    assert output_dir(tmp_path, clip / "C0085.MP4", None).name == "C0085"


def test_stamp_draws_text_in_bottom_band():
    from meteor_detector import stamp

    frame = np.full((2160, 3840, 3), 80, np.uint8)
    stamp.apply_uint8(frame, "2026-12-12 22:44:54.18 JST", stamp.find_font())
    band, top = frame[1900:2100], frame[:1500]
    assert band.max() > 200 and band.min() < 60   # 白い文字と暗い帯
    assert (top == 80).all()                      # 上部は変化なし


def test_combined_clip_and_digest(tmp_path):
    import shutil
    import subprocess

    import pytest

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg がありません")
    from meteor_detector.extract import digest_segments, export_event, make_digest

    v = tmp_path / "C0001.avi"
    make_video(v)  # 30fps, 40フレーム, 流星はフレーム15-19
    ev = MeteorEvent(id=1, start_frame=15, end_frame=19, fps=30.0, bbox=(100, 80, 300, 150),
                     peak_brightness=50.0)
    files = export_event(v, ev, tmp_path, clip=True, still=False, combined=True, still_sec=0.5,
                         pre=0.2, post=0.2, timestamp=False)
    names = sorted(f.name for f in files)
    assert names == ["C0001_meteor001.mp4", "C0001_meteor001_combined.mp4"]

    def frames(p):
        r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(p)],
                           capture_output=True, text=True, check=True)
        return int(r.stdout.strip())

    clip, comb = (tmp_path / n for n in names)
    assert frames(comb) == frames(clip) + 15  # 0.5秒 × 30fps の静止画が先頭に付く
    segs = digest_segments(files)
    assert segs == [comb]
    dig = make_digest(segs * 2, tmp_path / "C0001_all_meteors.mp4")
    assert frames(dig) == 2 * frames(comb)


def test_audio_on_off(tmp_path):
    import shutil
    import subprocess

    import pytest

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg がありません")
    from datetime import datetime

    from meteor_detector.extract import export_event
    from meteor_detector.meta import ClipMeta

    v = tmp_path / "C0002.mp4"  # 音声付き(Sony と同じ PCM)の合成動画
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=320x180:r=30:d=2", "-f", "lavfi", "-i",
                    "sine=f=440:d=2", "-c:v", "libx264", "-c:a", "pcm_s16be", "-shortest",
                    str(v.with_suffix(".mov"))], check=True)
    v = v.with_suffix(".mov")
    ev = MeteorEvent(id=1, start_frame=20, end_frame=25, fps=30.0, bbox=(10, 10, 100, 50),
                     peak_brightness=50.0)
    meta = ClipMeta(xml=None, start=datetime.fromisoformat("2026-12-12T22:41:50+09:00"))

    def streams(p):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                            "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True)
        return sorted(r.stdout.split())

    for audio, expect in ((True, ["audio", "video"]), (False, ["video"])):
        out = tmp_path / ("on" if audio else "off")
        for m in (None, meta):  # 時刻なし(ffmpeg直接) / 時刻あり(フレーム描画)
            files = export_event(v, ev, out, clip=True, still=False, combined=m is not None,
                                 still_sec=0.3, meta=m, audio=audio)
            for f in files:
                assert streams(f) == expect, (f.name, audio)
    # 静止画 → 動画: 音声は静止画の分だけ遅れ、動画と同じ長さで終わる(apad を無限にしない)
    comb = tmp_path / "on" / "C0002_meteor001_combined.mp4"

    def dur(kind):
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", kind, "-show_entries",
                            "stream=duration", "-of", "csv=p=0", str(comb)],
                           capture_output=True, text=True, check=True)
        return float(r.stdout.strip())

    assert dur("v:0") > 1.5
    assert abs(dur("a:0") - dur("v:0")) < 0.05


def test_detection_resume_matches_full_run(tmp_path, monkeypatch):
    import meteor_detector.detect as D
    from meteor_detector import checkpoint as ckpt
    from meteor_detector.detect import DetectionCancelled, detect_hits

    monkeypatch.setattr(D, "CHUNK_SEC", 0.5)  # 30fps で 15 フレームずつの区間
    v = tmp_path / "C0003.avi"
    make_video(v, n=80, meteor=range(40, 46))
    p = DetectParams(scale=1.0)
    full, _ = detect_hits(v, p, progress=lambda a, b: None, decoder="opencv")
    cp = tmp_path / "C0003_detect_progress.json"
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 42  # 流星の途中(3区間目の途中)で中止

    with pytest.raises(DetectionCancelled) as ei:
        detect_hits(v, p, progress=lambda a, b: None, cancel=cancel, checkpoint=cp,
                    decoder="opencv")
    assert ei.value.done_frames == 30 and cp.exists()   # 終わった2区間ぶんが保存される
    assert ckpt.progress_fraction(cp, v, p, 0, 80) == pytest.approx(30 / 80)
    seen: list[int] = []
    resumed, _ = detect_hits(v, p, progress=lambda a, b: seen.append(a), checkpoint=cp,
                             decoder="opencv")
    assert seen[0] >= 30 and not cp.exists()  # 続きから再開し、終われば途中経過は消える

    def key(h):
        return (h.frame, h.x1, h.y1, h.x2, h.y2)

    assert sorted(map(key, full)) == sorted(map(key, resumed))
    ckpt.save(cp, v, p, 0, 80, 15, {0: []})  # 設定が違えば再開しない
    assert ckpt.load(cp, v, DetectParams(scale=1.0, sigma=5.0), 0, 80, 15) is None


def test_ffmpeg_decoder_and_parallel_match_opencv(tmp_path, monkeypatch):
    import shutil

    import meteor_detector.detect as D
    from meteor_detector.detect import detect, detect_hits

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg がありません")
    v = tmp_path / "C0005.avi"
    make_video(v, n=80, meteor=range(40, 46))
    p = DetectParams(scale=1.0)
    m_cv, _ = detect(v, p, decoder="opencv", progress=lambda a, b: None)
    m_ff, _ = detect(v, p, decoder="ffmpeg", progress=lambda a, b: None)
    assert [(e.start_frame, e.end_frame) for e in m_cv] == [(e.start_frame, e.end_frame)
                                                             for e in m_ff] == [(40, 45)]
    monkeypatch.setattr(D, "CHUNK_SEC", 0.5)  # 区間を細かくして2並列

    def key(h):
        return (h.frame, h.x1, h.y1, h.x2, h.y2)

    seq, _ = detect_hits(v, p, decoder="ffmpeg", workers=1, progress=lambda a, b: None)
    par, _ = detect_hits(v, p, decoder="ffmpeg", workers=2, progress=lambda a, b: None)
    assert sorted(map(key, seq)) == sorted(map(key, par))


def test_export_cancel_leaves_no_broken_file_and_skip_existing(tmp_path):
    import shutil

    import pytest

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg がありません")
    from meteor_detector.extract import ExportCancelled, export_event

    v = tmp_path / "C0004.avi"
    make_video(v)
    ev = MeteorEvent(id=1, start_frame=15, end_frame=19, fps=30.0, bbox=(100, 80, 300, 150),
                     peak_brightness=50.0)
    out = tmp_path / "out"
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 5  # 動画を書いている途中で中止

    from datetime import datetime

    from meteor_detector.meta import ClipMeta

    meta = ClipMeta(xml=None, start=datetime.fromisoformat("2026-12-12T22:41:50+09:00"))
    with pytest.raises(ExportCancelled):  # 時刻入りはフレームごとに書くので途中で止められる
        export_event(v, ev, out, clip=True, still=True, pre=0.3, post=0.3, meta=meta,
                     cancel=cancel, fmt="png")
    assert list(out.iterdir()) == []  # 書きかけ(.part)も完成品も残らない
    files = export_event(v, ev, out, clip=True, still=True, fmt="png", pre=0.3, post=0.3)
    mtimes = {f: f.stat().st_mtime_ns for f in files}
    again = export_event(v, ev, out, clip=True, still=True, fmt="png", pre=0.3, post=0.3,
                         skip_existing=True)
    assert again == files and all(f.stat().st_mtime_ns == mtimes[f] for f in files)


def test_box_drawn_around_meteor_with_color_and_opacity():
    from meteor_detector import stamp

    img = np.full((2160, 3840, 3), 0.2, np.float32)
    bbox = (2488, 1070, 352, 132)
    out = stamp.draw_box_float(img, bbox, "#FF0000", opacity=0.5, thickness=10)
    x0, y0, x1, y1, t = stamp.box_geometry(bbox, 3840, 2160, 10)
    assert t == 10 and x0 < 2488 and y0 < 1070 and x1 > 2488 + 352 and y1 > 1070 + 132
    edge = out[y0 + 2, (x0 + x1) // 2]                     # 枠の線上
    assert edge[0] == pytest.approx(0.2 * 0.5 + 1.0 * 0.5, abs=0.02)  # 赤が半分の不透明度で乗る
    assert edge[1] == pytest.approx(0.1, abs=0.02)
    assert (out[1150, 2650] == 0.2).all()                  # 枠の内側(流星)はそのまま
    assert (out[:800] == 0.2).all()                        # 枠から離れた所も変化なし
    assert img.max() == pytest.approx(0.2)                 # 元画像は変更しない


def test_ellipse_encloses_meteor_start_and_end():
    import math

    from meteor_detector import stamp
    from meteor_detector.models import LineHit

    ev = MeteorEvent(id=1, start_frame=0, end_frame=2, fps=24.0, bbox=(2488, 1070, 352, 130),
                     peak_brightness=50.0,
                     hits=[LineHit(0, 2488, 1070, 2600, 1111, 119.0, 40.0),
                           LineHit(1, 2600, 1111, 2720, 1155, 128.0, 40.0),
                           LineHit(2, 2720, 1155, 2840, 1200, 128.0, 40.0)])
    (p1, p2) = ev.endpoints()
    assert {p1, p2} == {(2488.0, 1070.0), (2840.0, 1200.0)}  # 始点と終点
    g = stamp.highlight_shape(ev.bbox, ev.endpoints(), 3840, 2160)
    assert g["angle"] == pytest.approx(math.degrees(math.atan2(130, 352)), abs=0.1)  # 流星の向き
    img = np.full((2160, 3840, 3), 0.2, np.float32)
    out = stamp.draw_highlight_float(img, ev.bbox, ev.endpoints(), "#00FF00", 1.0, 8)
    changed = np.abs(out - img).sum(axis=2) > 0.01
    for x, y in (p1, p2, (2664, 1135)):        # 始点・終点・中央は楕円の内側(描かれない)
        assert not changed[int(y), int(x)]
    (cx, cy), (a, _) = g["center"], g["axes"]
    ang = math.radians(g["angle"])
    for s in (1, -1):                           # 長軸の両端の線上は描かれる
        x, y = cx + s * a * math.cos(ang), cy + s * a * math.sin(ang)
        assert changed[round(y) - 3:round(y) + 4, round(x) - 3:round(x) + 4].any()
    assert a > math.dist(p1, p2) / 2            # 始点・終点より外側まで囲む


def test_speed_config_drives_auto_settings(tmp_path, monkeypatch):
    import sys

    import meteor_detector.video as V
    from meteor_detector.detect import default_workers

    monkeypatch.setattr(V, "speed_config_path", lambda: tmp_path / "speed.json")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(V, "has_filter", lambda name: True)
    assert V.resolve_hwaccel("auto") == "videotoolbox"          # 未測定の Mac は VideoToolbox
    V.save_speed_config({"hwaccel": "none", "workers": 3})
    assert V.resolve_hwaccel("auto") == "none"                  # bench の結果を使う
    assert default_workers() == min(3, __import__("os").cpu_count() or 3)
    V.save_speed_config({"hwaccel": "videotoolbox_gpu", "workers": 2})
    assert V.resolve_hwaccel("auto", gray=True) == "videotoolbox_gpu"
    assert V.resolve_hwaccel("auto", gray=False) == "videotoolbox"  # カラー全体読みは GPU 縮小なし
    assert V.hwaccel_args("videotoolbox_gpu")[-1] == "videotoolbox_vld"
    monkeypatch.setattr(sys, "platform", "linux")
    assert V.resolve_hwaccel("videotoolbox") == "none"          # Mac 以外はソフトウェア


def _train_video(path, train_sec=0.0, sky_ramp=0.0, cloud=False, planet=False,
                 n=300, w=640, h=360, fps=30):
    """流星(フレーム60〜65)の後に、train_sec 秒かけて消える痕が残る合成動画。

    cloud: 流星の後、薄雲(ぼんやり明るい塊)が通り道の上をだんだん濃くなりながら流れる。
    planet: 通り道の上に、明るさが揺らぐ(またたく)明るい星がある。
    """
    import cv2

    rng = np.random.default_rng(1)
    stars = np.zeros((h, w), np.float32)
    for _ in range(200):
        cv2.circle(stars, (int(rng.integers(w)), int(rng.integers(h))), 1, 180, -1)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    trail = np.zeros((h, w), np.float32)
    for i in range(n):
        f = stars + 20 + rng.normal(0, 3, (h, w)).astype(np.float32)
        f += sky_ramp * max(0, i - 66) / fps
        if cloud and i > 66:  # 通り道に沿った細長い薄雲が流れてきて、だんだん濃くなる
            yy, xx = np.mgrid[0:h, 0:w]
            dist = np.abs(-0.5 * (xx - 100) + (yy - 80)) / 1.118
            amp = min(20.0, max(0.0, (i - 81) / fps * 8))
            wave = 0.6 + 0.4 * np.sin((xx - (i - 66) * 3) / 40.0)
            f += (amp * wave * np.exp(-((dist / 10.0) ** 2))).astype(np.float32)
        if planet:
            cv2.circle(f, (250, 155), 4, float(200 + rng.normal(0, 25)), -1)
        if 60 <= i <= 65:
            k = i - 60
            x0, y0 = 100 + k * 60, 80 + k * 30
            cv2.line(f, (x0, y0), (x0 + 60, y0 + 30), 230, 2)
            cv2.line(trail, (x0, y0), (x0 + 60, y0 + 30), 1.0, 5)
        if i > 65 and train_sec > 0:
            f += cv2.GaussianBlur(trail, (0, 0), 3) * 60 * max(0.0, 1 - (i - 66) / (train_sec * fps))
        vw.write(cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    vw.release()


def test_train_measured_and_post_extended(tmp_path):
    from meteor_detector.detect import detect
    from meteor_detector.train import effective_post, measure_train

    results = {}
    for name, kw in (("train", {"train_sec": 4.0}), ("none", {}), ("sky", {"sky_ramp": 8.0}),
                     ("cloud", {"cloud": True}), ("planet", {"planet": True})):
        v = tmp_path / f"{name}.avi"
        _train_video(v, **kw)
        (ev,) = detect(v, DetectParams(scale=1.0), decoder="opencv",
                       progress=lambda a, b: None)[0]
        results[name] = (v, ev, measure_train(v, ev, decoder="opencv"))
    assert results["train"][2] == pytest.approx(4.0, abs=0.6)   # 4 秒かけて消える痕
    assert results["none"][2] == 0.0 and results["sky"][2] == 0.0  # 痕なし・空全体の変化では延ばさない
    assert results["cloud"][2] <= 0.5     # 薄雲が流れてきても痕とみなさない(0.5 秒以下は延長しない)
    assert results["planet"][2] <= 0.5    # 通り道の上の明るい星のまたたきも痕とみなさない
    v, ev, tr = results["train"]
    ev.train_sec = tr
    assert effective_post(ev, 1.0, {"margin": 1.0, "max_sec": 60}, v) == pytest.approx(tr + 1.0)
    assert effective_post(ev, 1.0, None, v) == 1.0
    ev.post_override = 8.0                                        # 流星ごとの指定が最優先
    assert effective_post(ev, 1.0, {"margin": 1.0, "max_sec": 60}, v) == 8.0
    v0, ev0, _ = results["none"]
    ev0.train_sec = 0.0
    assert effective_post(ev0, 1.0, {"margin": 1.0, "max_sec": 60}, v0) == 1.0


def test_digest_segments_in_folder_uses_all_meteors_in_number_order(tmp_path):
    from meteor_detector.extract import digest_segments_in

    v = tmp_path / "C0085.MP4"
    for name in ("C0085_meteor010.mp4", "C0085_meteor002.mp4", "C0085_meteor002_combined.mp4",
                 "C0085_meteor010_combined.mp4", "C0085_meteor003.part.mp4",
                 "C0085_all_meteors.mp4", "C0099_meteor001.mp4"):
        (tmp_path / name).write_bytes(b"x")
    assert [f.name for f in digest_segments_in(tmp_path, v, False)] == [
        "C0085_meteor002.mp4", "C0085_meteor010.mp4"]
    assert [f.name for f in digest_segments_in(tmp_path, v, True)] == [
        "C0085_meteor002_combined.mp4", "C0085_meteor010_combined.mp4"]


def test_fast_meteor_not_split_when_last_segment_is_short():
    """実例 (C0088 01:14:40): 速い流星で、直前の線分が短い断片でも1つの流星にまとまる。"""
    from meteor_detector.detect import classify, group_hits
    from meteor_detector.models import LineHit

    rows = [(14552, 2030, 704, 2108, 596), (14554, 2114, 590, 2196, 478),
            (14556, 2202, 470, 2288, 356), (14558, 2296, 350, 2386, 226),
            (14558, 2294, 348, 2344, 280),            # 最後に見つかったのが短い断片
            (14560, 2394, 214, 2490, 90), (14562, 2506, 70, 2554, 2)]
    hits = [LineHit(f, x1, y1, x2, y2, float(np.hypot(x2 - x1, y2 - y1)), 20.0)
            for f, x1, y1, x2, y2 in rows]
    p = DetectParams()
    events = group_hits(hits, 23.976, p)
    assert len(events) == 1
    meteors, rejected = classify(events, p)
    assert [(e.start_frame, e.end_frame) for e in meteors] == [(14552, 14562)] and not rejected


def test_old_train_measurement_is_discarded_on_load(tmp_path):
    """測り方を変えた後は、古い JSON の流星痕の長さを捨てて測り直す。"""
    import json

    from meteor_detector.models import MeteorEvent, load_events, save_events

    ev = MeteorEvent(1, 10, 15, 30.0, (0, 0, 10, 10), 200.0, train_sec=6.0)
    p = tmp_path / "x_events.json"
    save_events([ev], p, "x.mp4")
    assert load_events(p)[1][0].train_sec == 6.0            # 今の測り方なら再利用
    data = json.loads(p.read_text(encoding="utf-8"))
    del data["train_method"]                                  # 以前の版で保存した JSON
    p.write_text(json.dumps(data), encoding="utf-8")
    assert load_events(p)[1][0].train_sec is None


def test_selected_digest_uses_only_given_numbers(tmp_path):
    """チェックした流星だけを結合する: 指定した番号の動画だけを番号順に選ぶ。"""
    from meteor_detector.extract import selected_digest_path, selected_segments

    v = tmp_path / "C0088.MP4"
    for name in ("C0088_meteor053.mp4", "C0088_meteor053_combined.mp4", "C0088_meteor071.mp4",
                 "C0088_meteor085.mp4"):
        (tmp_path / name).write_bytes(b"x")
    segs, missing = selected_segments(tmp_path, v, [71, 53, 99], True)
    assert [f.name for f in segs] == ["C0088_meteor053_combined.mp4", "C0088_meteor071.mp4"]
    assert missing == [99]
    segs, _ = selected_segments(tmp_path, v, [53], False)
    assert [f.name for f in segs] == ["C0088_meteor053.mp4"]
    assert selected_digest_path(tmp_path, v, "bright").name == "C0088_bright.mp4"
    assert selected_digest_path(tmp_path, v, " a/b ").name == "C0088_a_b.mp4"
    assert selected_digest_path(tmp_path, v, "").name == "C0088_selected.mp4"


def test_timestamp_moves_away_from_meteor():
    """流星が下部中央を通るときは、時刻を重ならない位置へ移す。"""
    from meteor_detector import stamp

    w, h, text = 3840, 2160, "2026-12-13 02:12:04.08 JST"
    far = stamp.avoid_points((500, 300, 200, 100), [(500, 300, 700, 400)],
                             ((500, 300), (700, 400)), w, h)
    assert stamp.choose_position(text, w, h, far) == "bottom"            # 重ならなければ下部中央
    near = stamp.avoid_points((1700, 1900, 400, 200), [(1700, 1900, 2100, 2100)],
                              ((1700, 1900), (2100, 2100)), w, h)
    assert stamp.choose_position(text, w, h, near) == "bottom-left"
    wide = stamp.avoid_points((0, 2000, 3840, 100), [(0, 2050, 3840, 2060)], None, w, h)
    assert stamp.choose_position(text, w, h, wide) == "top"              # 下を横切るなら上へ
    # 枠(楕円)も避ける: 流星自体は離れていても、枠が下部中央にかかれば移す
    ring = stamp.avoid_points((1800, 1880, 240, 60), [(1800, 1880, 2040, 1940)],
                              ((1800, 1880), (2040, 1940)), w, h, {"shape": "ellipse"})
    plain = stamp.avoid_points((1800, 1880, 240, 60), [(1800, 1880, 2040, 1940)],
                               ((1800, 1880), (2040, 1940)), w, h)
    assert stamp.choose_position(text, w, h, plain) == "bottom"
    assert stamp.choose_position(text, w, h, ring) != "bottom"
    for pos in stamp.POSITIONS:                                         # どの位置でも画面内に描ける
        s = stamp.render(text, w, h, stamp.find_font(), pos)
        assert 0 <= s.x0 and s.x0 + s.text.shape[1] <= w and s.y0 + s.text.shape[0] <= h


def test_cli_extract_does_not_overwrite_silently(tmp_path):
    """meteor extract: 同じ名前のファイルがあれば止まる。--overwrite なら前のファイルを残して作り直す。"""
    from click.testing import CliRunner

    from meteor_detector.cli import main

    v = tmp_path / "C0001.avi"
    make_video(v)
    js = tmp_path / "ev.json"
    r = CliRunner().invoke(main, ["detect", str(v), "-o", str(js), "--scale", "1.0",
                                  "--decoder", "opencv"])
    assert r.exit_code == 0, r.output
    out = tmp_path / "out"
    args = ["extract", str(js), "-o", str(out), "--no-still", "--no-timestamp", "--no-audio"]
    assert CliRunner().invoke(main, args).exit_code == 0
    clip = next(out.glob("C0001_meteor*.mp4"))
    clip.write_bytes(b"edited by hand")
    r = CliRunner().invoke(main, args)
    assert r.exit_code != 0 and "--overwrite" in r.output
    assert clip.read_bytes() == b"edited by hand"                   # 触らない
    assert CliRunner().invoke(main, [*args, "--skip-existing"]).exit_code == 0
    assert clip.read_bytes() == b"edited by hand"
    assert CliRunner().invoke(main, [*args, "--overwrite"]).exit_code == 0
    assert (out / "上書き前" / clip.name).read_bytes() == b"edited by hand"
    assert clip.stat().st_size > 100                                 # 作り直した
    # 検出し直しても、前の検出結果(手で直したかもしれない)は残す
    r = CliRunner().invoke(main, ["detect", str(v), "-o", str(js), "--scale", "1.0",
                                  "--decoder", "opencv"])
    assert r.exit_code == 0 and (tmp_path / "上書き前" / "ev.json").is_file()


def test_digest_is_in_time_order(tmp_path):
    """除外から後でチェックした流星は番号が最後になるが、結合した動画では時刻順に並ぶ。"""
    import json

    from meteor_detector.extract import digest_segments_in, selected_segments

    v = tmp_path / "C0085.MP4"
    for i in (1, 2, 3):
        (tmp_path / f"C0085_meteor{i:03d}.mp4").write_bytes(b"x")
    (tmp_path / "C0085_events.json").write_text(json.dumps({
        "events": [{"export_id": 1, "start_frame": 100}, {"export_id": 2, "start_frame": 900},
                   {"export_id": 3, "start_frame": 500}],  # 3 は除外から後で加えた流星
        "rejected": []}), encoding="utf-8")
    assert [f.name[-7:-4] for f in digest_segments_in(tmp_path, v, False)] == ["001", "003", "002"]
    segs, _ = selected_segments(tmp_path, v, [2, 3], False)
    assert [f.name[-7:-4] for f in segs] == ["003", "002"]
    (tmp_path / "C0085_events.json").unlink()                   # JSON が無ければ番号順
    assert [f.name[-7:-4] for f in digest_segments_in(tmp_path, v, False)] == ["001", "002", "003"]


def _clip(path, size="320x180", rate=24, audio=True, sec=1.0, color="black"):
    import subprocess

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
           "-i", f"color=c={color}:s={size}:r={rate}:d={sec}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=f=440:d={sec}", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


def test_join_any_videos(tmp_path):
    """動画結合: 同じ形式ならそのまま、違う形式が混ざればそろえてから結合する。"""
    from meteor_detector.join import join_videos, stream_info

    a = _clip(tmp_path / "a.mp4")
    b = _clip(tmp_path / "b.mp4", color="white")
    out, re_ = join_videos([a, b, a], tmp_path / "same.mp4")
    assert not re_ and abs(stream_info(out).duration - 3.0) < 0.3
    c = _clip(tmp_path / "c.mp4", size="640x360", rate=30, audio=False)   # 大きさ・fps・音声が違う
    out, re_ = join_videos([a, c, b], tmp_path / "mixed.mp4")
    info = stream_info(out)
    assert re_ and (info.width, info.height) == (640, 360) and info.audio_sig is not None
    assert info.fps == 24                                              # 多い方(a, b)のフレームレート
    assert abs(info.duration - 3.0) < 0.4
    assert not list(tmp_path.glob(".meteor_join_*"))                   # 作業用フォルダは残さない
    out, re_ = join_videos([a, b], tmp_path / "mute.mp4", audio=False)  # 音声を削除
    assert not re_ and stream_info(out).audio_sig is None
    out, re_ = join_videos([a, c], tmp_path / "mute2.mp4", audio=False)
    assert re_ and stream_info(out).audio_sig is None
    with pytest.raises(ValueError):
        join_videos([a, b], a)                                         # 元の動画には保存しない


def test_clip_time_and_sort(tmp_path):
    """書き出した流星の動画は、別の動画・別の夜のものでも撮影時刻順に並べられる。"""
    import json

    from meteor_detector.join import clip_time, sort_by_time

    for name, start, frames in (("C0085", "2026-12-12T22:41:22+09:00", {1: 2400, 2: 240}),
                                ("C0088", "2026-12-13T01:04:34+09:00", {7: 24})):
        d = tmp_path / name
        d.mkdir()
        evs = []
        for n, f in frames.items():
            (d / f"{name}_meteor{n:03d}.mp4").write_bytes(b"x")
            evs.append({"export_id": n, "start_frame": f, "fps": 24.0})
        (d / f"{name}_events.json").write_text(json.dumps(
            {"recording_start": start, "clock_offset": -28.0, "events": evs, "rejected": []}),
            encoding="utf-8")
    t = clip_time(tmp_path / "C0085" / "C0085_meteor001.mp4")
    assert t.strftime("%H:%M:%S") == "22:43:02"        # 補正済みの録画開始 22:41:22 + 100 秒
    other = tmp_path / "other.mp4"
    other.write_bytes(b"x")
    files = [tmp_path / "C0088" / "C0088_meteor007.mp4", other,
             tmp_path / "C0085" / "C0085_meteor001.mp4", tmp_path / "C0085" / "C0085_meteor002.mp4"]
    assert [f.name for f in sort_by_time(files)] == [
        "C0085_meteor002.mp4", "C0085_meteor001.mp4", "C0088_meteor007.mp4", "other.mp4"]


@pytest.mark.parametrize("workers", [1, 2])
def test_live_count_during_detection(tmp_path, monkeypatch, workers):
    """検出中、区間を調べ終わるたびにその時点の流星の数を知らせる。最後の数は結果と一致する。"""
    from meteor_detector import detect as D

    v = tmp_path / "v.avi"
    make_video(v)
    monkeypatch.setattr(D, "CHUNK_SEC", 1.0)        # 区間を短くして、途中の知らせを何度か出す
    counts = []
    meteors, _ = D.detect(v, D.DetectParams(scale=1.0), progress=lambda a, b: None,
                          workers=workers, decoder="opencv", on_count=counts.append)
    assert len(counts) >= 2
    assert counts[-1] == len(meteors) >= 1


def test_mask_excludes_ground(tmp_path):
    """マスクで塗った範囲(黒)は流星を探さない。描き直したら検出の途中経過は使わない。"""
    from meteor_detector import checkpoint
    from meteor_detector.mask import load, masked_fraction, save

    v = tmp_path / "v.avi"
    make_video(v)
    keep = np.full((180, 320), 255, np.uint8)          # 動画より小さくてよい
    keep[150:, :] = 0                                  # 画面の下の方(地上)だけ除外
    m = save(tmp_path / "マスク" / "mask.png", keep)
    events, _ = detect(v, DetectParams(scale=1.0, mask=m))
    assert len(events) == 1                            # 流星は空の側なので見つかる
    sig1 = checkpoint.params_dict(DetectParams(mask=m))["mask_sig"]
    keep[30:, :] = 0                                   # 流星の通り道まで塗る
    save(m, keep)
    assert len(detect(v, DetectParams(scale=1.0, mask=m))[0]) == 0
    assert checkpoint.params_dict(DetectParams(mask=m))["mask_sig"] != sig1
    k = load(m, 640, 360)
    assert k.shape == (360, 640) and set(np.unique(k)) <= {0, 255}
    assert masked_fraction(events[0], k, 640, 360) == 1.0
    assert masked_fraction(events[0], np.full((360, 640), 255, np.uint8), 640, 360) == 0.0


def test_local_noise_suppresses_noisy_corner(tmp_path):
    """画面の隅だけノイズが多い動画(周辺光量補正など)でも、隅に誤検出を出さず、流星は見つける。"""
    v = tmp_path / "corner.avi"
    rng = np.random.default_rng(1)
    w, h = 640, 360
    vw = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    for i in range(90):
        f = rng.normal(20, 2, (h, w))
        f[:120, 480:] += rng.normal(0, 9, (120, 160))         # 右上の隅だけノイズが大きい
        f[:120, 480:] += np.repeat(rng.normal(0, 6, (120, 1)), 160, 1)  # 横すじのノイズも
        if 50 <= i < 55:                                      # 中央付近の流星
            k = i - 50
            cv2.line(f, (150 + k * 40, 150 + k * 20), (190 + k * 40, 170 + k * 20), 200, 2)
        vw.write(cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    vw.release()
    old, old_rej = detect(v, DetectParams(scale=1.0, local_noise=False))
    new, new_rej = detect(v, DetectParams(scale=1.0))
    corner = [e for e in new + new_rej if e.bbox[0] >= 470 and e.bbox[1] < 130]
    assert len(old + old_rej) > len(new + new_rej)           # 従来は隅に候補が出る
    assert not corner
    assert len(new) == 1 and 45 <= new[0].start_frame <= 52


def test_full_still_uses_all_clip_frames(tmp_path):
    """切り出した範囲の全フレームの比較明合成: 流星の後に残る光(流星痕)も写る。"""
    import tifffile

    from meteor_detector.extract import event_files, export_event
    from meteor_detector.still import lighten

    v = tmp_path / "C0002.avi"
    w, h = 640, 360
    vw = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    for i in range(40):
        f = np.full((h, w), 10, np.uint8)
        if 15 <= i < 20:
            x0 = 100 + (i - 15) * 60
            cv2.line(f, (x0, 80), (x0 + 60, 110), 230, 2)
        if 22 <= i < 26:  # 流星が消えた後に残る光
            cv2.circle(f, (500, 300), 6, 220, -1)
        vw.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    vw.release()
    assert np.allclose(lighten(v, 15, 26), composite(v, 15, 26, "max"))

    ev = MeteorEvent(id=3, start_frame=15, end_frame=19, fps=30.0, bbox=(100, 80, 400, 110),
                     peak_brightness=50.0)
    files = export_event(v, ev, tmp_path, clip=False, still=True, full_still=True,
                         pre=0.2, post=0.3, timestamp=False)
    assert [f.name for f in files] == ["C0002_meteor003.tif", "C0002_meteor003_full.tif"]
    assert files == event_files(tmp_path, v, 3, clip=False, still=True, full_still=True)
    still, full = (tifffile.imread(f) for f in files)
    assert full[300, 500].max() > 40000 and still[300, 500].max() < 20000
    assert full[95, 130].max() > 40000  # 流星も写っている


def test_stack_videos(tmp_path):
    """動画フレーム比較明合成: 動画ごと・全部を1枚・範囲指定・名前が重なれば _2。"""
    import tifffile

    from meteor_detector.still import stack_videos

    def vid(name, spots, w=320, h=180):
        p = tmp_path / name
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
        for i in range(20):  # 2秒
            f = np.full((h, w, 3), 10, np.uint8)
            for frame, (x, y) in spots:
                if i == frame:
                    cv2.circle(f, (x, y), 5, (230, 230, 230), -1)
            vw.write(f)
        vw.release()
        return p

    a = vid("a.avi", [(2, (50, 50)), (15, (250, 120))])
    b = vid("b.avi", [(8, (150, 90))])
    out = tmp_path / "out"
    steps = []
    files = stack_videos([a, b], out, "tif", progress=lambda i, n, m: steps.append((i, n)))
    assert [f.name for f in files] == ["a_lighten.tif", "b_lighten.tif"]
    ia, ib = (tifffile.imread(f) for f in files)
    assert ib[90, 150].min() > 50000
    assert ia[50, 50].min() > 50000 and ia[120, 250].min() > 50000 and ia[90, 150].max() < 10000
    assert steps[-1] == (40, 40)
    (one,) = stack_videos([a, b], out, "png", together=True)
    assert one.name == "a_ほか1本_lighten.png"
    img = cv2.imread(str(one))
    assert all(img[y, x].min() > 200 for x, y in [(50, 50), (250, 120), (150, 90)])
    (rng,) = stack_videos([a], out, "tif", start_sec=1.0)                   # 1秒目から: 2フレーム目は入らない
    assert rng.name == "a_lighten_2.tif"
    ir = tifffile.imread(rng)
    assert ir[50, 50].max() < 10000 and ir[120, 250].min() > 50000
    c = vid("c.avi", [], w=640, h=360)
    with pytest.raises(ValueError):
        stack_videos([a, c], out, together=True)                            # 大きさが違う
    with pytest.raises(ValueError):
        stack_videos([a], out, start_sec=5.0)                               # 範囲にフレームが無い
    assert not list(out.glob("*.part.*"))


def test_stack_modes_and_extract_frames(tmp_path, monkeypatch):
    """平均・中央値の合成(中央値は枚数を間引く・大きいときはディスクに置く)と、フレームの取り出し。"""
    import tifffile

    from meteor_detector import still
    from meteor_detector.still import extract_frames, parse_times, stack_videos

    v = tmp_path / "m.avi"
    w, h = 160, 90
    vw = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for i in range(30):
        f = np.full((h, w, 3), 100, np.uint8)
        if i == 5:  # 一瞬の光: 比較明には残り、中央値では消える
            cv2.circle(f, (40, 40), 6, (250, 250, 250), -1)
        vw.write(f)
    vw.release()
    out = tmp_path / "out"
    (mx,) = stack_videos([v], out, "tif", mode="max")
    (mean,) = stack_videos([v], out, "tif", mode="mean")
    monkeypatch.setattr(still, "MEDIAN_MAX_FRAMES", 7)          # 間引き
    (med,) = stack_videos([v], out, "tif", mode="median")
    assert [p.name for p in (mx, mean, med)] == ["m_lighten.tif", "m_mean.tif", "m_median.tif"]
    a, b, c = (tifffile.imread(p)[40, 40].astype(int) for p in (mx, mean, med))
    bg = tifffile.imread(med)[80, 150].astype(int)
    assert a.min() > 60000                           # 比較明: 光が残る
    assert bg.min() < b.min() < a.min()              # 平均: 少しだけ明るい
    assert abs(int(c.max()) - int(bg.max())) < 2000  # 中央値: 光は消える
    # 大きいときはディスク(一時ファイル)を使い、終われば消える
    monkeypatch.setattr(still, "MEDIAN_RAM_LIMIT", 0)
    st = still._Stacker("median", 3, tmp_path)
    for val in (0, 255, 200):
        st.add(np.full((2, 2, 3), val, np.uint8), "x")
    assert len(list(tmp_path.glob("*.median.part"))) == 1
    assert abs(float(st.result().max()) - 200 / 255) < 1e-6
    assert not list(tmp_path.glob("*.median*"))

    assert parse_times("0:05, 1:02:03 7.5、0:01") == [5.0, 3723.0, 7.5, 1.0]
    with pytest.raises(ValueError):
        parse_times("abc")
    files = extract_frames([v], None, "png", every=10)
    assert [p.name for p in files] == ["m_f000000.png", "m_f000010.png", "m_f000020.png"]
    assert files[0].parent == tmp_path / "m_frames"
    files = extract_frames([v], out, "tif", times=[0.5, 99])    # 動画の外の時刻は飛ばす
    assert [p.name for p in files] == ["m_f000005.tif"]
    assert tifffile.imread(files[0])[40, 40].min() > 60000
    files = extract_frames([v], out, "tif", times=[0.5])        # 同じ名前は上書きしない
    assert files[0].name == "m_f000005_2.tif"
    files = extract_frames([v], out, "png", start_sec=1.0, end_sec=2.0, every=48)
    assert [p.name for p in files] == ["m_f000010.png"]


def test_faint_thin_dotted_meteor(tmp_path):
    """幅1画素・点線状で1フレームの線分が短い暗い流星も見つけ、ノイズだけの動画では何も出さない。

    (2×2 のオープニングと固定の投票数 15 では、こうした流星は明るい2フレームしか拾えなかった)
    """
    from meteor_detector.detect import detect

    rng = np.random.default_rng(1)
    w, h, n = 960, 540, 60

    def write(path, meteor):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 30, (w, h))
        for i in range(n):
            f = np.clip(rng.normal(40, 2.0, (h, w)), 0, 255).astype(np.uint8)
            if meteor and 20 <= i < 34:  # 1フレームに約 26px、少し間をあけて点線のように
                y0 = 60 + (i - 20) * 28
                for y in range(y0, y0 + 24, 6):
                    cv2.line(f, (480, y), (480, y + 4), 75, 1)
            vw.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        vw.release()

    v, nv = tmp_path / "faint.mkv", tmp_path / "noise.mkv"
    write(v, True)
    write(nv, False)
    p = DetectParams(scale=1.0, min_line=20, min_extent=48)
    good, _ = detect(v, p, decoder="opencv")
    assert len(good) == 1
    e = good[0]
    assert e.end_frame - e.start_frame + 1 >= 10 and e.bbox[3] > 300
    good, _ = detect(nv, p, decoder="opencv")
    assert good == []


def test_plane_rules():
    """並んだ灯火で飛ぶ飛行機・ゆっくり動く飛行機は除外し、流星(明るく太いものも)は残す。"""
    from meteor_detector.models import LineHit

    def event(segs, fps=30.0):
        hits = [LineHit(f, x1, y1, x2, y2, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 30.0)
                for f, x1, y1, x2, y2 in segs]
        xs = [h.x1 for h in hits] + [h.x2 for h in hits]
        ys = [h.y1 for h in hits] + [h.y2 for h in hits]
        f0, f1 = min(h.frame for h in hits), max(h.frame for h in hits)
        return MeteorEvent(id=0, start_frame=f0, end_frame=f1, fps=fps,
                           bbox=(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),
                           peak_brightness=30.0, hits=hits)

    p = DetectParams()
    # 近くを通る飛行機: 3つの灯火が 30px ずつ離れて並び、1フレームに 45px 進む(速いので速さでは区別できない)
    plane = event([(i, 100 + 45 * i, 300 + 30 * k, 140 + 45 * i, 300 + 30 * k)
                   for i in range(40) for k in range(3)])
    # 遠くの飛行機: 1本の光が 1フレームに 5px(30fps で 150px/秒)
    slow = event([(i, 500 + 5 * i, 800, 525 + 5 * i, 800) for i in range(30)])
    # 明るい流星: 1フレームに 30px、太いので少しずれた線分が重なって出る
    meteor = event([(i, 1000 + 30 * i, 500 + 10 * i + d, 1028 + 30 * i, 509 + 10 * i + d)
                    for i in range(15) for d in (0, 4)])
    # 飛行機の灯火の一部が、少し後に別の候補として通り道の先に出たもの
    tail = event([(i, 100 + 45 * i, 300, 140 + 45 * i, 300) for i in range(42, 52)])
    good, _ = classify([plane, slow, meteor, tail], p)
    assert good == [meteor]
    assert plane.reject == slow.reject == tail.reject == "plane"
    good, _ = classify([plane, slow], DetectParams(plane_rules=False))
    assert len(good) == 2
