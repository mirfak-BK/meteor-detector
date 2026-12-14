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
