"""GUI の起動と、時計補正・一覧表示の基本動作(画面なしで実行)。"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)  # Qt が動かない環境では省略


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_pos_format_roundtrip():
    from meteor_detector.gui import fmt_pos, parse_pos

    assert parse_pos("3:04.18") == pytest.approx(184.18)
    assert parse_pos("1:02:03") == 3723
    assert parse_pos("") is None
    assert fmt_pos(184.18) == "3:04.18"


def test_window_detect_list_and_clock(app, tmp_path):
    from test_detect import make_video

    from meteor_detector.gui import Item, MainWindow
    from meteor_detector.models import MeteorEvent

    v = tmp_path / "C0001.avi"
    make_video(v)
    (tmp_path / "C0001M01.XML").write_text(
        '<NonRealTimeMeta xmlns="urn:x"><CreationDate value="2026-12-12T22:41:50+09:00"/>'
        "</NonRealTimeMeta>", encoding="utf-8")
    w = MainWindow()
    assert w.open_video(v)
    ev = MeteorEvent(id=1, start_frame=24, end_frame=30, fps=24.0, bbox=(10, 10, 100, 50),
                     peak_brightness=50.0)
    w.items = [Item(ev, True)]
    w._rebuild_table()
    assert w.table.item(0, 4).text() == "2026-12-12 22:41:51.00 JST"
    w.ed_ref_pos.setText("1.0")
    w.ed_true.setText("22:41:55.50")
    w._calc_offset()
    assert w.sp_offset.value() == pytest.approx(4.5)
    assert w.table.item(0, 4).text() == "2026-12-12 22:41:55.50 JST"
    assert [e.id for e in w._selected_events()] == [1]
    w.close()


def test_merge_events_combines_range_hits_and_keeps_smallest_number():
    from meteor_detector.gui import merge_events
    from meteor_detector.models import LineHit, MeteorEvent

    a = MeteorEvent(id=1, start_frame=60, end_frame=63, fps=30.0, bbox=(60, 40, 140, 72),
                    peak_brightness=40.0, hits=[LineHit(61, 60, 40, 200, 112, 157.0, 40.0)],
                    export_id=3, train_sec=0.0)
    b = MeteorEvent(id=2, start_frame=68, end_frame=72, fps=30.0, bbox=(340, 184, 175, 90),
                    peak_brightness=55.0, hits=[LineHit(70, 340, 184, 515, 274, 197.0, 55.0)],
                    export_id=4, post_override=3.0)
    m = merge_events([b, a])
    assert (m.start_frame, m.end_frame) == (60, 72)
    assert m.bbox == (60, 40, 455, 234)
    assert len(m.hits) == 2 and m.peak_brightness == 55.0
    assert m.export_id == 3 and m.post_override == 3.0 and m.train_sec is None
    assert m.endpoints() is not None


def test_check_by_numbers(app, tmp_path):
    from meteor_detector.gui import Item, MainWindow, parse_ids
    from meteor_detector.models import MeteorEvent

    assert parse_ids("53, 085 92-94、129") == {53, 85, 92, 93, 94, 129}
    assert parse_ids("１２〜１４") == {12, 13, 14}
    with pytest.raises(ValueError):
        parse_ids("5x")
    w = MainWindow()
    w.items = [Item(MeteorEvent(id=i, start_frame=i * 10, end_frame=i * 10 + 3, fps=24.0,
                                bbox=(0, 0, 10, 10), peak_brightness=50.0, export_id=i + 1),
                    i == 0) for i in range(6)]
    w._rebuild_table()
    assert w.check_ids({2, 4, 5, 9}) == {9}
    assert [it.ev.export_id for it in w.items if it.checked] == [2, 4, 5]
    w.close()


def test_overwrite_puts_old_files_aside(app, tmp_path, monkeypatch):
    """作り直すファイルが既にあれば確認し、上書きする前のファイルは消さずに移す。"""
    from PySide6.QtWidgets import QMessageBox

    from meteor_detector.gui import ExportWorker, MainWindow
    from meteor_detector.models import MeteorEvent
    from meteor_detector.video import VideoInfo

    w = MainWindow()
    w.info = VideoInfo(path=tmp_path / "C0088.MP4", width=64, height=36, fps=24.0,
                       frame_count=100)
    ev = MeteorEvent(id=5, start_frame=10, end_frame=12, fps=24.0, bbox=(0, 0, 9, 9),
                     peak_brightness=50.0, export_id=5)
    out = tmp_path / "out"
    out.mkdir()
    (out / "C0088_meteor005.mp4").write_bytes(b"old clip")
    (out / "C0088_bright.mp4").write_bytes(b"old digest")
    opts = {"clip": True, "still": False, "combined": False, "fmt": "tif",
            "digest_checked": True, "digest_name": "bright", "skip_existing": False}
    assert [f.name for f in w._existing_outputs([ev], out, opts)] == [
        "C0088_meteor005.mp4", "C0088_bright.mp4"]

    # 「やめる」なら書き出さない
    monkeypatch.setattr(QMessageBox, "exec", lambda self: None)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: None)
    assert w._confirm_overwrite([ev], out, dict(opts)) is False

    # 「今あるファイルは残す」→ 作り直さない。結合した動画は別の名前にする
    def keep(self):
        return next(b for b in self.buttons() if b.text() == "今あるファイルは残す")
    monkeypatch.setattr(QMessageBox, "clickedButton", keep)
    o = dict(opts)
    assert w._confirm_overwrite([ev], out, o) is True
    assert o["skip_existing"] is True and o["digest_name"] == "bright_2"

    # 上書きするときは、前のファイルをゴミ箱(使えなければ「上書き前」フォルダ)へ移す
    wk = ExportWorker(w.info, [ev], out, dict(opts), None)
    wk._put_aside([out / "C0088_meteor005.mp4", out / "C0088_bright.mp4"])
    assert not (out / "C0088_meteor005.mp4").exists()
    assert len(wk.trashed) + len(wk.kept) == 2
    for f in wk.kept:
        assert f.parent.name == "上書き前" and f.read_bytes().startswith(b"old")
    w.close()


def test_join_tab(app, tmp_path):
    """「動画結合」タブ: 追加・並べ替え・外す。"""
    from meteor_detector.gui import MainWindow

    w = MainWindow()
    files = []
    for n in ("a", "b", "c"):
        f = tmp_path / f"{n}.mp4"
        f.write_bytes(b"x")
        files.append(f)
    w._join_add(files + [files[0]])                     # 同じ動画は2度入れない
    assert [p.name for p in w.list_join.paths()] == ["a.mp4", "b.mp4", "c.mp4"]
    assert w.btn_join.isEnabled()
    w.list_join.item(2).setSelected(True)
    w._join_move(-1)
    assert [p.name for p in w.list_join.paths()] == ["a.mp4", "c.mp4", "b.mp4"]
    w._join_remove()
    assert [p.name for p in w.list_join.paths()] == ["a.mp4", "b.mp4"]
    w.close()


def test_join_finishes_on_gui_thread(app, tmp_path, monkeypatch):
    """結合し終わった後の画面の更新は、画面のスレッドで行う(別スレッドで行うとアプリが落ちる)。"""
    import shutil
    import subprocess

    from PySide6.QtCore import QThread
    from PySide6.QtTest import QTest

    from meteor_detector.gui import MainWindow

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg がありません")
    files = []
    for n in ("a", "b"):
        f = tmp_path / f"{n}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=c=black:s=160x90:r=24:d=0.5", "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", str(f)], check=True)
        files.append(f)
    w = MainWindow()
    threads = []
    orig = w._join_end
    monkeypatch.setattr(w, "_join_end", lambda text, **kw: (threads.append(
        QThread.currentThread() is app.thread()), orig(text, **kw)))
    w._join_add(files)
    w.ed_join_out.setText(str(tmp_path / "joined.mp4"))
    w.start_join()
    for _ in range(200):
        if w._join_worker is None:
            break
        QTest.qWait(50)
    assert threads == [True]
    assert (tmp_path / "joined.mp4").is_file() and "結合しました" in w.lbl_join.text()
    w.close()


def test_delete_false_detection(app, tmp_path, monkeypatch):
    """誤検出を選んで削除すると、一覧と保存済みの JSON から消える。直す前の JSON は残す。"""
    import json
    import sys
    from pathlib import Path

    from PySide6.QtWidgets import QMessageBox

    from meteor_detector.gui import MainWindow
    from meteor_detector.models import MeteorEvent, save_events

    sys.path.insert(0, str(Path(__file__).parent))
    from test_detect import make_video

    v = tmp_path / "C0001.avi"
    make_video(v)
    evs = [MeteorEvent(id=i, start_frame=10 + i * 10, end_frame=12 + i * 10, fps=24.0,
                       bbox=(10, 10, 50, 20), peak_brightness=60.0, export_id=i)
           for i in (1, 2, 3)]
    js = tmp_path / "C0001_events.json"
    save_events(evs[:2], js, str(v), evs[2:])
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    w = MainWindow()
    w.open_results(js)
    assert len(w.items) == 3
    row = next(r for r, u in enumerate(w.row_uids) if w.items[u].ev.export_id == 2)
    w.table.selectRow(row)
    w._delete_selected()
    assert sorted(it.ev.export_id for it in w.items) == [1, 3]
    data = json.loads(js.read_text(encoding="utf-8"))
    ids = [d["export_id"] for d in data["events"] + data["rejected"]]
    assert sorted(ids) == [1, 3]
    old = json.loads((tmp_path / "上書き前" / js.name).read_text(encoding="utf-8"))
    assert len(old["events"]) + len(old["rejected"]) == 3              # 直す前の JSON
    w.close()


def test_mask_editor_and_select(app, tmp_path, monkeypatch):
    """マスクを描いて保存すると次の検出に使われ、マスク内の候補を一覧で選べる。"""
    import sys
    from pathlib import Path

    import numpy as np
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QDialog, QMessageBox

    from meteor_detector import mask_editor
    from meteor_detector.gui import Item, MainWindow
    from meteor_detector.mask_editor import MaskCanvas
    from meteor_detector.models import MeteorEvent

    sys.path.insert(0, str(Path(__file__).parent))
    from test_detect import make_video

    # 画面: 多角形で塗る・消しゴム・1つ戻す
    c = MaskCanvas(np.zeros((90, 160, 3), np.uint8))
    c.tool = "polygon"
    c.poly = [QPointF(0, 45), QPointF(159, 45), QPointF(159, 89), QPointF(0, 89)]
    c._close_polygon()
    k = c.keep()
    assert k[80, 80] == 0 and k[10, 80] == 255
    c.tool = "eraser"
    c._push_undo()
    c._stroke(QPointF(80, 80), QPointF(80, 80))
    assert c.keep()[80, 80] == 255
    c.undo_last()
    assert c.keep()[80, 80] == 0
    c2 = MaskCanvas(np.zeros((90, 160, 3), np.uint8), k)
    assert (c2.keep() == k).all()

    v = tmp_path / "C0001.avi"
    make_video(v)
    w = MainWindow()
    w.ed_out.setText(str(tmp_path / "out"))
    assert w.open_video(v)
    w.items = [Item(MeteorEvent(id=1, start_frame=10, end_frame=12, fps=30.0,
                                bbox=(100, 300, 200, 40), peak_brightness=50.0), True),
               Item(MeteorEvent(id=2, start_frame=20, end_frame=22, fps=30.0,
                                bbox=(100, 50, 200, 40), peak_brightness=50.0), True)]
    w._rebuild_table()

    def fake_exec(dlg):  # 下半分を塗って「保存して使う」
        dlg.canvas.tool = "polygon"
        bw, bh = dlg.canvas.bg.width(), dlg.canvas.bg.height()
        dlg.canvas.poly = [QPointF(0, bh / 2), QPointF(bw, bh / 2), QPointF(bw, bh),
                           QPointF(0, bh)]
        dlg.canvas._close_polygon()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(mask_editor.MaskDialog, "exec", fake_exec)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    w.edit_mask()
    assert w.mask_path is not None and w.mask_path.is_file()
    assert w.mask_path.parent == tmp_path / "out" / "マスク"
    assert w._detect_params().mask == w.mask_path
    rows = {i.row() for i in w.table.selectionModel().selectedRows()}
    assert [w.items[w.row_uids[r]].ev.id for r in rows] == [1]       # 下側(地上)の候補だけ
    w._set_mask(None)
    assert w._detect_params().mask is None
    w.close()


def test_focal_length_scales_min_lengths(app):
    """焦点距離に合わせると、35mm 基準の最小の長さを換算し、検出の設定に使う。"""
    from meteor_detector.gui import MainWindow

    w = MainWindow()
    w.sp_focal.setValue(20)
    w._apply_focal()
    assert (w.sp_minline.value(), w.sp_minext.value()) == (14, 34)
    p = w._detect_params()
    assert (p.min_line, p.min_extent) == (14, 34)
    w.sp_focal.setValue(35)
    w._apply_focal()
    assert (w.sp_minline.value(), w.sp_minext.value()) == (25, 60)
    w.close()


def test_merged_meteor_is_always_reexported(app, tmp_path, monkeypatch):
    """まとめた流星は、引き継いだ番号のファイル(まとめる前の一部分)を「作り直さない」でも作り直す。"""
    import sys
    from pathlib import Path

    from PySide6.QtWidgets import QMessageBox

    from meteor_detector.gui import ExportWorker, Item, MainWindow
    from meteor_detector.models import LineHit, MeteorEvent

    sys.path.insert(0, str(Path(__file__).parent))
    from test_detect import make_video

    v = tmp_path / "C0001.avi"
    make_video(v)
    out = tmp_path / "out"
    w = MainWindow()
    w.ed_out.setText(str(out))
    assert w.open_video(v)
    a = MeteorEvent(id=1, start_frame=40, end_frame=42, fps=30.0, bbox=(100, 80, 100, 50),
                    peak_brightness=80.0, hits=[LineHit(41, 100, 80, 200, 130, 112.0, 80.0)],
                    export_id=1)
    b = MeteorEvent(id=2, start_frame=43, end_frame=45, fps=30.0, bbox=(200, 130, 200, 100),
                    peak_brightness=80.0, hits=[LineHit(44, 200, 130, 400, 230, 224.0, 80.0)],
                    export_id=2)
    w.items = [Item(a, True), Item(b, True)]
    w._rebuild_table()
    outdir = w._video_outdir()
    outdir.mkdir(parents=True)
    old = outdir / "C0001_meteor001.mp4"
    old.write_bytes(b"first part only")
    monkeypatch.setattr(QMessageBox, "question", lambda *x, **k: QMessageBox.StandardButton.No)
    w.table.selectAll()
    monkeypatch.setattr(QMessageBox, "question", lambda *x, **k: QMessageBox.StandardButton.Yes)
    w._merge_selected()
    assert len(w.items) == 1 and w._redo_ids == {1}
    opts = w._export_opts() | {"still": False, "combined": False, "skip_existing": True,
                               "digest": False, "timestamp": False, "audio": False,
                               "redo_ids": set(w._redo_ids)}
    assert w._existing_outputs([it.ev for it in w.items], outdir, opts) == []  # 確認は出ない
    wk = ExportWorker(w.info, [it.ev for it in w.items], outdir, opts, None)
    wk.run()
    assert old.is_file() and old.read_bytes() != b"first part only"           # 作り直した
    assert len(wk.trashed) + len(wk.kept) == 1 and wk.redone == {1}
    import time

    w._export_worker, w._export_outdir, w._t_export = wk, outdir, time.monotonic()
    w._export_done([old])
    assert w._redo_ids == set()
    w._stop_thumbs()
    w.close()


def test_wheel_does_not_change_unfocused_values(app):
    """スクロールの途中でカーソルが入力欄の上に来ても、値は変えず周りの欄をスクロールする。"""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    from meteor_detector.gui import MainWindow

    w = MainWindow()
    w.resize(1200, 500)                    # 設定欄がスクロールする高さ
    w.show()
    app.processEvents()
    sp = w.sp_minline
    assert sp.focusPolicy() == Qt.FocusPolicy.StrongFocus

    def wheel(target):
        e = QWheelEvent(QPointF(5, 5), QPointF(sp.mapToGlobal(QPoint(5, 5))), QPoint(0, 0),
                        QPoint(0, -120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(target, e)
        app.processEvents()

    before = sp.value()
    wheel(sp)
    assert sp.value() == before            # フォーカスが無ければ変わらない
    wheel(sp.lineEdit())                   # 中の文字欄に届いても同じ
    assert sp.value() == before
    sp.setFocus()
    app.processEvents()
    if sp.hasFocus():                      # クリックなどで選んだ後はスクロールで変えられる
        wheel(sp)
        assert sp.value() != before
    w.close()


def test_english_translations_are_complete():
    """英語の表示: 画面・コマンドで使う日本語の文字列すべてに対訳があり、{0} などの置き場所が合う。"""
    import ast
    import re
    from pathlib import Path

    from meteor_detector.en import EN

    src = Path(__file__).parents[1] / "src" / "meteor_detector"
    missing, mismatch = [], []
    for f in src.glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if (isinstance(n, ast.Call) and getattr(n.func, "id", None) == "T" and n.args
                    and isinstance(n.args[0], ast.Constant)):
                k = n.args[0].value
                if k not in EN:
                    missing.append((f.name, k))
                elif (sorted(re.findall(r"\{\d+[^}]*\}", k))
                      != sorted(re.findall(r"\{\d+[^}]*\}", EN[k]))):
                    mismatch.append(k)
    assert not missing and not mismatch, (missing[:5], mismatch[:5])


def test_stack_tab(app, tmp_path):
    """「動画フレーム合成」タブ: 追加して合成し、終わったら画面に結果を出す。"""
    from PySide6.QtCore import QEventLoop, QTimer
    from test_detect import make_video

    from meteor_detector.gui import MainWindow

    v = tmp_path / "s.avi"
    make_video(v)
    w = MainWindow()
    assert [w.tabs_top.tabText(i) for i in range(w.tabs_top.count())][-3:] == [
        "動画結合", "動画フレーム合成", "フレーム静止画抽出"]
    assert not w.btn_stack.isEnabled()
    w._stack_add([v, v])
    assert len(w.list_stack.paths()) == 1 and w.btn_stack.isEnabled()
    w.ed_stack_out.setText(str(tmp_path / "out"))
    w.cb_stack_fmt.setCurrentText("PNG")
    w.cb_stack_mode.setCurrentIndex(0)
    w.start_stack()
    # QTest.qWait の間は別スレッドの Python がほとんど進まないので、ふつうのイベントループで待つ
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: w._stack_worker is None and loop.quit())
    timer.start(20)
    QTimer.singleShot(30000, loop.quit)
    loop.exec()
    timer.stop()
    assert (tmp_path / "out" / "s_lighten.png").is_file()
    assert "1 枚の静止画を保存しました" in w.lbl_stack.text()
    w.close()


def test_frames_tab(app, tmp_path):
    """「フレーム静止画抽出」タブ: 時刻を指定して取り出す。"""
    from PySide6.QtCore import QEventLoop, QTimer
    from test_detect import make_video

    from meteor_detector.gui import MainWindow

    v = tmp_path / "s.avi"
    make_video(v)
    w = MainWindow()
    assert not w.btn_frames.isEnabled()
    w._frames_add([v])
    w.cb_frames_how.setCurrentIndex(1)
    assert w.ed_frames_times.isEnabled() and not w.sp_frames_every.isEnabled()
    w.ed_frames_times.setText("0:00.5, 1")
    w.ed_frames_out.setText("")
    w.cb_frames_fmt.setCurrentText("PNG")
    w.start_frames()
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: w._frames_worker is None and loop.quit())
    timer.start(20)
    QTimer.singleShot(30000, loop.quit)
    loop.exec()
    timer.stop()
    fps = 30
    names = sorted(p.name for p in (tmp_path / "s_frames").iterdir())
    assert names == [f"s_f{round(0.5 * fps):06d}.png", f"s_f{fps:06d}.png"]
    assert "2 枚の静止画を保存しました" in w.lbl_frames.text()
    w.close()


def test_preview_cleared_on_new_detection(app, tmp_path):
    """検出を始めるとき・別の動画を開いたときは、前の流星のプレビューを消す。"""
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtGui import QPixmap
    from test_detect import make_video

    from meteor_detector.gui import MainWindow

    v = tmp_path / "p.avi"
    make_video(v)
    w = MainWindow()
    w.ed_out.setText(str(tmp_path / "out"))
    assert w.open_video(v)
    pix = QPixmap(10, 10)
    w.view_still.set_image(pix)
    w._loop_range = (0, 1000)
    w.start_detect()
    assert w.view_still._pix is None and w._loop_range is None
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: w._detect_worker is None and loop.quit())
    timer.start(20)
    QTimer.singleShot(60000, loop.quit)
    loop.exec()
    timer.stop()
    w.view_still.set_image(pix)
    assert w.open_video(v)
    assert w.view_still._pix is None
    w.close()


def test_focal_helper_uses_frame_rate(app, tmp_path):
    """「長さを合わせる」: 30p の動画では1フレームの線分を 24p の約 0.8 倍にする。"""
    from test_detect import make_video

    from meteor_detector.gui import MainWindow

    w = MainWindow()
    w.sp_focal.setValue(35)
    w._apply_focal()
    assert (w.sp_minline.value(), w.sp_minext.value()) == (25, 60)
    v = tmp_path / "f.avi"
    make_video(v)  # 30fps
    assert w.open_video(v)
    w._apply_focal()
    assert (w.sp_minline.value(), w.sp_minext.value()) == (20, 60)
    w.sp_focal.setValue(20)
    w._apply_focal()
    assert (w.sp_minline.value(), w.sp_minext.value()) == (11, 34)
    w.close()
