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
