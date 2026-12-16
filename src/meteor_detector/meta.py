"""Sony 等のサイドカー XML (例: C0085M01.XML) から撮影時刻などを読む。

時刻は CreationDate(録画開始, 秒精度) + フレーム経過時間 で求める。
LTC タイムコードはカメラ設定次第で時刻と無関係(プリセット/レックラン)なことが多く、
また 23.976p でも 24fps で数えるため実時間からずれるので、参考情報としてのみ保持する。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .i18n import T


@dataclass
class ClipMeta:
    xml: Path
    start: datetime                 # 録画開始時刻 (タイムゾーン付き)
    duration_frames: int | None = None
    timecode_start: str | None = None   # "HH:MM:SS:FF"
    tc_fps: int | None = None
    model: str | None = None
    lens: str | None = None
    clock_offset: float = 0.0       # 秒。正しい時刻 = カメラ時刻 + clock_offset

    def camera_time_at(self, sec: float) -> datetime:
        """動画先頭からの秒数 → カメラ時計の時刻(補正なし)。"""
        return self.start + timedelta(seconds=sec)

    def time_at(self, sec: float) -> datetime:
        """動画先頭からの秒数 → 補正済みの撮影時刻。"""
        return self.camera_time_at(sec) + timedelta(seconds=self.clock_offset)

    def set_offset_from_true_time(self, video_sec: float, true_time: str) -> float:
        """動画の video_sec 秒時点の「正しい時刻」から clock_offset を求めて設定する。"""
        cam = self.camera_time_at(video_sec)
        true = parse_true_time(true_time, cam)
        self.clock_offset = (true - cam).total_seconds()
        return self.clock_offset

    def format_time(self, sec: float) -> str:
        return format_time(self.time_at(sec), self.tz_label)

    @property
    def tz_label(self) -> str:
        off = self.start.utcoffset()
        if off == timedelta(hours=9):
            return "JST"
        if off is None:
            return ""
        total = int(off.total_seconds() // 60)
        sign = "+" if total >= 0 else "-"
        return f"UTC{sign}{abs(total) // 60:02d}:{abs(total) % 60:02d}"


def format_time(dt: datetime, tz_label: str = "") -> str:
    """'2026-12-12 22:44:54.18 JST' 形式(1/100秒)。"""
    cs = int(dt.microsecond / 10000)
    return f"{dt:%Y-%m-%d %H:%M:%S}.{cs:02d}" + (f" {tz_label}" if tz_label else "")


def parse_true_time(text: str, near: datetime) -> datetime:
    """'22:44:55.2' や '2026-12-12 22:44:55' を near と同じタイムゾーンの時刻にする。

    日付を省略した場合は near に最も近い日付を選ぶ(日付をまたぐ撮影に対応)。
    """
    t = text.strip().replace("T", " ")
    if " " in t:
        dt = datetime.fromisoformat(t)
        return dt if dt.tzinfo else dt.replace(tzinfo=near.tzinfo)
    parts = t.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(T("時刻の形式が不正です: {0} (例: 22:44:55.20)").format(text))
    h, m = int(parts[0]), int(parts[1])
    sec = float(parts[2]) if len(parts) == 3 else 0.0
    base = near.replace(hour=h, minute=m, second=0, microsecond=0) + timedelta(seconds=sec)
    return min((base + timedelta(days=d) for d in (-1, 0, 1)),
               key=lambda c: abs((c - near).total_seconds()))


def find_sidecar(video: Path) -> Path | None:
    for name in (f"{video.stem}M01.XML", f"{video.stem}M01.xml"):
        p = video.with_name(name)
        if p.is_file():
            return p
    return None


def _ltc_to_tc(value: str) -> str:
    """Sony LTC 値 'FFSSMMHH' → 'HH:MM:SS:FF'。"""
    ff, ss, mm, hh = value[0:2], value[2:4], value[4:6], value[6:8]
    return f"{hh}:{mm}:{ss}:{ff}"


def parse_xml(xml: Path) -> ClipMeta:
    root = ET.parse(xml).getroot()
    cd = root.find("{*}CreationDate")
    if cd is None or not cd.get("value"):
        raise ValueError(T("CreationDate がありません: {0}").format(xml))
    meta = ClipMeta(xml=xml, start=datetime.fromisoformat(cd.get("value")))
    if (d := root.find("{*}Duration")) is not None:
        meta.duration_frames = int(d.get("value"))
    if (t := root.find("{*}LtcChangeTable")) is not None:
        meta.tc_fps = int(t.get("tcFps", 0)) or None
        first = t.find("{*}LtcChange")
        if first is not None and first.get("value"):
            meta.timecode_start = _ltc_to_tc(first.get("value"))
    if (dev := root.find("{*}Device")) is not None:
        meta.model = dev.get("modelName")
    if (lens := root.find("{*}Lens")) is not None:
        meta.lens = lens.get("modelName")
    return meta


def load_meta(video: Path) -> ClipMeta | None:
    xml = find_sidecar(video)
    return parse_xml(xml) if xml else None
