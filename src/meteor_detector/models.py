from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path


@dataclass
class LineHit:
    """1フレーム内で検出された線分(元解像度の座標)。"""

    frame: int
    x1: int
    y1: int
    x2: int
    y2: int
    length: float
    brightness: float


@dataclass
class MeteorEvent:
    """連続フレームにまたがる1つの流星候補。"""

    id: int
    start_frame: int
    end_frame: int
    fps: float
    bbox: tuple[int, int, int, int]  # x, y, w, h
    peak_brightness: float
    hits: list[LineHit] = field(default_factory=list)
    reject: str | None = None  # 除外理由 (None=流星として採用)
    train_sec: float | None = None      # 流星痕が見えていた秒数(測っていなければ None)
    post_override: float | None = None  # 流星ごとに指定した後の余白(秒)。None は自動
    export_id: int | None = None        # 書き出しファイルの番号(一度決めたら変えない)

    @property
    def start_sec(self) -> float:
        return self.start_frame / self.fps

    @property
    def end_sec(self) -> float:
        return (self.end_frame + 1) / self.fps

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2, y + h / 2

    @property
    def extent(self) -> float:
        return (self.bbox[2] ** 2 + self.bbox[3] ** 2) ** 0.5

    def endpoints(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """流星の始点と終点(検出した線分の端点のうち最も離れた2点)。線分情報が無ければ None。"""
        pts = [(h.x1, h.y1) for h in self.hits] + [(h.x2, h.y2) for h in self.hits]
        if len(pts) < 2:
            return None
        best, pair = -1.0, (pts[0], pts[1])
        for i, a in enumerate(pts):
            for b in pts[i + 1:]:
                d = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                if d > best:
                    best, pair = d, (a, b)
        (x1, y1), (x2, y2) = pair
        return (float(x1), float(y1)), (float(x2), float(y2))

    @property
    def n_frames(self) -> int:
        return self.end_frame - self.start_frame + 1

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


# 流星痕の測り方の版。変えたら上げる。古い版で測った train_sec は読み込むときに捨てて測り直す。
TRAIN_METHOD = 2


def fresh_train(data: dict, d: dict) -> dict:
    """JSON の流星1件 d の train_sec が古い測り方なら None にする。"""
    if data.get("train_method") != TRAIN_METHOD:
        d["train_sec"] = None
    return d


def _dump(e: MeteorEvent, clip_start: datetime | None) -> dict:
    d = asdict(e) | {"start_sec": e.start_sec, "end_sec": e.end_sec}
    if clip_start is not None:
        d["start_time"] = (clip_start + timedelta(seconds=e.start_sec)).isoformat(
            timespec="milliseconds")
    return d


def save_events(events: list[MeteorEvent], path: Path, video: str,
                rejected: list[MeteorEvent] | None = None,
                clip_start: datetime | None = None, clock_offset: float = 0.0,
                extra: dict | None = None) -> None:
    """clip_start(補正済みの録画開始時刻)があれば各イベントに撮影時刻 start_time を付ける。"""
    data: dict = {"video": video}
    if clip_start is not None:
        data["recording_start"] = clip_start.isoformat(timespec="milliseconds")
        data["clock_offset"] = clock_offset
    data.update(extra or {})
    data["train_method"] = TRAIN_METHOD
    data["events"] = [_dump(e, clip_start) for e in events]
    if rejected:
        data["rejected"] = [_dump(e, clip_start) for e in rejected]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_events(path: Path) -> tuple[str, list[MeteorEvent]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    events = []
    for d in data["events"]:
        for k in ("start_sec", "end_sec", "start_time"):
            d.pop(k, None)
        hits = [LineHit(**h) for h in d.pop("hits", [])]
        d["bbox"] = tuple(d["bbox"])
        fresh_train(data, d)
        events.append(MeteorEvent(**d, hits=hits))
    return data["video"], events


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_json(path: Path) -> dict:
    """読めなければ空の dict。"""
    try:
        return load_json(path)
    except (OSError, ValueError):
        return {}


def mark_completed(path: Path) -> None:
    """一括処理で、この動画の書き出しまで終わったことを記録する。"""
    data = load_json(path)
    data["completed"] = True
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
