from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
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

    @property
    def start_sec(self) -> float:
        return self.start_frame / self.fps

    @property
    def end_sec(self) -> float:
        return (self.end_frame + 1) / self.fps

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def save_events(events: list[MeteorEvent], path: Path, video: str) -> None:
    data = {
        "video": video,
        "events": [asdict(e) | {"start_sec": e.start_sec, "end_sec": e.end_sec} for e in events],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_events(path: Path) -> tuple[str, list[MeteorEvent]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    events = []
    for d in data["events"]:
        d.pop("start_sec", None)
        d.pop("end_sec", None)
        hits = [LineHit(**h) for h in d.pop("hits", [])]
        d["bbox"] = tuple(d["bbox"])
        events.append(MeteorEvent(**d, hits=hits))
    return data["video"], events
