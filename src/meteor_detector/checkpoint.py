"""検出の途中経過の保存・読み込み(中断後に続きから再開するため)。

保存内容: 動画(ファイル名とサイズ)・検出設定・検出範囲・次に処理するフレーム・それまでの検出線分。
動画か検出設定か範囲が違えば再開せず、最初から検出する。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from .models import LineHit

if TYPE_CHECKING:
    from .detect import DetectParams

VERSION = 1


def checkpoint_path(outdir: Path, video: Path) -> Path:
    return outdir / f"{video.stem}_detect_progress.json"


def params_dict(p: DetectParams) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(p).items()}


def _key(video: Path, p: DetectParams, start: int, end: int) -> dict:
    return {"version": VERSION, "name": video.name, "size": video.stat().st_size,
            "params": params_dict(p), "start": start, "end": end}


def save(path: Path, video: Path, p: DetectParams, start: int, end: int,
         next_frame: int, hits: list[LineHit]) -> None:
    """途中経過を書き込む(書き込み途中で止まっても壊れないよう、一時ファイル経由)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _key(video, p, start, end) | {"next_frame": next_frame,
                                         "hits": [asdict(h) for h in hits]}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load(path: Path, video: Path, p: DetectParams, start: int, end: int
         ) -> tuple[int, list[LineHit]] | None:
    """一致する途中経過があれば (次に処理するフレーム, 検出線分) を返す。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    key = _key(video, p, start, end)
    if any(data.get(k) != v for k, v in key.items()):
        return None
    nf = int(data.get("next_frame", start))
    if not start < nf <= end:
        return None
    return nf, [LineHit(**h) for h in data.get("hits", [])]


def clear(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass
