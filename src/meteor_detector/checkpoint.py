"""検出の途中経過の保存・読み込み(中断後に続きから再開するため)。

検出は約30秒の区間ごとに行い(並列処理の単位)、終わった区間の検出線分を保存する。
保存内容: 動画(ファイル名とサイズ)・検出設定・検出範囲・区間の長さ・終わった区間とその検出線分。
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

VERSION = 2


def checkpoint_path(outdir: Path, video: Path) -> Path:
    return outdir / f"{video.stem}_detect_progress.json"


def params_dict(p: DetectParams) -> dict:
    from .mask import signature

    d = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(p).items()}
    if p.mask is not None:  # 同じファイル名でマスクを描き直したら、別の条件とみなす
        d["mask_sig"] = signature(p.mask)
    return d


def _key(video: Path, p: DetectParams, start: int, end: int) -> dict:
    return {"version": VERSION, "name": video.name, "size": video.stat().st_size,
            "params": params_dict(p), "start": start, "end": end}


def save(path: Path, video: Path, p: DetectParams, start: int, end: int, chunk: int,
         done: dict[int, list[LineHit]]) -> None:
    """途中経過を書き込む(書き込み途中で止まっても壊れないよう、一時ファイル経由)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _key(video, p, start, end) | {
        "chunk": chunk,
        "done": {str(cs): [asdict(h) for h in hits] for cs, hits in sorted(done.items())},
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load(path: Path, video: Path, p: DetectParams, start: int, end: int,
         chunk: int | None = None) -> dict[int, list[LineHit]] | None:
    """一致する途中経過があれば {区間の先頭フレーム: 検出線分} を返す。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    key = _key(video, p, start, end)
    if any(data.get(k) != v for k, v in key.items()):
        return None
    if chunk is not None and data.get("chunk") != chunk:
        return None
    done = {int(cs): [LineHit(**h) for h in hits] for cs, hits in data.get("done", {}).items()}
    return done or None


def progress_fraction(path: Path, video: Path, p: DetectParams, start: int, end: int
                      ) -> float | None:
    """途中経過があれば、検出が終わった割合 (0〜1)。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if any(data.get(k) != v for k, v in _key(video, p, start, end).items()):
        return None
    size, total = int(data.get("chunk", 0)), max(1, end - start)
    if size <= 0 or not data.get("done"):
        return None
    n = sum(min(int(cs) + size, end) - int(cs) for cs in data["done"])
    return min(1.0, n / total)


def clear(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass
