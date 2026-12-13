"""複数の動画を、確認なしで「検出 → 書き出し」まで自動処理する(CLI・GUI 共通)。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .detect import CancelFn, DetectParams, ProgressFn, detect
from .extract import digest_path, digest_segments, export_event, make_digest
from .meta import ClipMeta, load_meta
from .models import save_events

VIDEO_EXTS = {".mp4", ".mov", ".mts", ".m2ts", ".avi", ".mxf"}
DEFAULT_OUTBASE = Path.home() / "Movies" / "MeteorDetector"


def find_videos(paths: Iterable[Path]) -> list[Path]:
    """ファイル・フォルダ(サブフォルダも検索)から動画を集める。macOS の ._ ファイル等は除外。"""
    found: list[Path] = []
    for p in paths:
        p = Path(p).expanduser()
        if p.is_dir():
            cands = [f for f in sorted(p.rglob("*"))
                     if not any(part.startswith(".") for part in f.relative_to(p).parts)]
        else:
            cands = [p]
        for f in cands:
            if (f.is_file() and f.suffix.lower() in VIDEO_EXTS
                    and not f.name.startswith("._") and f not in found):
                found.append(f)
    return found


def output_dir(outbase: Path, video: Path, meta: ClipMeta | None) -> Path:
    """出力先 = 出力フォルダ / '撮影日_ファイル名' (XMLが無ければファイル名のみ)。"""
    name = f"{meta.start:%Y%m%d}_{video.stem}" if meta else video.stem
    return outbase / name


def is_camera_card_path(p: Path) -> bool:
    """SDカードのカメラ用フォルダ(書き込むとカメラが混乱するおそれ)か。"""
    parts = [s.upper() for s in Path(p).expanduser().resolve().parts]
    return any(s in ("PRIVATE", "DCIM", "M4ROOT", "AVCHD") for s in parts)


@dataclass
class VideoResult:
    video: Path
    outdir: Path | None = None
    n_meteors: int = 0
    n_rejected: int = 0
    files: list[Path] = field(default_factory=list)
    error: str | None = None


def process_video(video: Path, outbase: Path, params: DetectParams, *,
                  export_opts: dict | None = None, clock_offset: float | None = None,
                  progress: ProgressFn | None = None, cancel: CancelFn | None = None,
                  log: Callable[[str], None] = print) -> VideoResult:
    """1本の動画を検出し、流星すべてを書き出す。DetectionCancelled はそのまま投げる。"""
    from .video import probe

    res = VideoResult(video)
    meta = load_meta(video)
    if meta is not None and clock_offset is not None:
        meta.clock_offset = clock_offset
    res.outdir = output_dir(outbase, video, meta)
    info = probe(video)
    log(f"{video.name}: {info.width}x{info.height} {info.frame_count / info.fps / 60:.1f} 分"
        + (f"  録画開始 {meta.format_time(0)}" if meta else "  (撮影時刻XMLなし)"))
    meteors, rejected = detect(video, params, progress=progress, cancel=cancel)
    res.n_meteors, res.n_rejected = len(meteors), len(rejected)
    log(f"  流星 {len(meteors)} 件 (除外 {len(rejected)} 件)")
    res.outdir.mkdir(parents=True, exist_ok=True)
    save_events(meteors, res.outdir / f"{video.stem}_events.json", str(video), rejected,
                clip_start=meta.time_at(0) if meta else None,
                clock_offset=meta.clock_offset if meta else 0.0)
    opts = dict(export_opts or {})
    for ev in meteors:
        if cancel is not None and cancel():
            from .detect import DetectionCancelled

            raise DetectionCancelled()
        when = f" {meta.format_time(ev.start_sec)}" if meta else ""
        log(f"  #{ev.id}{when} を書き出し中…")
        res.files += export_event(video, ev, res.outdir, meta=meta, **opts)
    if opts.get("digest") and (segs := digest_segments(res.files)):
        log(f"  全流星を1本につなげています ({len(segs)} 本)…")
        res.files.append(make_digest(segs, digest_path(res.outdir, video)))
    return res
