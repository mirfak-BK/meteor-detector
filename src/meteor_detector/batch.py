"""複数の動画を、確認なしで「検出 → 書き出し」まで自動処理する(CLI・GUI 共通)。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import checkpoint as ckpt
from .detect import CancelFn, DetectionCancelled, DetectParams, ProgressFn, detect
from .extract import (
    ASIDE_DIR,
    digest_path,
    digest_segments,
    digest_segments_in,
    export_event,
    make_digest,
    put_aside,
)
from .i18n import T
from .meta import ClipMeta, load_meta
from .models import load_events, mark_completed, read_json, save_events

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
    skipped: bool = False


def process_video(video: Path, outbase: Path, params: DetectParams, *,
                  export_opts: dict | None = None, clock_offset: float | None = None,
                  progress: ProgressFn | None = None, cancel: CancelFn | None = None,
                  log: Callable[[str], None] = print, skip_done: bool = True,
                  resume: bool = True, workers: int = 1, hwaccel: str = "auto",
                  on_count: Callable[[int], None] | None = None) -> VideoResult:
    """1本の動画を検出し、流星すべてを書き出す。

    skip_done … 前回、書き出しまで終わった動画は何もしない
    resume    … 前回中断していれば続きから(検出は途中経過から、書き出しは未作成のファイルだけ)
    中止されたら DetectionCancelled / ExportCancelled を投げる(途中経過は保存済み)。
    """
    from .video import probe

    res = VideoResult(video)
    meta = load_meta(video)
    if meta is not None and clock_offset is not None:
        meta.clock_offset = clock_offset
    res.outdir = output_dir(outbase, video, meta)
    res.outdir.mkdir(parents=True, exist_ok=True)
    json_path = res.outdir / f"{video.stem}_events.json"
    prev = read_json(json_path)
    if skip_done and prev.get("completed"):
        res.skipped = True
        res.n_meteors = len(prev.get("events", []))
        log(T("{0}: 完了済みのためスキップ ({1})").format(video.name, res.outdir.name))
        return res

    info = probe(video)
    log(T("{0}: {1}x{2} {3:.1f} 分").format(video.name, info.width, info.height, info.frame_count / info.fps / 60)
        + (T("  録画開始 {0}").format(meta.format_time(0)) if meta else T("  (撮影時刻XMLなし)")))
    pdict = ckpt.params_dict(params)
    reuse = resume and prev.get("detected") and prev.get("detect_params") == pdict
    if reuse:
        # 前回は検出まで終わって書き出し中に中断 → 検出結果を使い、未作成のファイルだけ書き出す
        _, meteors = load_events(json_path)
        n_rej = len(prev.get("rejected", []))
        log(T("  前回の検出結果で書き出しを再開: 流星 {0} 件").format(len(meteors)))
    else:
        cp = ckpt.checkpoint_path(res.outdir, video)
        if resume and (fr := ckpt.progress_fraction(cp, video, params, 0, info.frame_count)):
            log(T("  前回の続きから検出を再開 (約 {0:.0f}% 検出済み)").format(fr * 100))
        meteors, rejected = detect(video, params, progress=progress, cancel=cancel,
                                   checkpoint=cp, resume=resume, workers=workers,
                                   hwaccel=hwaccel, on_count=on_count)
        n_rej = len(rejected)
        save_events(meteors, json_path, str(video), rejected,
                    clip_start=meta.time_at(0) if meta else None,
                    clock_offset=meta.clock_offset if meta else 0.0,
                    extra={"detected": True, "detect_params": pdict})
        log(T("  流星 {0} 件 (除外 {1} 件)").format(len(meteors), n_rej))
    res.n_meteors, res.n_rejected = len(meteors), n_rej

    opts = dict(export_opts or {})
    if reuse:
        opts["skip_existing"] = True
    elif not opts.get("skip_existing"):
        # 検出し直したので番号が前回と変わる。前回の書き出しファイルは消さずに「上書き前」へ移す
        old = [f for f in res.outdir.glob(f"{video.stem}_*.*")
               if f.is_file() and f.name != json_path.name and ".part." not in f.name
               and not f.name.startswith("._") and f.suffix.lower() in (".mp4", ".tif", ".png", ".jpg")]
        if old:
            put_aside(old)
            log(T("  前回の書き出しファイル {0} 個を「{1}」フォルダへ移しました").format(len(old), ASIDE_DIR))
    for ev in meteors:
        if cancel is not None and cancel():
            raise DetectionCancelled()
        when = f" {meta.format_time(ev.start_sec)}" if meta else ""
        log(T("  #{0}{1} を書き出し中…").format(ev.id, when))
        res.files += export_event(video, ev, res.outdir, meta=meta, cancel=cancel, **opts)
        if ev.train_sec and ev.train_sec > 0.5 and ev.post_override is None:
            log(T("    流星痕 {0:.1f} 秒 → 後の余白を延長").format(ev.train_sec))
    if opts.get("digest") and (segs := digest_segments_in(res.outdir, video,
                                                          bool(opts.get("combined")))
                               or digest_segments(res.files)):
        log(T("  全流星を1本に結合しています ({0} 本)…").format(len(segs)))
        res.files.append(make_digest(segs, digest_path(res.outdir, video)))
    mark_completed(json_path)
    return res
