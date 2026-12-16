from __future__ import annotations

from pathlib import Path

import click

from . import checkpoint as ckpt
from .detect import DetectParams, detect
from .extract import (
    ASIDE_DIR,
    digest_path,
    digest_segments,
    digest_segments_in,
    event_files,
    export_event,
    make_digest,
    put_aside,
)
from .i18n import T
from .meta import ClipMeta, load_meta
from .models import load_events, load_json, save_events
from .still import composite, save_image
from .video import probe


@click.group()
@click.version_option(package_name="meteor-detector")
def main() -> None:
    """流星検出・切り出し・静止画作成ツール。"""


def _detect_options(f):
    opts = [
        click.option("--scale", default=0.5, show_default=True, help=T("解析時の縮小率")),
        click.option("--sigma", default=6.0, show_default=True, help=T("検出閾値(ノイズσ倍)")),
        click.option("--min-line", default=25, show_default=True,
                     help=T("最小線分長(px)。35mm レンズ基準。20mm なら約14")),
        click.option("--min-extent", default=60, show_default=True,
                     help=T("流星全体の最小の長さ(px)。35mm レンズ基準。20mm なら約34")),
        click.option("--max-frames", type=int, default=None, help=T("これより長いイベントを除外")),
        click.option("--mask", type=click.Path(exists=True, path_type=Path),
                     help=T("解析マスク画像(白=対象)")),
        click.option("--start", "t0", type=float, default=0.0, show_default=True,
                     help=T("検出開始(秒)")),
        click.option("--end", "t1", type=float, default=None, help=T("検出終了(秒)。省略で最後まで")),
        click.option("--workers", type=int, default=0, show_default=True,
                     help=T("並列数 (0 は自動 = meteor bench の結果、未測定なら CPU コア数の半分・最大4)")),
        click.option("--decoder", type=click.Choice(["auto", "ffmpeg", "opencv"]), default="auto",
                     show_default=True, help=T("動画の読み込み方式 (auto: ffmpeg があれば ffmpeg)")),
        click.option("--hwaccel", type=click.Choice(["auto", "none", "videotoolbox",
                                                      "videotoolbox_gpu"]), default="auto",
                     show_default=True,
                     help=T("デコード方式 (auto: meteor bench の結果 / none: ソフトウェア)")),
    ]
    for o in reversed(opts):
        f = o(f)
    return f


def _clock_options(f):
    opts = [
        click.option("--clock-offset", type=float, default=None,
                     help=T("カメラ時計の補正(秒)。正しい時刻 = カメラ時刻 + この値")),
        click.option("--true-time", default=None,
                     help=T("--at の位置での正しい時刻 (例: 22:44:55.20)。補正値を自動計算")),
        click.option("--at", "at_sec", type=float, default=None,
                     help=T("--true-time を指定する動画上の位置(秒)")),
    ]
    for o in reversed(opts):
        f = o(f)
    return f


def _train_opts(on: bool, margin: float, max_sec: float) -> dict | None:
    return {"margin": max(0.0, margin), "max_sec": max(1.0, max_sec)} if on else None


def _box_opts(on: bool, color: str, opacity: float, width: int, on_still: bool,
              shape: str = "ellipse") -> dict | None:
    if not on:
        return None
    from .stamp import parse_color

    try:
        parse_color(color)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--box-color") from None
    if not 0.0 < opacity <= 1.0:
        raise click.BadParameter(T("0 より大きく 1 以下で指定してください"), param_hint="--box-opacity")
    return {"shape": shape, "color": color, "opacity": opacity, "thickness": width,
            "on_still": on_still}


def _apply_clock(meta: ClipMeta | None, clock_offset, true_time, at_sec,
                 default: float = 0.0) -> None:
    if meta is None:
        if clock_offset is not None or true_time:
            click.echo(T("注意: サイドカーXMLがないため時計補正は無視します"), err=True)
        return
    if true_time:
        if at_sec is None:
            raise click.UsageError(T("--true-time には --at (動画上の秒) が必要です"))
        off = meta.set_offset_from_true_time(at_sec, true_time)
        click.echo(T("時計補正: {0:+.2f} 秒 (動画 {1:.2f}s = {2})").format(off, at_sec, true_time))
    elif clock_offset is not None:
        meta.clock_offset = clock_offset
        click.echo(T("時計補正: {0:+.2f} 秒").format(clock_offset))
    else:
        meta.clock_offset = default


@main.command("info")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
def info_cmd(video: Path) -> None:
    """動画の基本情報を表示。"""
    i = probe(video)
    click.echo(f"{i.width}x{i.height}  {i.fps:.3f} fps  {i.frame_count} frames "
               f"({i.frame_count / i.fps:.1f} s)")
    if meta := load_meta(video):
        click.echo(T("録画開始 {0}  ({1})  {2} {3}  TC {4}").format(meta.start.isoformat(), meta.xml.name, meta.model or '', meta.lens or '', meta.timecode_start or '-'))


@main.command("detect")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--out", type=click.Path(path_type=Path), help=T("出力JSON"))
@_detect_options
@_clock_options
@click.option("--resume/--no-resume", default=True, show_default=True,
              help=T("前回中断した検出があれば続きから再開"))
def detect_cmd(video, out, scale, sigma, min_line, min_extent, max_frames, mask, t0, t1, workers=0,
               decoder="auto", hwaccel="auto", clock_offset=None, true_time=None, at_sec=None,
               resume=True) -> None:
    """流星候補を検出して JSON に保存。Ctrl+C で中断しても、同じコマンドで続きから再開できる。"""
    p = DetectParams(scale=scale, sigma=sigma, min_line=min_line, min_extent=min_extent,
                     max_frames=max_frames, mask=mask)
    fps = probe(video).fps
    out = out or Path("output") / f"{video.stem}_events.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cp = ckpt.checkpoint_path(out.parent, video)
    try:
        events, rejected = detect(video, p, start=int(t0 * fps),
                                  end=int(t1 * fps) if t1 else None,
                                  checkpoint=cp, resume=resume, workers=workers,
                                  decoder=decoder, hwaccel=hwaccel)
    except KeyboardInterrupt:
        raise click.ClickException(T("中断しました。同じコマンドをもう一度実行すると続きから再開します")) from None
    meta = load_meta(video)
    _apply_clock(meta, clock_offset, true_time, at_sec)
    if out.is_file():  # 手で直した検出結果(まとめ・番号・余白の指定)を失わないように残す
        moved = put_aside([out])
        click.echo(T("前の検出結果は {0} に移しました").format(moved[0]))
    save_events(events, out, str(video.resolve()), rejected,
                clip_start=meta.time_at(0) if meta else None,
                clock_offset=meta.clock_offset if meta else 0.0)
    for e in events:
        m, sec = divmod(e.start_sec, 60)
        when = T("  撮影 {0}").format(meta.format_time(e.start_sec)) if meta else ""
        click.echo(f"#{e.id:3d}  {int(m):02d}:{sec:05.2f}{when}  ({e.duration_sec:.2f}s, "
                   f"{e.n_frames}f)  bbox={e.bbox}")
    reasons = {}
    for e in rejected:
        reasons[e.reject] = reasons.get(e.reject, 0) + 1
    detail = ", ".join(f"{k}={v}" for k, v in reasons.items()) or T("なし")
    click.echo(T("{0} 件検出 (除外: {1}) → {2}").format(len(events), detail, out))


@main.command("extract")
@click.argument("events_json", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--outdir", type=click.Path(path_type=Path), default=Path("output"))
@click.option("--pre", default=1.0, show_default=True, help=T("前余白(秒)"))
@click.option("--post", default=1.0, show_default=True, help=T("後余白(秒)"))
@click.option("--copy", is_flag=True, help=T("再エンコードせずコピー(高速・位置は粗い)"))
@click.option("--still/--no-still", default=True, show_default=True, help=T("静止画も作る"))
@click.option("--full-still", is_flag=True,
              help=T("切り出した範囲の全フレームを比較明合成した静止画も作る (_full.tif など)"))
@click.option("--format", "fmt", type=click.Choice(["tif", "png", "jpg"]), default="tif",
              show_default=True)
@click.option("--timestamp/--no-timestamp", default=True, show_default=True,
              help=T("サイドカーXMLの撮影時刻を画面下部に表示"))
@click.option("--font", type=click.Path(exists=True), help=T("時刻表示のフォントファイル"))
@click.option("--combined/--no-combined", default=False, show_default=True,
              help=T("静止画 → 動画 の順に1本にした動画も書き出す (_combined.mp4)"))
@click.option("--still-sec", default=1.0, show_default=True, help=T("--combined の静止画の表示時間(秒)"))
@click.option("--audio/--no-audio", default=True, show_default=True,
              help=T("動画に音声を入れる (--no-audio で無音)"))
@click.option("--skip-existing", is_flag=True,
              help=T("すでにある書き出しファイルは作り直さない(中断後の続き用)"))
@click.option("--overwrite", is_flag=True,
              help=T("すでにある書き出しファイルを作り直す(前のファイルは「上書き前」フォルダへ移す)"))
@click.option("--box/--no-box", default=False, show_default=True,
              help=T("まとめ動画の静止画で流星を囲む (既定は始点・終点を囲む楕円)"))
@click.option("--box-shape", type=click.Choice(["ellipse", "rect"]), default="ellipse",
              show_default=True, help=T("枠の形 (ellipse: 始点・終点を囲む楕円 / rect: 四角)"))
@click.option("--box-color", default="#FFD200", show_default=True, help=T("枠の色 (#RRGGBB)"))
@click.option("--box-opacity", default=0.8, show_default=True, help=T("枠の不透明度 (0〜1)"))
@click.option("--box-width", default=0, show_default=True, help=T("枠の太さ(px)。0 は自動"))
@click.option("--box-on-still", is_flag=True, help=T("静止画ファイルにも枠を描く"))
@click.option("--train/--no-train", default=False, show_default=True,
              help=T("流星痕が見えているあいだ後の余白を延ばす(痕の長さを自動で測る)"))
@click.option("--train-margin", default=2.0, show_default=True,
              help=T("--train で、測った痕の長さに加える余裕(秒)"))
@click.option("--train-max", default=60.0, show_default=True, help=T("--train で延ばす上限(秒)"))
@click.option("--digest/--no-digest", default=False, show_default=True,
              help=T("全流星を1本の動画に結合する (_all_meteors.mp4)"))
@_clock_options
def extract_cmd(events_json, outdir, pre, post, copy, still, fmt, timestamp, font, full_still=False,
                combined=False, still_sec=1.0, digest=False, audio=True, skip_existing=False,
                overwrite=False, train=False, train_margin=2.0, train_max=60.0, box=False, box_shape="ellipse",
                box_color="#FFD200", box_opacity=0.8, box_width=0, box_on_still=False,
                clock_offset=None, true_time=None, at_sec=None) -> None:
    """検出結果からクリップと静止画を書き出す。

    時計補正は指定がなければ JSON に保存された値を使う。
    """
    video_str, events = load_events(events_json)
    video = Path(video_str)
    outdir.mkdir(parents=True, exist_ok=True)
    meta = load_meta(video) if timestamp else None
    _apply_clock(meta, clock_offset, true_time, at_sec,
                 default=load_json(events_json).get("clock_offset", 0.0))
    if timestamp:
        if meta is None:
            click.echo(T("注意: サイドカーXMLが見つからないため時刻表示なしで書き出します"), err=True)
        elif copy:
            click.echo(T("注意: --copy では時刻表示できません(再エンコードが必要)"), err=True)
        else:
            click.echo(T("時刻表示: {0} 録画開始(補正後) {1}  補正 {2:+.2f} 秒").format(meta.xml.name, meta.format_time(0), meta.clock_offset))
    for e in events:
        if e.export_id is not None:  # GUI で決めたファイル番号をそのまま使う
            e.id = e.export_id
    existing = [] if skip_existing else [
        f for e in events for f in event_files(outdir, video, e.id, clip=True, still=still,
                                               combined=combined, fmt=fmt,
                                               full_still=full_still) if f.is_file()]
    if existing and not overwrite:
        names = "\n".join(f"  {f.name}" for f in existing[:10])
        more = T("\n  …ほか {0} 個").format(len(existing) - 10) if len(existing) > 10 else ""
        raise click.UsageError(
            T("出力フォルダに同じ名前のファイルが {0} 個あります:\n{1}{2}\n作り直すなら --overwrite(前のファイルは「上書き前」フォルダへ移します)、残すなら --skip-existing を付けてください").format(len(existing), names, more))
    if existing:
        moved = put_aside(existing)
        click.echo(T("前のファイル {0} 個を {1} に移しました").format(len(moved), outdir / ASIDE_DIR))
    written: list[Path] = []
    for e in events:
        files = export_event(video, e, outdir, clip=True, still=still, fmt=fmt, pre=pre,
                             full_still=full_still,
                             post=post, copy=copy, combined=combined, still_sec=still_sec,
                             audio=audio, skip_existing=skip_existing,
                             box=_box_opts(box, box_color, box_opacity, box_width, box_on_still,
                                           box_shape),
                             train=_train_opts(train, train_margin, train_max),
                             meta=meta, timestamp=timestamp, font=font)
        written += files
        note = ""
        if e.post_override is not None:
            note = T("  (後の余白 {0:.1f} 秒を指定)").format(e.post_override)
        elif e.train_sec and e.train_sec > 0.5:
            note = T("  (流星痕 {0:.1f} 秒 → 後の余白を延長)").format(e.train_sec)
        click.echo(f"#{e.id} → " + ", ".join(f.name for f in files) + note)
    if digest and (segs := digest_segments_in(outdir, video, combined)
                   or digest_segments(written)):
        click.echo(f"→ {make_digest(segs, digest_path(outdir, video)).name}")


@main.command("batch")
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--outbase", type=click.Path(path_type=Path), default=None,
              help=T("出力フォルダ (既定 ~/Movies/MeteorDetector)。動画ごとに '撮影日_ファイル名' を作成"))
@click.option("--scale", default=0.5, show_default=True, help=T("解析時の縮小率"))
@click.option("--sigma", default=6.0, show_default=True, help=T("検出閾値(ノイズσ倍)"))
@click.option("--min-line", default=25, show_default=True,
              help=T("最小線分長(px)。35mm レンズ基準。20mm なら約14"))
@click.option("--min-extent", default=60, show_default=True,
              help=T("流星全体の最小の長さ(px)。35mm レンズ基準。20mm なら約34"))
@click.option("--clock-offset", type=float, default=None, help=T("全動画に適用するカメラ時計の補正(秒)"))
@click.option("--timestamp/--no-timestamp", default=True, show_default=True, help=T("撮影時刻を表示"))
@click.option("--clip/--no-clip", default=True, show_default=True, help=T("動画クリップを書き出す"))
@click.option("--still/--no-still", default=True, show_default=True, help=T("静止画を書き出す"))
@click.option("--full-still", is_flag=True,
              help=T("切り出した範囲の全フレームを比較明合成した静止画も作る (_full.tif など)"))
@click.option("--format", "fmt", type=click.Choice(["tif", "png", "jpg"]), default="tif",
              show_default=True)
@click.option("--pre", default=1.0, show_default=True, help=T("前余白(秒)"))
@click.option("--post", default=1.0, show_default=True, help=T("後余白(秒)"))
@click.option("--combined/--no-combined", default=False, show_default=True,
              help=T("静止画 → 動画 の順に1本にした動画も書き出す (_combined.mp4)"))
@click.option("--still-sec", default=1.0, show_default=True, help=T("--combined の静止画の表示時間(秒)"))
@click.option("--audio/--no-audio", default=True, show_default=True,
              help=T("動画に音声を入れる (--no-audio で無音)"))
@click.option("--skip-existing", is_flag=True,
              help=T("すでにある書き出しファイルは作り直さない(中断後の続き用)"))
@click.option("--box/--no-box", default=False, show_default=True,
              help=T("まとめ動画の静止画で流星を囲む (既定は始点・終点を囲む楕円)"))
@click.option("--box-shape", type=click.Choice(["ellipse", "rect"]), default="ellipse",
              show_default=True, help=T("枠の形 (ellipse: 始点・終点を囲む楕円 / rect: 四角)"))
@click.option("--box-color", default="#FFD200", show_default=True, help=T("枠の色 (#RRGGBB)"))
@click.option("--box-opacity", default=0.8, show_default=True, help=T("枠の不透明度 (0〜1)"))
@click.option("--box-width", default=0, show_default=True, help=T("枠の太さ(px)。0 は自動"))
@click.option("--box-on-still", is_flag=True, help=T("静止画ファイルにも枠を描く"))
@click.option("--train/--no-train", default=False, show_default=True,
              help=T("流星痕が見えているあいだ後の余白を延ばす(痕の長さを自動で測る)"))
@click.option("--train-margin", default=2.0, show_default=True,
              help=T("--train で、測った痕の長さに加える余裕(秒)"))
@click.option("--train-max", default=60.0, show_default=True, help=T("--train で延ばす上限(秒)"))
@click.option("--digest/--no-digest", default=False, show_default=True,
              help=T("全流星を1本の動画に結合する (_all_meteors.mp4)"))
@click.option("--skip-done/--no-skip-done", default=True, show_default=True,
              help=T("前回、書き出しまで終わった動画は飛ばす"))
@click.option("--workers", type=int, default=0, show_default=True,
              help=T("並列数 (0 は自動 = meteor bench の結果、未測定なら CPU コア数の半分・最大4)"))
@click.option("--hwaccel", type=click.Choice(["auto", "none", "videotoolbox", "videotoolbox_gpu"]),
              default="auto", show_default=True,
              help=T("デコード方式 (auto: meteor bench の結果 / none: ソフトウェア)"))
def batch_cmd(paths, outbase, scale, sigma, min_line, min_extent, clock_offset, timestamp, clip, still, fmt,
              pre, post, combined, still_sec, audio, skip_existing, box, box_shape, box_color,
              box_opacity, box_width, box_on_still, train, train_margin, train_max, digest,
              skip_done, workers, hwaccel, full_still=False) -> None:
    """動画ファイル・フォルダ(SDカード等)をまとめて、確認なしで検出→書き出し。

    Ctrl+C で中断しても、同じコマンドで続きから再開する(終わった動画は飛ばし、
    途中の動画は検出の途中経過・未作成のファイルから続ける)。
    """
    from .batch import DEFAULT_OUTBASE, find_videos, is_camera_card_path, process_video

    outbase = (outbase or DEFAULT_OUTBASE).expanduser()
    if is_camera_card_path(outbase):
        raise click.UsageError(T("SDカードのカメラ用フォルダには書き出せません。-o で別の場所を指定してください"))
    videos = find_videos(paths)
    if not videos:
        raise click.UsageError(T("動画が見つかりません"))
    click.echo(T("{0} 本の動画を処理します → {1}").format(len(videos), outbase))
    p = DetectParams(scale=scale, sigma=sigma, min_line=min_line, min_extent=min_extent)
    opts = {"clip": clip, "still": still, "full_still": full_still, "fmt": fmt, "pre": pre, "post": post,
            "timestamp": timestamp, "combined": combined, "still_sec": still_sec,
            "digest": digest, "audio": audio, "skip_existing": skip_existing,
            "box": _box_opts(box, box_color, box_opacity, box_width, box_on_still, box_shape),
            "train": _train_opts(train, train_margin, train_max)}
    total_m, errors = 0, 0
    for i, v in enumerate(videos, 1):
        click.echo(f"[{i}/{len(videos)}] {v}")
        try:
            r = process_video(v, outbase, p, export_opts=opts, clock_offset=clock_offset,
                              log=click.echo, skip_done=skip_done, workers=workers,
                              hwaccel=hwaccel)
        except KeyboardInterrupt:
            raise click.ClickException(
                T("中断しました。同じコマンドをもう一度実行すると続きから再開します")) from None
        except Exception as e:  # noqa: BLE001  1本の失敗で全体を止めない
            errors += 1
            click.echo(T("  エラー: {0}").format(e), err=True)
            continue
        total_m += r.n_meteors
        if not r.skipped:
            click.echo(T("  → {0} ({1} ファイル)").format(r.outdir, len(r.files)))
    click.echo(T("完了: 流星 {0} 件").format(total_m) + (T("、エラー {0} 本").format(errors) if errors else ""))


@main.command("bench")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--start", "t0", type=float, default=60.0, show_default=True,
              help=T("測る区間の開始(秒)"))
@click.option("--seconds", type=float, default=30.0, show_default=True, help=T("測る長さ(秒)"))
@click.option("--scale", default=0.5, show_default=True, help=T("解析時の縮小率"))
@click.option("--save/--no-save", default=True, show_default=True,
              help=T("いちばん速い設定を保存し、以後の「自動」で使う"))
@click.option("--legacy/--no-legacy", default=True, show_default=True,
              help=T("従来の OpenCV 方式も測る(比較用。時間がかかる)"))
def bench_cmd(video, t0, seconds, scale, save, legacy) -> None:
    """読み込み方式・並列数ごとの検出の速さを測り、いちばん速い設定を保存する。"""
    import datetime
    import os
    import time

    from . import detect as detect_mod
    from .detect import analysis_size, detect_hits
    from .video import (
        HWACCEL_LABELS,
        available_hwaccels,
        iter_frames_opencv,
        iter_gray_frames,
        opencv_gray,
        save_speed_config,
    )

    # 短い区間でも並列の効果を測れるよう、区間を細かくする(測定のときだけ)
    detect_mod.CHUNK_SEC = max(2.0, seconds / 8)
    info = probe(video)
    start = min(int(t0 * info.fps), max(0, info.frame_count - 2))
    end = min(info.frame_count, start + max(2, int(seconds * info.fps)))
    n = end - start
    p = DetectParams(scale=scale)
    w, h = analysis_size(info, p)
    full = info.frame_count
    cpus = os.cpu_count() or 2
    modes = available_hwaccels()
    click.echo(T("{0}: {1}x{2} {3:.3f}fps 全 {4:.1f} 分 / 測定 {5} フレーム ({6:.0f} 秒分)  CPU {7} コア").format(video.name, info.width, info.height, info.fps, full / info.fps / 60, n, n / info.fps, cpus))
    results: list[tuple[str, int | None, float]] = []  # (方式, 並列数, fps)

    def measure(label: str, fn, mode: str | None = None, workers: int | None = None) -> None:
        t = time.perf_counter()
        try:
            fn()
        except Exception as e:  # noqa: BLE001  使えない方式は飛ばす
            click.echo(T("  {0:34s} 使えません: {1}").format(label, str(e).splitlines()[0][:60]))
            return
        fps = n / (time.perf_counter() - t)
        if mode is not None:
            results.append((mode, workers, fps))
        click.echo(T("  {0:34s} {1:6.1f} fps  → 全体 約 {2:5.1f} 分").format(label, fps, full / fps / 60))

    click.echo(T("■ 読み込みのみ"))
    if legacy:
        measure(T("OpenCV (従来の方式)"),
                lambda: [opencv_gray(f, w, h) for _, f in iter_frames_opencv(video, start, end)])
    for m in modes:
        measure(HWACCEL_LABELS[m],
                lambda m=m: [g for _, g in iter_gray_frames(video, w, h, start, end, m, info.fps)])
    click.echo(T("■ 検出 (読み込み + 解析)"))
    quiet = {"progress": lambda a, b: None}
    base = None
    if legacy:
        t = time.perf_counter()
        detect_hits(video, p, start, end, decoder="opencv", workers=1, **quiet)
        base = n / (time.perf_counter() - t)
        click.echo(T("  {0:34s} {1:6.1f} fps  → 全体 約 {2:5.1f} 分").format(T('OpenCV・1並列 (従来の方式)'), base, full / base / 60))
    counts = sorted({c for c in (1, 2, 4, 8, cpus) if c <= cpus})
    for m in modes:
        for wk in counts:
            measure(T("{0}・{1}並列").format(HWACCEL_LABELS[m], wk), lambda m=m, wk=wk: detect_hits(
                video, p, start, end, decoder="ffmpeg", hwaccel=m, workers=wk, **quiet),
                mode=m, workers=wk)
    if not results:
        return
    best_mode, best_w, best_fps = max(results, key=lambda r: r[2])
    # ほぼ同じ速さ(3%以内)なら並列数の少ないほうを選ぶ(CPU・メモリを空けておく)
    near = [r for r in results if r[2] >= best_fps * 0.97]
    best_mode, best_w, best_fps = min(near, key=lambda r: (r[1], -r[2]))
    click.echo(T("いちばん速い設定: {0}・{1}並列 {2:.1f} fps").format(HWACCEL_LABELS[best_mode], best_w, best_fps)
               + (T(" (従来の {0:.1f} 倍)").format(best_fps / base) if base else "")
               + T("  → 全体 約 {0:.1f} 分").format(full / best_fps / 60))
    if save:
        path = save_speed_config({
            "hwaccel": best_mode, "workers": best_w, "fps": round(best_fps, 1),
            "cpu": cpus, "video": f"{info.width}x{info.height}",
            "measured": datetime.datetime.now().isoformat(timespec="seconds")})
        click.echo(T("この設定を保存しました。以後、読み込み方式・並列数の「自動」で使います ({0})").format(path))
    click.echo(T("※ 並列の測定は短い区間だと準備の時間の割合が大きく、実際より遅めに出ます"))


@main.command("still")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--start", type=float, required=True, help=T("開始(秒)"))
@click.option("--end", type=float, help=T("終了(秒)。省略時は開始位置の1フレーム"))
@click.option("--mode", type=click.Choice(["max", "mean", "median", "single"]),
              default="max", show_default=True)
@click.option("-o", "--out", type=click.Path(path_type=Path), required=True,
              help=T("出力(.tif=16bit / .png / .jpg)"))
def still_cmd(video, start, end, mode, out) -> None:
    """指定区間のフレームから静止画を作成。"""
    fps = probe(video).fps
    s = int(start * fps)
    e = int(end * fps) if end is not None else s + 1
    if end is None:
        mode = "single"
    save_image(composite(video, s, max(e, s + 1), mode), out)
    click.echo(f"→ {out}")


@main.command("run")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--outdir", type=click.Path(path_type=Path), default=Path("output"))
@_detect_options
@_clock_options
@click.option("--timestamp/--no-timestamp", default=True, show_default=True,
              help=T("撮影時刻を表示"))
@click.option("--combined/--no-combined", default=False, show_default=True,
              help=T("静止画 → 動画 の順に1本にした動画も書き出す (_combined.mp4)"))
@click.option("--still-sec", default=1.0, show_default=True, help=T("--combined の静止画の表示時間(秒)"))
@click.option("--audio/--no-audio", default=True, show_default=True,
              help=T("動画に音声を入れる (--no-audio で無音)"))
@click.option("--skip-existing", is_flag=True,
              help=T("すでにある書き出しファイルは作り直さない(中断後の続き用)"))
@click.option("--box/--no-box", default=False, show_default=True,
              help=T("まとめ動画の静止画で流星を囲む (既定は始点・終点を囲む楕円)"))
@click.option("--box-shape", type=click.Choice(["ellipse", "rect"]), default="ellipse",
              show_default=True, help=T("枠の形 (ellipse: 始点・終点を囲む楕円 / rect: 四角)"))
@click.option("--box-color", default="#FFD200", show_default=True, help=T("枠の色 (#RRGGBB)"))
@click.option("--box-opacity", default=0.8, show_default=True, help=T("枠の不透明度 (0〜1)"))
@click.option("--box-width", default=0, show_default=True, help=T("枠の太さ(px)。0 は自動"))
@click.option("--box-on-still", is_flag=True, help=T("静止画ファイルにも枠を描く"))
@click.option("--train/--no-train", default=False, show_default=True,
              help=T("流星痕が見えているあいだ後の余白を延ばす(痕の長さを自動で測る)"))
@click.option("--train-margin", default=2.0, show_default=True,
              help=T("--train で、測った痕の長さに加える余裕(秒)"))
@click.option("--train-max", default=60.0, show_default=True, help=T("--train で延ばす上限(秒)"))
@click.option("--digest/--no-digest", default=False, show_default=True,
              help=T("全流星を1本の動画に結合する (_all_meteors.mp4)"))
@click.option("--overwrite", is_flag=True,
              help=T("すでにある書き出しファイルを作り直す(前のファイルは「上書き前」フォルダへ移す)"))
@click.pass_context
@click.option("--full-still", is_flag=True,
              help=T("切り出した範囲の全フレームを比較明合成した静止画も作る (_full.tif など)"))
def run_cmd(ctx, video, outdir, scale, sigma, min_line, min_extent, max_frames, mask, t0, t1, workers,
            decoder, hwaccel,
            clock_offset, true_time, at_sec, timestamp, combined, still_sec, audio,
            skip_existing, overwrite, box, box_shape, box_color, box_opacity, box_width, box_on_still,
            train, train_margin, train_max, digest, full_still=False) -> None:
    """検出 → 切り出し → 静止画 を一括実行。"""
    js = outdir / f"{video.stem}_events.json"
    ctx.invoke(detect_cmd, video=video, out=js, scale=scale, sigma=sigma,
               min_line=min_line, min_extent=min_extent, max_frames=max_frames, mask=mask,
               t0=t0, t1=t1,
               workers=workers, decoder=decoder, hwaccel=hwaccel, clock_offset=clock_offset,
               true_time=true_time, at_sec=at_sec, resume=True)
    ctx.invoke(extract_cmd, events_json=js, outdir=outdir, pre=1.0, post=1.0,
               copy=False, still=True, fmt="tif", timestamp=timestamp, font=None,
               full_still=full_still,
               combined=combined, still_sec=still_sec, digest=digest, audio=audio,
               skip_existing=skip_existing, overwrite=overwrite, box=box, box_shape=box_shape,
               box_color=box_color,
               box_opacity=box_opacity, box_width=box_width, box_on_still=box_on_still,
               train=train, train_margin=train_margin, train_max=train_max)


@main.command("join")
@click.argument("videos", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False,
                                                                    path_type=Path))
@click.option("-o", "--out", required=True, type=click.Path(dir_okay=False, path_type=Path),
              help=T("結合した動画の保存先 (.mp4)"))
@click.option("--sort-time", is_flag=True,
              help=T("撮影時刻順に並べる(このアプリで書き出した流星の動画のみ。ほかは指定順で最後に)"))
@click.option("--overwrite", is_flag=True,
              help=T("保存先が既にあれば作り直す(前のファイルは「上書き前」フォルダへ移す)"))
@click.option("--no-audio", "mute", is_flag=True, help=T("結合した動画に音声を入れない"))
def join_cmd(videos, out, sort_time, overwrite, mute) -> None:
    """好きな動画を指定した順に1本に結合する(形式が違う動画が混ざっていてもよい)。"""
    from .join import join_videos, sort_by_time

    files = sort_by_time(list(videos)) if sort_time else list(videos)
    if out.suffix.lower() != ".mp4":
        out = out.with_suffix(".mp4")
    if out.exists():
        if not overwrite:
            raise click.UsageError(T("{0} は既にあります。作り直すなら --overwrite を付けてください").format(out))
        click.echo(T("前のファイルは {0} に移しました").format(put_aside([out])[0]))
    out.parent.mkdir(parents=True, exist_ok=True)
    path, reencoded = join_videos(files, out, progress=lambda i, n, msg: click.echo(msg),
                                  audio=not mute)
    click.echo(T("{0} 本を結合しました").format(len(files))
               + (T(" (形式が違う動画があったため、そろえて再エンコード)") if reencoded else "")
               + f" → {path}")



def _translate_help() -> None:
    """コマンドの説明(関数の docstring)も表示の言語にする。"""
    import inspect

    for cmd in [main, *main.commands.values()]:
        if cmd.help:
            cmd.help = T(inspect.cleandoc(cmd.help))


_translate_help()

if __name__ == "__main__":
    main()
