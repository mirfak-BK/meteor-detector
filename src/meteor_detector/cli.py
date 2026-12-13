from __future__ import annotations

from pathlib import Path

import click

from .detect import DetectParams, detect
from .extract import extract_clip
from .models import load_events, save_events
from .still import composite, meteor_over_background, save_image
from .video import probe


@click.group()
@click.version_option(package_name="meteor-detector")
def main() -> None:
    """流星検出・切り出し・静止画作成ツール。"""


def _detect_options(f):
    opts = [
        click.option("--scale", default=0.5, show_default=True, help="解析時の縮小率"),
        click.option("--sigma", default=6.0, show_default=True, help="検出閾値(ノイズσ倍)"),
        click.option("--min-line", default=25, show_default=True, help="最小線分長(px)"),
        click.option("--max-frames", type=int, default=None, help="これより長いイベントを除外"),
        click.option("--mask", type=click.Path(exists=True, path_type=Path),
                     help="解析マスク画像(白=対象)"),
    ]
    for o in reversed(opts):
        f = o(f)
    return f


@main.command("info")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
def info_cmd(video: Path) -> None:
    """動画の基本情報を表示。"""
    i = probe(video)
    click.echo(f"{i.width}x{i.height}  {i.fps:.3f} fps  {i.frame_count} frames "
               f"({i.frame_count / i.fps:.1f} s)")


@main.command("detect")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--out", type=click.Path(path_type=Path), help="出力JSON")
@_detect_options
def detect_cmd(video, out, scale, sigma, min_line, max_frames, mask) -> None:
    """流星候補を検出して JSON に保存。"""
    p = DetectParams(scale=scale, sigma=sigma, min_line=min_line,
                     max_frames=max_frames, mask=mask)
    events = detect(video, p)
    out = out or Path("output") / f"{video.stem}_events.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_events(events, out, str(video.resolve()))
    for e in events:
        click.echo(f"#{e.id:3d}  {e.start_sec:8.2f}s - {e.end_sec:8.2f}s  "
                   f"frames {e.start_frame}-{e.end_frame}  bbox={e.bbox}")
    click.echo(f"{len(events)} 件検出 → {out}")


@main.command("extract")
@click.argument("events_json", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--outdir", type=click.Path(path_type=Path), default=Path("output"))
@click.option("--pre", default=1.0, show_default=True, help="前余白(秒)")
@click.option("--post", default=1.0, show_default=True, help="後余白(秒)")
@click.option("--copy", is_flag=True, help="再エンコードせずコピー(高速・位置は粗い)")
@click.option("--still/--no-still", default=True, show_default=True, help="静止画も作る")
@click.option("--format", "fmt", type=click.Choice(["tif", "png", "jpg"]), default="tif",
              show_default=True)
def extract_cmd(events_json, outdir, pre, post, copy, still, fmt) -> None:
    """検出結果からクリップと静止画を書き出す。"""
    video_str, events = load_events(events_json)
    video = Path(video_str)
    outdir.mkdir(parents=True, exist_ok=True)
    for e in events:
        base = outdir / f"{video.stem}_meteor{e.id:03d}"
        extract_clip(video, e, base.with_suffix(".mp4"), pre, post, copy)
        if still:
            img = meteor_over_background(video, e.start_frame, e.end_frame + 1)
            save_image(img, base.with_suffix(f".{fmt}"))
        click.echo(f"#{e.id} → {base}.*")


@main.command("still")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--start", type=float, required=True, help="開始(秒)")
@click.option("--end", type=float, help="終了(秒)。省略時は開始位置の1フレーム")
@click.option("--mode", type=click.Choice(["max", "mean", "median", "single"]),
              default="max", show_default=True)
@click.option("-o", "--out", type=click.Path(path_type=Path), required=True,
              help="出力(.tif=16bit / .png / .jpg)")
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
@click.pass_context
def run_cmd(ctx, video, outdir, scale, sigma, min_line, max_frames, mask) -> None:
    """検出 → 切り出し → 静止画 を一括実行。"""
    js = outdir / f"{video.stem}_events.json"
    ctx.invoke(detect_cmd, video=video, out=js, scale=scale, sigma=sigma,
               min_line=min_line, max_frames=max_frames, mask=mask)
    ctx.invoke(extract_cmd, events_json=js, outdir=outdir, pre=1.0, post=1.0,
               copy=False, still=True, fmt="tif")


if __name__ == "__main__":
    main()
