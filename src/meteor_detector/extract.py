"""検出イベントの前後を含めて動画クリップ・静止画を書き出す。

時刻表示つきのクリップは、OpenCV でフレーム番号を指定して読み、各フレームに
撮影時刻を描いてから ffmpeg (libx264) に標準入力で渡して書き出す。
ffmpeg の drawtext フィルタに依存しないので Homebrew 版 ffmpeg でも動く。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import stamp
from .i18n import T
from .meta import ClipMeta
from .models import MeteorEvent
from .stamp import find_font
from .video import iter_frames, probe

__all__ = ["ExportCancelled", "export_event", "extract_clip", "find_font", "make_digest"]

X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p"]
# Sony 等の PCM 音声は MP4 に入らないため AAC に変換
AAC = ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
MUTE = ["-an", "-movflags", "+faststart"]  # 音声なしで書き出す


class FFmpegError(RuntimeError):
    pass


class ExportCancelled(Exception):
    """ユーザーが書き出しを中止した。"""


def part_path(out: Path) -> Path:
    """書き出し中の一時ファイル名(完成したら正式な名前に変える。中断しても壊れた完成品が残らない)。"""
    return out.with_name(f"{out.stem}.part{out.suffix}")


ASIDE_DIR = T("上書き前")


def put_aside(files: list[Path]) -> list[Path]:
    """作り直す前のファイルを、同じフォルダの「上書き前」フォルダへ移す(消さない)。移した先を返す。

    同じ名前が既にあれば _2, _3 … を付けて、前に移したものも残す。
    """
    moved = []
    for f in files:
        if not f.is_file():
            continue
        keep = f.parent / ASIDE_DIR
        keep.mkdir(exist_ok=True)
        dst, k = keep / f.name, 2
        while dst.exists():
            dst = keep / f"{f.stem}_{k}{f.suffix}"
            k += 1
        os.replace(f, dst)
        moved.append(dst)
    return moved


def _finish(part: Path, out: Path) -> Path:
    os.replace(part, out)
    return out


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise FFmpegError(T("ffmpeg が見つかりません (brew install ffmpeg)"))
    return exe


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    if r.returncode != 0:
        raise FFmpegError(T("ffmpeg が失敗しました (終了コード {0}):\n").format(r.returncode)
                          + (r.stderr.strip()[-1500:] or T("(メッセージなし)")))


def _frame_range(event: MeteorEvent, fps: float, n_frames: int,
                 pre: float, post: float) -> tuple[int, int]:
    f0 = max(0, event.start_frame - round(pre * fps))
    f1 = min(n_frames, event.end_frame + 1 + round(post * fps))
    return f0, f1


@lru_cache(maxsize=32)
def has_audio(video: Path) -> bool:
    """音声トラックがあるか(ffprobe が無ければ「ある」とみなす)。"""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return True
    r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a", "-show_entries",
                        "stream=index", "-of", "csv=p=0", str(video)],
                       capture_output=True, text=True, check=False)
    return bool(r.stdout.strip())


def extract_clip(video: Path, event: MeteorEvent, out: Path,
                 pre: float = 1.0, post: float = 1.0, copy: bool = False,
                 meta: ClipMeta | None = None, font: str | None = None,
                 lead_still: np.ndarray | None = None, lead_sec: float = 1.0,
                 stamp_pos: str = "bottom",
                 audio: bool = True, cancel: Callable[[], bool] | None = None,
                 **_ignored) -> Path:
    """クリップを書き出す。

    meta があれば撮影時刻(補正込み)を各フレームに焼き込む。
    lead_still (uint8 BGR, 動画と同じ大きさ) を渡すと、先頭にその静止画を lead_sec 秒
    表示してから動画を続ける(音声は静止画の分だけ遅らせる)。
    audio=False なら音声を入れない。cancel() が True を返すと中止(ExportCancelled)。
    書き出し中は .part 付きの一時ファイルに書き、完成してから out に名前を変える。
    """
    ffmpeg = _ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(out)
    info = probe(video)
    fps = info.fps
    f0, f1 = _frame_range(event, fps, info.frame_count, pre, post)
    ss, dur = f0 / fps, (f1 - f0) / fps

    if (meta is None and lead_still is None) or copy:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-ss", f"{ss:.3f}", "-i", str(video),
               "-t", f"{dur:.3f}", "-map", "0:v:0", "-dn"]
        if audio:
            cmd += ["-map", "0:a?"]
        cmd += ["-c:v", "copy"] if copy else X264  # copy は高速だがキーフレーム単位でずれる
        try:
            _run([*cmd, *(AAC if audio else MUTE), str(part)])
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        return _finish(part, out)

    font = font or find_font()
    rate = Fraction(fps).limit_denominator(1001)
    n_lead = max(1, round(lead_sec * fps)) if lead_still is not None else 0
    cmd = [ffmpeg, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}",
           "-r", f"{rate.numerator}/{rate.denominator}", "-i", "-",
           "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(video), "-map", "0:v:0"]
    if audio and has_audio(video):
        cmd += ["-map", "1:a:0"]
        if n_lead:
            # 静止画の分だけ音声を遅らせ、動画と同じ長さまで無音で埋める。
            # 終わりの無い apad と -shortest の組み合わせは、新しい ffmpeg では
            # 「No space left on device」で失敗することがあるので、長さを決めて埋める。
            ms = round(n_lead / fps * 1000)
            total = (n_lead + (f1 - f0)) / fps
            af = f"adelay=delays={ms}:all=1,apad=whole_dur={total:.3f},atrim=duration={total:.3f}"
            cmd += ["-af", af, *X264, *AAC, str(part)]
        else:
            cmd += ["-shortest", *X264, *AAC, str(part)]
    else:
        cmd += [*X264, *MUTE, str(part)]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
        try:
            try:
                if n_lead:
                    still = np.ascontiguousarray(lead_still).tobytes()
                    for _ in range(n_lead):
                        proc.stdin.write(still)
                for n, frame in iter_frames(video, f0, f1):
                    if cancel is not None and cancel():
                        raise ExportCancelled()
                    if meta is not None:
                        stamp.apply_uint8(frame, meta.format_time(n / fps), font, stamp_pos)
                    proc.stdin.write(frame.tobytes())
            except BrokenPipeError:
                pass  # ffmpeg が先に終了した。下で終了コードとメッセージを確認する
            proc.stdin.close()
            code = proc.wait()
            if code != 0:
                err.seek(0)
                msg = err.read().decode(errors="replace").strip()[-1500:]
                raise FFmpegError(T("ffmpeg が失敗しました (終了コード {0}):\n{1}").format(code, msg or T('(メッセージなし)')))
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            part.unlink(missing_ok=True)
            raise
    return _finish(part, out)


def make_digest(segments: list[Path], out: Path, audio: bool = True) -> Path:
    """同じ設定で書き出した動画を結合して1本にする(再エンコードなし)。audio=False で音声を除く。"""
    if not segments:
        raise ValueError(T("結合する動画がありません"))
    ffmpeg = _ffmpeg()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for seg in segments:
            f.write("file '" + str(Path(seg).resolve()).replace("'", "'\\''") + "'\n")
        lst = f.name
    part = part_path(out)
    try:
        _run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
              "-c", "copy", *([] if audio else ["-an"]), "-movflags", "+faststart", str(part)])
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    finally:
        Path(lst).unlink(missing_ok=True)
    return _finish(part, out)


def digest_path(outdir: Path, video: Path) -> Path:
    return outdir / f"{video.stem}_all_meteors.mp4"


def digest_segments(files: list[Path]) -> list[Path]:
    """書き出したファイルから、結合する動画を選ぶ(静止画付き動画があればそちらを優先)。"""
    combined = [f for f in files if f.name.endswith("_combined.mp4")]
    if combined:
        return combined
    return [f for f in files if f.suffix == ".mp4" and not f.name.endswith("_all_meteors.mp4")]


def _time_order(outdir: Path, video: Path) -> dict[int, int]:
    """出力フォルダの検出結果 JSON から、ファイル番号 → 流星の始まりのフレーム。

    除外から後でチェックした流星などは番号が最後に付くので、番号順ではなく時刻順に並べるのに使う。
    """
    import json

    try:
        data = json.loads((outdir / f"{video.stem}_events.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {d["export_id"]: d["start_frame"]
            for d in data.get("events", []) + data.get("rejected", [])
            if isinstance(d, dict) and d.get("export_id") is not None and "start_frame" in d}


def _sort_by_time(items: list[tuple[int, Path]], outdir: Path, video: Path) -> list[Path]:
    order = _time_order(outdir, video)
    # 時刻の分かるものは時刻順、分からないものは番号順でその後ろ
    return [f for _, _, f in sorted((order.get(i, float("inf")), i, f) for i, f in items)]


def digest_segments_in(outdir: Path, video: Path, prefer_combined: bool) -> list[Path]:
    """出力フォルダにある、この動画の全流星の動画(時刻順)。一部だけ書き出し直しても全流星を結合する。"""
    import re

    pat = re.compile(re.escape(video.stem) + r"_meteor(\d{3,})" +
                     ("_combined" if prefer_combined else "") + r"\.mp4$")
    found = [(int(m.group(1)), f) for f in outdir.glob(f"{video.stem}_meteor*.mp4")
             if (m := pat.match(f.name))]
    return _sort_by_time(found, outdir, video)


def event_files(outdir: Path, video: Path, export_id: int, *, clip: bool = True,
                still: bool = True, combined: bool = False, fmt: str = "tif",
                full_still: bool = False) -> list[Path]:
    """export_event が作るファイル名(番号 export_id の流星)。"""
    base = outdir / f"{video.stem}_meteor{export_id:03d}"
    return ([base.with_suffix(".mp4")] if clip else []) \
        + ([base.with_suffix(f".{fmt}")] if still else []) \
        + ([base.with_name(base.name + "_combined.mp4")] if combined else []) \
        + ([base.with_name(f"{base.name}_full.{fmt}")] if full_still else [])


def selected_digest_path(outdir: Path, video: Path, name: str) -> Path:
    """チェックした流星だけを結合した動画のファイル名 (<動画名>_<name>.mp4)。"""
    import re

    name = re.sub(r'[\\/:*?"<>|]+', "_", name.strip()) or "selected"
    return outdir / f"{video.stem}_{name}.mp4"


def selected_segments(outdir: Path, video: Path, ids: list[int],
                      prefer_combined: bool) -> tuple[list[Path], list[int]]:
    """番号 ids の流星の動画(時刻順)と、見つからなかった番号。"""
    found, missing = [], []
    for i in sorted(ids):
        cands = ([outdir / f"{video.stem}_meteor{i:03d}_combined.mp4"] if prefer_combined else [])
        cands.append(outdir / f"{video.stem}_meteor{i:03d}.mp4")
        f = next((c for c in cands if c.is_file()), None)
        if f is None:
            missing.append(i)
        else:
            found.append((i, f))
    return _sort_by_time(found, outdir, video), missing


def export_event(video: Path, event: MeteorEvent, outdir: Path, *,
                 clip: bool = True, still: bool = True, fmt: str = "tif",
                 pre: float = 1.0, post: float = 1.0, copy: bool = False,
                 combined: bool = False, still_sec: float = 1.0, audio: bool = True,
                 full_still: bool = False,
                 meta: ClipMeta | None = None, timestamp: bool = True,
                 font: str | None = None, skip_existing: bool = False,
                 box: dict | None = None, train: dict | None = None,
                 cancel: Callable[[], bool] | None = None, **_ignored) -> list[Path]:
    """1つの流星を書き出す(CLI と GUI 共通)。

    clip     … 流星の前後の動画 (_meteorNNN.mp4)
    still    … 比較明合成の静止画 (_meteorNNN.tif 等)
    combined … 静止画を still_sec 秒表示 → 動画 の順に1本にした動画 (_meteorNNN_combined.mp4)
    full_still … 切り出した範囲(前後の余白・流星痕の延長を含む)の全フレームの比較明合成
                 (_meteorNNN_full.tif 等)。流星痕も写るが、長いと星も線になる
    timestamp=True かつ meta があれば、すべてに撮影時刻(補正済み)を入れる。
    audio=False なら動画を無音で書き出す。
    skip_existing=True なら、すでにあるファイルは作り直さない(中断後の続きの書き出し用)。
    train … {"max_sec": 60} を渡すと流星痕の長さを測り、痕が消えるまで後の余白を延ばす。
            event.post_override(流星ごとの指定)があればそちらを優先。
    box … 流星を囲む設定 {"shape": "ellipse"|"rect", "color": "#FFD200", "opacity": 0.8,
          "thickness": 0, "on_still": False}。楕円は流星の始点・終点を囲む向きで描く。まとめ動画の静止画に描き、on_still=True なら静止画ファイルにも描く。
    """
    from .still import lighten, meteor_over_background, save_image
    from .train import effective_post

    # 流星ごとの指定、または流星痕が消えるまで後の余白を延ばす
    if train or event.post_override is not None:
        post = effective_post(event, post, train, video)

    outdir.mkdir(parents=True, exist_ok=True)
    base = outdir / f"{video.stem}_meteor{event.id:03d}"
    stamp_meta = meta if timestamp else None
    font = font or find_font()
    targets = {
        "clip": base.with_suffix(".mp4") if clip else None,
        "still": base.with_suffix(f".{fmt}") if still else None,
        "combined": base.with_name(base.name + "_combined.mp4") if combined else None,
        "full": base.with_name(f"{base.name}_full.{fmt}") if full_still else None,
    }
    todo = {k: t for k, t in targets.items()
            if t is not None and not (skip_existing and t.exists())}
    written = [t for k, t in targets.items() if t is not None and k not in todo]

    def check() -> None:
        if cancel is not None and cancel():
            raise ExportCancelled()

    check()
    pos = "bottom"
    if stamp_meta is not None:  # 時刻を流星(と枠)に重ならない位置に置く
        info = probe(video)
        pts = stamp.avoid_points(event.bbox, [(h.x1, h.y1, h.x2, h.y2) for h in event.hits],
                                 event.endpoints(), info.width, info.height, box)
        pos = stamp.choose_position(stamp_meta.format_time(event.start_sec), info.width,
                                    info.height, pts, font)
    if "clip" in todo:
        written.append(extract_clip(video, event, todo["clip"], pre, post, copy,
                                    meta=stamp_meta, font=font, audio=audio, cancel=cancel,
                                    stamp_pos=pos))
        check()
    img = None
    if "still" in todo or "combined" in todo:
        img = meteor_over_background(video, event.start_frame, event.end_frame + 1)
        if stamp_meta is not None:
            img = stamp.apply_float(img, stamp_meta.format_time(event.start_sec), font, pos)
        check()
    boxed = None
    if box is not None and img is not None:
        boxed = stamp.draw_highlight_float(
            img, event.bbox, event.endpoints(), box.get("color", stamp.DEFAULT_BOX_COLOR),
            box.get("opacity", 0.8), int(box.get("thickness", 0)), box.get("shape", "ellipse"))
    if "still" in todo:
        part = part_path(todo["still"])
        try:
            save_image(boxed if (boxed is not None and box.get("on_still")) else img, part)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        written.append(_finish(part, todo["still"]))
    if "full" in todo:
        info = probe(video)
        f0, f1 = _frame_range(event, info.fps, info.frame_count, pre, post)
        try:
            full = lighten(video, f0, f1, cancel=cancel)
        except InterruptedError:
            raise ExportCancelled() from None
        if stamp_meta is not None:
            full = stamp.apply_float(full, stamp_meta.format_time(event.start_sec), font, pos)
        if box is not None and box.get("on_still"):
            full = stamp.draw_highlight_float(
                full, event.bbox, event.endpoints(), box.get("color", stamp.DEFAULT_BOX_COLOR),
                box.get("opacity", 0.8), int(box.get("thickness", 0)), box.get("shape", "ellipse"))
        part = part_path(todo["full"])
        try:
            save_image(full, part)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        written.append(_finish(part, todo["full"]))
        check()
    if "combined" in todo:
        lead_img = boxed if boxed is not None else img
        lead = cv2.cvtColor((np.clip(lead_img, 0, 1) * 255 + 0.5).astype(np.uint8),
                            cv2.COLOR_RGB2BGR)
        written.append(extract_clip(video, event, todo["combined"], pre, post, meta=stamp_meta,
                                    font=font, lead_still=lead, lead_sec=still_sec, audio=audio,
                                    cancel=cancel, stamp_pos=pos))
    order = [t for t in targets.values() if t is not None]
    return sorted(written, key=order.index)
