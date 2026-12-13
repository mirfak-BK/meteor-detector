"""検出イベントの前後を含めて動画クリップ・静止画を書き出す。

時刻表示つきのクリップは、OpenCV でフレーム番号を指定して読み、各フレームに
撮影時刻を描いてから ffmpeg (libx264) に標準入力で渡して書き出す。
ffmpeg の drawtext フィルタに依存しないので Homebrew 版 ffmpeg でも動く。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from . import stamp
from .meta import ClipMeta
from .models import MeteorEvent
from .stamp import find_font
from .video import iter_frames, probe

__all__ = ["export_event", "extract_clip", "find_font"]

X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p"]
# Sony 等の PCM 音声は MP4 に入らないため AAC に変換
AAC = ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]


class FFmpegError(RuntimeError):
    pass


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise FFmpegError("ffmpeg が見つかりません (brew install ffmpeg)")
    return exe


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    if r.returncode != 0:
        raise FFmpegError(f"ffmpeg が失敗しました (終了コード {r.returncode}):\n"
                          + (r.stderr.strip()[-1500:] or "(メッセージなし)"))


def _frame_range(event: MeteorEvent, fps: float, n_frames: int,
                 pre: float, post: float) -> tuple[int, int]:
    f0 = max(0, event.start_frame - round(pre * fps))
    f1 = min(n_frames, event.end_frame + 1 + round(post * fps))
    return f0, f1


def extract_clip(video: Path, event: MeteorEvent, out: Path,
                 pre: float = 1.0, post: float = 1.0, copy: bool = False,
                 meta: ClipMeta | None = None, font: str | None = None,
                 **_ignored) -> Path:
    """クリップを書き出す。meta があれば撮影時刻(補正込み)を各フレームに焼き込む。"""
    ffmpeg = _ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    fps = info.fps
    f0, f1 = _frame_range(event, fps, info.frame_count, pre, post)
    ss, dur = f0 / fps, (f1 - f0) / fps

    if meta is None or copy:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-ss", f"{ss:.3f}", "-i", str(video),
               "-t", f"{dur:.3f}", "-map", "0:v:0", "-map", "0:a?", "-dn"]
        cmd += ["-c:v", "copy"] if copy else X264  # copy は高速だがキーフレーム単位でずれる
        _run([*cmd, *AAC, str(out)])
        return out

    font = font or find_font()
    rate = Fraction(fps).limit_denominator(1001)
    cmd = [ffmpeg, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}",
           "-r", f"{rate.numerator}/{rate.denominator}", "-i", "-",
           "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
           "-map", "0:v:0", "-map", "1:a?", "-shortest", *X264, *AAC, str(out)]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
        try:
            for n, frame in iter_frames(video, f0, f1):
                stamp.apply_uint8(frame, meta.format_time(n / fps), font)
                proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            pass
        finally:
            proc.stdin.close()
            code = proc.wait()
        if code != 0:
            err.seek(0)
            msg = err.read().decode(errors="replace").strip()[-1500:]
            raise FFmpegError(f"ffmpeg が失敗しました (終了コード {code}):\n{msg or '(メッセージなし)'}")
    return out


def export_event(video: Path, event: MeteorEvent, outdir: Path, *,
                 clip: bool = True, still: bool = True, fmt: str = "tif",
                 pre: float = 1.0, post: float = 1.0, copy: bool = False,
                 meta: ClipMeta | None = None, timestamp: bool = True,
                 font: str | None = None, **_ignored) -> list[Path]:
    """1つの流星をクリップ・静止画として書き出す(CLI と GUI 共通)。

    timestamp=True かつ meta があれば、クリップと静止画に撮影時刻(補正済み)を入れる。
    """
    from .still import meteor_over_background, save_image

    outdir.mkdir(parents=True, exist_ok=True)
    base = outdir / f"{video.stem}_meteor{event.id:03d}"
    stamp_meta = meta if timestamp else None
    font = font or find_font()
    written: list[Path] = []
    if clip:
        written.append(extract_clip(video, event, base.with_suffix(".mp4"), pre, post, copy,
                                    meta=stamp_meta, font=font))
    if still:
        img = meteor_over_background(video, event.start_frame, event.end_frame + 1)
        if stamp_meta is not None:
            img = stamp.apply_float(img, stamp_meta.format_time(event.start_sec), font)
        written.append(save_image(img, base.with_suffix(f".{fmt}")))
    return written
