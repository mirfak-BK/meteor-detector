"""好きな動画を選んで1本につなげる。

このアプリで書き出した動画どうし(同じ設定)なら再エンコードせずにそのままつなげる。
大きさ・フレームレート・音声の有無などが違う動画が混ざるときは、1本ずつ同じ形式に
変換してからつなげる(いちばん大きい画面サイズに合わせる。画質の設定は書き出しと同じ libx264 crf16)。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

from .extract import X264, ExportCancelled, FFmpegError, _ffmpeg, make_digest
from .i18n import T


@dataclass(frozen=True)
class StreamInfo:
    width: int
    height: int
    fps: Fraction
    duration: float
    video_sig: tuple        # これが全部同じなら再エンコードせずにつなげられる
    audio_sig: tuple | None  # 音声なしは None


def stream_info(path: Path) -> StreamInfo:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise FFmpegError(T("ffprobe が見つかりません (brew install ffmpeg)"))
    r = subprocess.run([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json",
                        str(path)], capture_output=True, text=True, errors="replace", check=False)
    if r.returncode != 0:
        raise FFmpegError(T("動画を読めません: {0}\n{1}").format(path.name, r.stderr.strip()[-500:]))
    data = json.loads(r.stdout or "{}")
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise FFmpegError(T("映像がありません: {0}").format(path.name))
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fps = Fraction(v.get("r_frame_rate") or v.get("avg_frame_rate") or "30/1")
    try:
        duration = float(data.get("format", {}).get("duration") or v.get("duration") or 0)
    except ValueError:
        duration = 0.0
    vsig = (v.get("codec_name"), v.get("profile"), v.get("width"), v.get("height"),
            v.get("pix_fmt"), str(fps), v.get("time_base"))
    asig = None if a is None else (a.get("codec_name"), a.get("sample_rate"), a.get("channels"))
    return StreamInfo(int(v["width"]), int(v["height"]), fps, duration, vsig, asig)


# ---------------------------------------------------------------- 撮影時刻
_CLIP = re.compile(r"(.+)_meteor(\d{3,})(?:_combined)?\.mp4$")


def clip_time(path: Path) -> datetime | None:
    """このアプリで書き出した流星の動画なら、その流星の撮影時刻(時計補正込み)。分からなければ None。

    同じフォルダの検出結果 JSON (<動画名>_events.json) から求める。
    """
    m = _CLIP.match(path.name)
    if not m:
        return None
    try:
        data = json.loads((path.parent / f"{m.group(1)}_events.json").read_text(encoding="utf-8"))
        start = datetime.fromisoformat(data["recording_start"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    n = int(m.group(2))
    for d in data.get("events", []) + data.get("rejected", []):
        if isinstance(d, dict) and d.get("export_id") == n:
            try:
                sec = d["start_frame"] / float(d["fps"])
            except (KeyError, TypeError, ZeroDivisionError):
                return None
            return start + timedelta(seconds=sec)  # recording_start は時計補正済みの時刻
    return None


def sort_by_time(files: list[Path]) -> list[Path]:
    """撮影時刻順に並べる。時刻の分からない動画は、元の順のまま最後に置く。"""
    known = [(t, i, f) for i, f in enumerate(files) if (t := clip_time(f)) is not None]
    rest = [f for f in files if clip_time(f) is None]
    known.sort(key=lambda x: (x[0].timestamp(), x[1]))
    return [f for _, _, f in known] + rest


# ---------------------------------------------------------------- つなげる
def _convert(src: Path, dst: Path, w: int, h: int, fps: Fraction, audio: bool,
             src_has_audio: bool, cancel: Callable[[], bool] | None) -> None:
    """1本を、つなげる形式(大きさ・フレームレート・音声)にそろえて書き出す。"""
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}")
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-i", str(src)]
    if audio and not src_has_audio:  # 音声の無い動画には無音を付ける(全部に音声が無いとつなげられない)
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest",
                "-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-map", "0:v:0"] + (["-map", "0:a:0"] if audio else [])
    cmd += ["-vf", vf, *X264, "-r", str(fps), "-video_track_timescale", str(fps.numerator)]
    cmd += (["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"] if audio else ["-an"])
    cmd += ["-movflags", "+faststart", str(dst)]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                         errors="replace")
    try:
        while True:
            try:
                p.wait(timeout=0.3)
                break
            except subprocess.TimeoutExpired:
                if cancel is not None and cancel():
                    p.kill()
                    p.wait()
                    raise ExportCancelled() from None
        err = p.stderr.read() if p.stderr else ""
        if p.returncode != 0:
            raise FFmpegError(T("{0} の変換に失敗しました:\n{1}").format(src.name, err.strip()[-1000:]))
    finally:
        if p.poll() is None:
            p.kill()


def join_videos(files: list[Path], out: Path,
                progress: Callable[[int, int, str], None] | None = None,
                cancel: Callable[[], bool] | None = None,
                audio: bool = True) -> tuple[Path, bool]:
    """files をこの順に1本につなげて out に保存する。(out, 再エンコードしたか) を返す。

    audio=False なら音声を入れない(音声の有無が違う動画も、映像の形式が同じなら再エンコードなし)。

    out が既にあるかどうかは呼ぶ側で確かめること(ここでは置き換える)。
    """
    files = [Path(f) for f in files]
    if len(files) < 1:
        raise ValueError(T("つなげる動画がありません"))
    if any(f.resolve() == out.resolve() for f in files):
        raise ValueError(T("つなげる動画と同じファイルには保存できません: {0}").format(out.name))
    note = progress or (lambda i, n, msg: None)
    infos = [stream_info(f) for f in files]
    same = (len({i.video_sig for i in infos}) == 1
            and (not audio or len({i.audio_sig for i in infos}) == 1))
    if same:
        note(0, 1, T("つなげています…"))
        return make_digest(files, out, audio=audio), False

    # 形式がそろっていない: いちばん大きい画面サイズと、いちばん多いフレームレート(同数なら先の動画)に
    # そろえる。流星の細部を残すため、小さい動画を大きくする方を選ぶ
    big = max(infos, key=lambda i: i.width * i.height)
    w, h = big.width, big.height
    rates = [i.fps for i in infos]
    fps = max(rates, key=lambda r: (rates.count(r), -rates.index(r)))
    audio = audio and any(i.audio_sig is not None for i in infos)
    tmpdir = Path(tempfile.mkdtemp(prefix=".meteor_join_", dir=out.parent))
    try:
        parts = []
        for k, (f, info) in enumerate(zip(files, infos, strict=True)):
            if cancel is not None and cancel():
                raise ExportCancelled()
            note(k, len(files) + 1, T("形式をそろえています ({0}/{1}) {2}").format(k + 1, len(files), f.name))
            dst = tmpdir / f"{k:04d}.mp4"
            _convert(f, dst, w, h, fps, audio, info.audio_sig is not None, cancel)
            parts.append(dst)
        note(len(files), len(files) + 1, T("つなげています…"))
        return make_digest(parts, out), True
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
