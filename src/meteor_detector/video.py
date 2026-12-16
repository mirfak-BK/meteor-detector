from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .i18n import T


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int


def probe(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(T("動画を開けません: {0}").format(path))
    info = VideoInfo(
        path=path,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return info


def iter_frames(path: Path, start: int = 0, end: int | None = None,
                hwaccel: str = "auto") -> Iterator[tuple[int, np.ndarray]]:
    """(フレーム番号, BGR画像) を順に返す。end は含まない。

    フレーム番号は動画のタイムスタンプ(番号 = 時刻 × fps)に一致させるため、ffmpeg があれば
    ffmpeg で読む(検出と同じ番号の付け方)。OpenCV の番号指定シークは、途中で読めない
    フレームがある動画などで 1 フレームずれることがある。
    """
    if ffmpeg_exe() is not None:
        info = probe(path)
        yield from _ffmpeg_frames(path, start, end, resolve_hwaccel(hwaccel, gray=False),
                                  info.fps, info.width, info.height, 3, None, "bgr24")
    else:
        yield from iter_frames_opencv(path, start, end)


def iter_frames_opencv(path: Path, start: int = 0,
                       end: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """OpenCV で読む(ffmpeg が無いとき・従来方式との比較用)。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(T("動画を開けません: {0}").format(path))
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    idx = start
    try:
        while end is None or idx < end:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


# ---------------------------------------------------------------- ffmpeg による高速読み込み
# 4K 動画を OpenCV で読むと、カラー画像を1枚ずつ丸ごと作るためデコードが処理時間の大半を占める。
# 検出に必要なのは縮小したグレー画像だけなので、ffmpeg に縮小・グレー化まで任せて受け取る。
# Mac では VideoToolbox(ハードウェアデコード)を使う。

def ffmpeg_exe() -> str | None:
    import shutil

    return shutil.which("ffmpeg")


HWACCEL_LABELS = {
    "auto": T("自動"),
    "none": T("ソフトウェア"),
    "videotoolbox": T("ハードウェア (VideoToolbox)"),
    "videotoolbox_gpu": T("ハードウェア + GPU で縮小"),
}


def speed_config_path() -> Path:
    """meteor bench の結果(いちばん速い設定)の保存場所。"""
    import sys

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "MeteorDetector" / "speed.json"
    return Path.home() / ".config" / "meteor-detector" / "speed.json"


def load_speed_config() -> dict:
    import json

    try:
        return json.loads(speed_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_speed_config(data: dict) -> Path:
    import json

    p = speed_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


_filter_cache: dict[str, bool] = {}


def has_filter(name: str) -> bool:
    """ffmpeg にそのフィルタがあるか。"""
    import subprocess

    if name not in _filter_cache:
        exe = ffmpeg_exe()
        ok = False
        if exe:
            r = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True, text=True,
                               check=False)
            ok = any(line.split()[1:2] == [name] for line in r.stdout.splitlines()
                     if len(line.split()) > 1)
        _filter_cache[name] = ok
    return _filter_cache[name]


def available_hwaccels() -> list[str]:
    """この環境で使える読み込み方式("auto" を除く)。"""
    import sys

    modes = ["none"]
    if sys.platform == "darwin":
        modes.append("videotoolbox")
        if has_filter("scale_vt"):
            modes.append("videotoolbox_gpu")
    return modes


def resolve_hwaccel(hwaccel: str = "auto", gray: bool = True) -> str:
    """"auto" を実際の方式に決める。

    auto: meteor bench でいちばん速かった方式。測っていなければ Mac は VideoToolbox。
    gray=False(フル解像度のカラーで読むとき)は GPU 縮小が使えないので VideoToolbox にする。
    """
    import sys

    mode = hwaccel
    if mode == "auto":
        mode = load_speed_config().get("hwaccel") or ("videotoolbox" if sys.platform == "darwin"
                                                      else "none")
    if mode not in HWACCEL_LABELS or mode == "auto":
        mode = "none"
    if mode == "videotoolbox_gpu" and (not gray or not has_filter("scale_vt")):
        mode = "videotoolbox"
    if mode != "none" and sys.platform != "darwin":
        mode = "none"
    return mode


def hwaccel_args(mode: str) -> list[str]:
    """resolve_hwaccel() で決めた方式の ffmpeg 入力オプション。"""
    if mode == "videotoolbox":
        return ["-hwaccel", "videotoolbox"]
    if mode == "videotoolbox_gpu":
        # デコードした画像を GPU 上に置いたまま縮小し、小さくしてから取り出す
        return ["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"]
    return []


def iter_gray_frames(path: Path, width: int, height: int, start: int = 0,
                     end: int | None = None, hwaccel: str = "auto",
                     fps: float | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """(フレーム番号, 縮小済みグレー画像 uint8) を順に返す。end は含まない。

    グレーは動画の Y(輝度)そのもの。OpenCV の BGR→グレーとは尺度が違うので、
    明るさの比較には luma_gain() を使う。
    """
    fps = fps or probe(path).fps
    mode = resolve_hwaccel(hwaccel, gray=True)
    if mode == "videotoolbox_gpu":
        vf = f"scale_vt=w={width}:h={height},hwdownload,format=nv12,format=gray"
    else:
        vf = f"scale={width}:{height}:flags=area,format=gray"
    yield from _ffmpeg_frames(path, start, end, mode, fps, width, height, 1, vf, "gray")


def _ffmpeg_frames(path: Path, start: int, end: int | None, mode: str, fps: float,
                   width: int, height: int, channels: int, vf: str | None,
                   pix_fmt: str) -> Iterator[tuple[int, np.ndarray]]:
    import subprocess

    exe = ffmpeg_exe()
    if exe is None:
        raise RuntimeError(T("ffmpeg が見つかりません"))
    cmd = [exe, "-nostdin", "-loglevel", "error", *hwaccel_args(mode)]
    if start > 0:
        # 半フレーム手前の時刻を指定すると、ちょうど start 番目(時刻 start/fps)のフレームから出てくる
        cmd += ["-ss", f"{(start - 0.5) / fps:.6f}"]
    cmd += ["-i", str(path), "-map", "0:v:0"]
    if end is not None:
        cmd += ["-frames:v", str(max(0, end - start))]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    size = width * height * channels
    shape = (height, width) if channels == 1 else (height, width, channels)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            bufsize=min(size * 2, 1 << 26))
    idx = start
    try:
        while end is None or idx < end:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield idx, np.frombuffer(buf, np.uint8).reshape(shape).copy() if channels == 3 \
                else np.frombuffer(buf, np.uint8).reshape(shape)
            idx += 1
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
        proc.stderr.close()
        proc.wait()
        if idx == start and err:
            raise RuntimeError(T("ffmpeg で動画を読めません: {0}").format(err[-500:]))


def opencv_gray(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if (g.shape[1], g.shape[0]) != (width, height):
        g = cv2.resize(g, (width, height), interpolation=cv2.INTER_AREA)
    return g


_gain_cache: dict[tuple, float] = {}


def luma_gain(path: Path, width: int, height: int, hwaccel: str = "auto") -> float:
    """OpenCV のグレー ≒ gain × ffmpeg の Y となる gain(明るさの差の尺度合わせ用)。

    動画の 10% の位置のフレームを両方の方法で読み、輝度差の比を求める。
    求められなければ 1.0。
    """
    st = path.stat()
    key = (str(path), st.st_size, width, height)
    if key in _gain_cache:
        return _gain_cache[key]
    gain = 1.0
    try:
        info = probe(path)
        n = max(1, int(info.frame_count * 0.1))
        cv = next(opencv_gray(f, width, height) for _, f in iter_frames(path, n, n + 1))
        ff = next(g for _, g in iter_gray_frames(path, width, height, n, n + 1, hwaccel,
                                                 info.fps))
        a, b = cv.astype(np.float32).ravel(), ff.astype(np.float32).ravel()
        a, b = a - a.mean(), b - b.mean()
        denom = float((b * b).sum())
        if denom > 0:
            g = float((a * b).sum() / denom)
            if 0.2 < g < 5.0:
                gain = g
    except (StopIteration, RuntimeError, OSError):
        pass
    _gain_cache[key] = gain
    return gain
