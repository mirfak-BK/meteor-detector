"""検出イベントの前後を含めて動画クリップを切り出す(ffmpeg使用)。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .models import MeteorEvent


def extract_clip(video: Path, event: MeteorEvent, out: Path,
                 pre: float = 1.0, post: float = 1.0, copy: bool = False) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg が見つかりません (brew install ffmpeg)")
    ss = max(0.0, event.start_sec - pre)
    dur = event.duration_sec + pre + post
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-ss", f"{ss:.3f}", "-i", str(video),
           "-t", f"{dur:.3f}", "-map", "0:v:0", "-map", "0:a?", "-dn"]
    if copy:
        cmd += ["-c:v", "copy"]  # 高速だがキーフレーム単位でずれる
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p"]
    # Sony 等の PCM 音声は MP4 に入らないため AAC に変換
    cmd += ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True)
    return out
