from __future__ import annotations
import subprocess
from pathlib import Path

def extract_audio(video_path: str, wav_out: str, sr: int = 16000) -> str:
    """
    Extract mono 16k wav from a video file using ffmpeg.
    Requires ffmpeg installed.
    """
    video_path = str(video_path)
    wav_out = str(wav_out)
    Path(wav_out).parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", str(sr),
        "-f", "wav",
        wav_out,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{p.stderr}")
    return wav_out
