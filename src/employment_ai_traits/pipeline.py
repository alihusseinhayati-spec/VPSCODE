from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Any, Generator, Optional

from .live_rolling import LiveRollingAnalyzer, RollingConfig
from .face_rolling import FaceRollingAnalyzer, FaceRollingConfig
from .fusion_av import fuse


@dataclass
class AVPipelineConfig:
    # audio
    audio_window_seconds: float = 10.0
    audio_hop_seconds: float = 5.0
    whisper_model: str = "tiny"
    device: str = "cpu"
    compute_asr: bool = True

    # face
    face_window_seconds: float = 10.0
    face_hop_seconds: float = 5.0
    camera_index: int = 0


def run_live_av(cfg: AVPipelineConfig):
    cfg_audio = RollingConfig(window_seconds=float(cfg.audio_window_seconds), hop_seconds=float(cfg.audio_hop_seconds))
    cfg_face = FaceRollingConfig(window_seconds=float(cfg.face_window_seconds), hop_seconds=float(cfg.face_hop_seconds))

    audio = LiveRollingAnalyzer(
        cfg=cfg_audio,
        whisper_model=cfg.whisper_model,
        device=cfg.device,
        compute_asr=cfg.compute_asr,
    )

    face = FaceRollingAnalyzer(cfg=cfg_face, source=int(cfg.camera_index))
    face.start()

    last_face = {"has_face": False, "warnings": ["Face not ready yet."]}

    try:
        for aout in audio.run():
            fout = face.get_latest()
            if fout:
                last_face = fout

            fused = fuse(aout, last_face)

            # ✅ ADD THIS:
            frame = face.get_latest_frame()

            yield {
                "timestamp": time.time(),
                "mode": "live_av",
                "audio": aout,
                "face": last_face,
                "fusion": fused,
                "frame_bgr": frame,  # ✅ new
            }

    finally:
        face.stop()


def get_latest_camera_frame(face_analyzer: FaceRollingAnalyzer) -> Optional[Any]:
    """Helper so UI can show the webcam frame."""
    try:
        return face_analyzer.get_latest_frame()
    except Exception:
        return None
