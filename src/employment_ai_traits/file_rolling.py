from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Dict, Any, Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .asr_fw import FasterWhisperASR
from .signals import compute_audio_signals, compute_text_signals
from .traits import traits_from_signals


@dataclass
class FileRollingConfig:
    sample_rate_model: int = 16000
    window_seconds: float = 7.0
    hop_seconds: float = 5.0
    min_window_seconds: float = 1.0
    max_transcript_chars: int = 600


class FileRollingAnalyzer:
    """
    Rolling window analyzer for WAV (mono). Emits every hop_seconds based on audio time.
    """
    def __init__(self, wav_path: str, cfg: FileRollingConfig,
                 whisper_model: str = "small", device: str = "cpu", compute_asr: bool = True):
        self.wav_path = wav_path
        self.cfg = cfg
        self.compute_asr = compute_asr
        self.asr = FasterWhisperASR(model_size=whisper_model, device=device) if compute_asr else None

        self.window_samples = int(cfg.window_seconds * cfg.sample_rate_model)
        self.hop_samples = int(cfg.hop_seconds * cfg.sample_rate_model)

    def run(self):
        x, sr = sf.read(self.wav_path, dtype="float32")
        if x.ndim > 1:
            x = x[:, 0]

        # resample to 16k if needed
        if sr != self.cfg.sample_rate_model:
            x = resample_poly(x, self.cfg.sample_rate_model, sr).astype(np.float32)

        n = len(x)
        pos = 0

        while pos < n:
            start = max(0, pos - self.window_samples)
            window = x[start:pos]

            out = self._analyze_window(window)
            yield out

            pos += self.hop_samples
            time.sleep(0.01)

    def _analyze_window(self, x16k: np.ndarray) -> Dict[str, Any]:
        duration = len(x16k) / float(self.cfg.sample_rate_model)
        if duration < self.cfg.min_window_seconds:
            return {"warnings": [f"Not enough audio yet ({duration:.2f}s)."]}

        audio_sig = compute_audio_signals(x16k, sr=self.cfg.sample_rate_model)

        transcript = ""
        text_sig: Dict[str, Any] = {}
        if self.compute_asr and self.asr is not None:
            transcript = self.asr.transcribe_array(x16k, sr=self.cfg.sample_rate_model)
            if len(transcript) > self.cfg.max_transcript_chars:
                transcript = transcript[-self.cfg.max_transcript_chars:]
            text_sig = compute_text_signals(transcript)

        signals = {"emotion": audio_sig.get("emotion", {}), "speech": audio_sig.get("speech", {}), "text": text_sig}
        traits = traits_from_signals(signals)

        return {
            "timestamp": time.time(),
            "duration_s": duration,
            "transcript": transcript,
            "emotions": signals["emotion"],
            "speech_patterns": signals["speech"],
            "text_signals": signals["text"],
            "style_indicators": traits.get("style_indicators", []),
            "big_five_proxy": traits.get("big_five_proxy"),
            "warnings": audio_sig.get("warnings", []) + traits.get("warnings", []),
        }
