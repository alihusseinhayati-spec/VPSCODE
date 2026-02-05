from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from .asr_fw import FasterWhisperASR
from .signals import compute_audio_signals, compute_text_signals
from .traits import traits_from_signals

import threading

@dataclass
class RollingConfig:
    sample_rate_in: int = 48000          # many mics default to 48k
    sample_rate_model: int = 16000       # ASR / audio models often like 16k
    block_seconds: float = 0.5           # audio callback chunk size
    window_seconds: float = 10.0         # analyze last N seconds
    hop_seconds: float = 5.0             # output every N seconds
    min_window_seconds: float = 3.0      # don't predict until buffer has at least this
    max_transcript_chars: int = 600      # keep output stable


class LiveRollingAnalyzer:
    """
    Live rolling window analyzer:
    - Captures mic audio
    - Every hop_seconds, analyzes last window_seconds
    - Outputs signals + style indicators + optional trait proxies
    """

    def __init__(
        self,
        cfg: RollingConfig = RollingConfig(),
        whisper_model: str = "small",
        device: str = "cpu",
        compute_asr: bool = True,
    ) -> None:
        self.cfg = cfg
        self.compute_asr = compute_asr
        self.asr = FasterWhisperASR(model_size=whisper_model, device=device) if compute_asr else None
        self._stop = threading.Event()

        self.block_size_in = int(cfg.sample_rate_in * cfg.block_seconds)
        self.buffer_size_model = int(cfg.sample_rate_model * cfg.window_seconds)

        self._ring = np.zeros(self.buffer_size_model, dtype=np.float32)
        self._ring_write = 0
        self._filled = 0

        self._last_emit = 0.0
        self._start_time = None

    def _push_audio(self, x_in: np.ndarray) -> None:
        # x_in is mono float32 at sample_rate_in
        # Resample to sample_rate_model
        if self.cfg.sample_rate_in != self.cfg.sample_rate_model:
            # resample_poly is efficient & decent quality
            x = resample_poly(x_in, self.cfg.sample_rate_model, self.cfg.sample_rate_in).astype(np.float32)
        else:
            x = x_in.astype(np.float32)

        n = len(x)
        if n <= 0:
            return

        # Write into ring buffer
        idx = self._ring_write
        end = idx + n

        if end < self.buffer_size_model:
            self._ring[idx:end] = x
        else:
            first = self.buffer_size_model - idx
            self._ring[idx:] = x[:first]
            self._ring[: end % self.buffer_size_model] = x[first:]

        self._ring_write = end % self.buffer_size_model
        self._filled = min(self.buffer_size_model, self._filled + n)
    def stop(self) -> None:
        self._stop.set()

    def is_running(self) -> bool:
        return not self._stop.is_set()

    def _get_window(self) -> np.ndarray:
        # Returns last window (up to filled) in chronological order
        filled = self._filled
        if filled == 0:
            return np.zeros(0, dtype=np.float32)

        if filled < self.buffer_size_model:
            # ring isn't fully wrapped yet; latest data ends at ring_write
            return self._ring[:filled].copy()

        # fully filled: reconstruct last window ending at ring_write
        idx = self._ring_write
        return np.concatenate([self._ring[idx:], self._ring[:idx]]).copy()

    def _analyze_window(self, x16k: np.ndarray) -> Dict[str, Any]:
        warnings: List[str] = []

        duration = len(x16k) / float(self.cfg.sample_rate_model)
        if duration < self.cfg.min_window_seconds:
            return {"warnings": [f"Not enough audio yet ({duration:.2f}s)."]}

        # Audio signals (prosody, pace proxy, energy, pauses proxy)
        audio_sig = compute_audio_signals(x16k, sr=self.cfg.sample_rate_model)

        # Transcript + text signals
        transcript = ""
        text_sig: Dict[str, Any] = {}
        if self.compute_asr and self.asr is not None:
            transcript = self.asr.transcribe_array(x16k, sr=self.cfg.sample_rate_model)
            if len(transcript) > self.cfg.max_transcript_chars:
                transcript = transcript[-self.cfg.max_transcript_chars :]
            text_sig = compute_text_signals(transcript)
        else:
            warnings.append("ASR disabled; text signals unavailable.")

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
            "warnings": warnings + audio_sig.get("warnings", []) + traits.get("warnings", []),
        }

    def run(self):
        """
        Generator: yields a dict every hop_seconds.
        """
        cfg = self.cfg
        block = self.block_size_in

        def callback(indata, frames, time_info, status):
            if status:
                # We'll surface this as a warning in output cadence
                pass
            x = indata[:, 0].astype(np.float32)
            self._push_audio(x)

        self._start_time = time.time()
        self._last_emit = self._start_time

        with sd.InputStream(
            samplerate=cfg.sample_rate_in,
            channels=1,
            blocksize=block,
            dtype="float32",
            callback=callback,
        ):
            while not self._stop.is_set():
                now = time.time()
                if now - self._last_emit >= cfg.hop_seconds:
                    self._last_emit = now
                    window = self._get_window()
                    yield self._analyze_window(window)

                time.sleep(0.05)
