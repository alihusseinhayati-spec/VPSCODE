from __future__ import annotations
import numpy as np

class FasterWhisperASR:
    def __init__(self, model_size: str = "small", device: str = "cpu") -> None:
        from faster_whisper import WhisperModel  # type: ignore

        compute_type = "int8" if device == "cpu" else "float16"
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe_array(self, x: np.ndarray, sr: int = 16000) -> str:
        if x.ndim != 1:
            raise ValueError("ASR expects mono 1D waveform.")
        if sr != 16000:
            # live_rolling already resamples to 16k, so this is just a safety check
            raise ValueError(f"Expected 16kHz audio, got {sr}Hz.")

        segments, _info = self.model.transcribe(x, language=None, vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()
