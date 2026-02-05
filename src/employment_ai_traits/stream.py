from __future__ import annotations
import queue
import sounddevice as sd
import numpy as np

class LiveAudioStream:
    def __init__(self, sample_rate: int = 16000, block_seconds: float = 0.5):
        self.sr = sample_rate
        self.block = int(sample_rate * block_seconds)
        self.q: "queue.Queue[np.ndarray]" = queue.Queue()

    def _callback(self, indata, frames, time, status):
        if status:
            # you can log status if needed
            pass
        x = indata[:, 0].copy()  # mono
        self.q.put(x)

    def __enter__(self):
        self.stream = sd.InputStream(
            samplerate=self.sr,
            channels=1,
            blocksize=self.block,
            callback=self._callback,
            dtype="float32",
        )
        self.stream.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stream.stop()
        self.stream.close()

    def read_block(self, timeout: float = 1.0) -> np.ndarray | None:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None
