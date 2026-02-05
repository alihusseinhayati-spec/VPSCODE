import sounddevice as sd
import numpy as np

print("Speak for 3 seconds...")

audio = sd.rec(int(3 * 16000), samplerate=16000, channels=1, dtype="float32")
sd.wait()

print("Recorded shape:", audio.shape)
print("Peak:", float(np.max(np.abs(audio))))
