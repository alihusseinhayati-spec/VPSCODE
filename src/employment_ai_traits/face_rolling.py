from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model


@dataclass
class FaceRollingConfig:
    window_seconds: float = 10.0
    hop_seconds: float = 5.0
    conf_thresh: float = 0.30
    fps_cap: float = 15.0          # limit CPU use
    min_frames: int = 5            # require at least N frames in window


class FaceRollingAnalyzer:
    """
    Continuous webcam/video capture in a background thread.
    - Keeps the webcam "on" the whole time.
    - Maintains a rolling window of emotion probabilities.
    - get_latest() returns the most recent aggregated window (non-blocking).
    """

    def __init__(self, cfg: FaceRollingConfig = FaceRollingConfig(), source=0):
        self.cfg = cfg
        self.source = source

        root = Path(__file__).resolve().parents[2]
        face_assets = root / "assets" / "face"
        #import tensorflow as tf
        #self.model = tf.keras.models.load_model(str(face_assets / "emotion_model.keras"), compile=False)

        # self.model = load_model(str(face_assets / "emotion_model.h5"))
        self.labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

        self.net = cv2.dnn.readNetFromCaffe(
            str(face_assets / "deploy.prototxt.txt"),
            str(face_assets / "res10_300x300_ssd_iter_140000.caffemodel")
        )

        #self.cap = cv2.VideoCapture(source)
        #self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._buf: deque[tuple[float, np.ndarray]] = deque()
        self._last_emit = time.time()
        self._latest_out = {"has_face": False, "warnings": ["Starting face capture…"]}

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._latest_frame_jpg = None

    def start(self):
        if self.cap is None:
            return  # external frame mode
        if not self._thread.is_alive():
            self._thread.start()



    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass


    def get_latest(self) -> dict:
        with self._lock:
            return dict(self._latest_out)
    
    def _draw_overlay(self, frame: np.ndarray, latest: dict) -> np.ndarray:
        out = frame.copy()
        if latest and latest.get("has_face"):
            label = latest["face_emotion"]["label"]
            conf = latest.get("face_confidence", 0.0)
            text = f"{label} ({conf:.2f})"
        else:
            text = "No face"

        cv2.putText(out, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        return out


    # ---------- internals ----------

    def _trim(self):
        cutoff = time.time() - float(self.cfg.window_seconds)
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()

    def _predict_frame(self, frame) -> np.ndarray | None:
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104, 177, 123))
        self.net.setInput(blob)
        dets = self.net.forward()
       

        best = None
        best_conf = 0.0
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf < self.cfg.conf_thresh:
                continue
            box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            if conf > best_conf:
                best_conf = conf
                best = (x1, y1, x2, y2)

        if best is None:
            return None

        x1, y1, x2, y2 = best
        pad = int((y2 - y1) * 0.20)
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad); y2 = min(h, y2 + pad)

        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            return None

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        roi = cv2.resize(gray, (48, 48)) / 255.0
        roi = roi.reshape(1, 48, 48, 1)

        probs = self.model.predict(roi, verbose=0)[0]
        probs = np.clip(probs, 0.0, 1.0)
        probs = probs / (float(probs.sum()) + 1e-8)
        return probs
    


    def _aggregate(self) -> dict:
        self._trim()
        if len(self._buf) < int(self.cfg.min_frames):
            return {
                "has_face": False,
                "face_frames": len(self._buf),
                "warnings": ["No reliable face frames yet (move closer / improve lighting)."],
            }

        P = np.vstack([p for _, p in self._buf])
        mean = P.mean(axis=0)
        top = int(mean.argmax())

        return {
            "has_face": True,
            "face_frames": len(self._buf),
            "face_emotion": {
                "label": self.labels[top],
                "probs": {self.labels[i]: float(mean[i]) for i in range(len(self.labels))}
            },
            "face_confidence": float(mean[top]),
            "warnings": [],
        }

    def _loop(self):
        # continuous capture
        dt = 1.0 / max(1.0, float(self.cfg.fps_cap))
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if not ret:
                with self._lock:
                    self._latest_out = {"has_face": False, "warnings": ["Camera read failed."]}
                time.sleep(0.1)
                continue
            # Make a UI preview frame (with overlay)
            with self._lock:
                latest = dict(self._latest_out)

            preview = self._draw_overlay(frame, latest)

            # Resize for Streamlit (smaller = faster)
            h, w = preview.shape[:2]
            target_w = 640
            scale = target_w / max(1, w)
            preview = cv2.resize(preview, (target_w, int(h * scale)))

            ok, jpg = cv2.imencode(".jpg", preview)
            if ok:
                with self._lock:
                    self._latest_frame_jpg = jpg.tobytes()


            probs = self._predict_frame(frame)
            if probs is not None:
                with self._lock:
                    self._buf.append((time.time(), probs))
                    self._trim()

            # emit at hop_seconds cadence
            if time.time() - self._last_emit >= float(self.cfg.hop_seconds):
                self._last_emit = time.time()
                out = self._aggregate()
                out["timestamp"] = time.time()
                with self._lock:
                    self._latest_out = out

            time.sleep(dt)

    def get_latest_frame_jpg(self):
        with self._lock:
            return self._latest_frame_jpg
    def process_frame(self, frame_bgr: np.ndarray) -> dict:
        """
        Feed one external BGR frame (e.g., from streamlit-webrtc).
        Updates rolling buffer + emits aggregated output on hop cadence.
        Returns current latest_out dict.
        """
        if frame_bgr is None:
            return self.get_latest()

        # Optional preview jpg (same as _loop)
        with self._lock:
            latest = dict(self._latest_out)

        preview = self._draw_overlay(frame_bgr, latest)
        h, w = preview.shape[:2]
        target_w = 640
        scale = target_w / max(1, w)
        preview = cv2.resize(preview, (target_w, int(h * scale)))

        ok, jpg = cv2.imencode(".jpg", preview)
        if ok:
            with self._lock:
                self._latest_frame_jpg = jpg.tobytes()

        # Predict + buffer
        probs = self._predict_frame(frame_bgr)
        if probs is not None:
            with self._lock:
                self._buf.append((time.time(), probs))
                self._trim()

        # Emit aggregated output at hop cadence
        if time.time() - self._last_emit >= float(self.cfg.hop_seconds):
            self._last_emit = time.time()
            out = self._aggregate()
            out["timestamp"] = time.time()
            with self._lock:
                self._latest_out = out

        return self.get_latest()
