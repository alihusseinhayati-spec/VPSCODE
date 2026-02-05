from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def _project_root() -> Path:
    # src/employment_ai_traits/logger.py -> project root
    return Path(__file__).resolve().parents[2]


def make_session_id() -> str:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    rand = uuid.uuid4().hex[:6]
    return f"{ts}_{rand}"


@dataclass
class SessionMeta:
    mode: str = "live_av"
    window_seconds: float = 10.0
    hop_seconds: float = 5.0
    whisper_model: str = "tiny"
    device: str = "cpu"
    compute_asr: bool = True
    consent: bool = False


class SessionLogger:
    """
    Creates:
      data/sessions/<session_id>/meta.json
      data/sessions/<session_id>/windows.jsonl
    """

    def __init__(self, meta: SessionMeta, base_dir: Optional[str] = None) -> None:
        self.meta = meta
        self.session_id = make_session_id()
        self.started_at = time.time()

        root = _project_root()
        self.base = Path(base_dir) if base_dir else (root / "data" / "sessions" / self.session_id)
        self.base.mkdir(parents=True, exist_ok=True)

        self.meta_path = self.base / "meta.json"
        self.windows_path = self.base / "windows.jsonl"

        self.meta_path.write_text(
            json.dumps(
                {
                    "session_id": self.session_id,
                    "started_at": self.started_at,
                    "meta": self.meta.__dict__,
                    "platform": {"os": os.name},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        self._fp = open(self.windows_path, "a", encoding="utf-8")

    def log_window(self, payload: Dict[str, Any]) -> None:
        record = dict(payload)
        record["session_id"] = self.session_id
        record["t_rel_s"] = time.time() - self.started_at

        # privacy: remove transcript if no consent
        if not self.meta.consent and isinstance(record.get("audio"), dict):
            record["audio"] = dict(record["audio"])
            record["audio"]["transcript"] = ""

        # NEVER log frames / raw video
        record.pop("frame_bgr", None)
        record.pop("frame_rgb", None)

        # robust serializer for numpy + unknown objects
        def _default(o):
            try:
                import numpy as np
                if isinstance(o, (np.integer,)):
                    return int(o)
                if isinstance(o, (np.floating,)):
                    return float(o)
                if isinstance(o, np.ndarray):
                    return o.tolist()
            except Exception:
                pass
            return str(o)

        self._fp.write(json.dumps(record, ensure_ascii=False, default=_default) + "\n")
        self._fp.flush()

    def close(self) -> None:
        try:
            self._fp.close()
        except Exception:
            pass
