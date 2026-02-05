from __future__ import annotations
from typing import Dict, Any, List
import numpy as np

FILLERS = {"um", "uh", "like", "you know", "erm", "ah"}
HEDGES = {"maybe", "perhaps", "i think", "i guess", "sort of", "kind of", "possibly"}
POLITE = {"please", "thanks", "thank you", "appreciate", "sorry"}


def _rms(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def compute_audio_signals(x: np.ndarray, sr: int = 16000) -> Dict[str, Any]:
    """
    Lightweight audio-only “signals” (MVP):
    - energy (RMS)
    - pause ratio (near-silence fraction)
    - pace proxy (voiced activity changes per second)
    - stress proxy: derived from energy + pause instability (very rough)
    """
    warnings: List[str] = []
    if len(x) == 0:
        return {"warnings": ["Empty audio."], "emotion": {}, "speech": {}}

    # basic clipping check
    peak = float(np.max(np.abs(x)))
    if peak > 0.98:
        warnings.append("Possible clipping (audio peak very high).")

    # energy
    energy = _rms(x)

    # pause ratio (very naive): samples below threshold
    thr = 0.015  # tune
    pause_ratio = float(np.mean(np.abs(x) < thr))

    # activity edges as “pace proxy”
    # compute envelope and count threshold crossings
    env = np.abs(x)
    active = env > thr
    crossings = int(np.sum(active[1:] != active[:-1]))
    duration = len(x) / float(sr)
    pace_proxy = float(crossings) / max(1e-6, duration)

    # stress proxy (very rough heuristic)
    # higher energy + more “choppiness” tends to correlate with arousal
    arousal = float(np.clip((energy * 8.0) + (pace_proxy * 0.08), 0.0, 1.0))
    # valence is NOT reliably derived from audio alone; keep neutral-ish
    valence = 0.0
    stress = float(np.clip(arousal * 0.8 + pause_ratio * 0.2, 0.0, 1.0))

    return {
        "warnings": warnings,
        "emotion": {"stress": stress, "valence": valence, "arousal": arousal},
        "speech": {
            "energy_rms": energy,
            "pause_ratio": pause_ratio,
            "pace_proxy": pace_proxy,
        },
    }

import re

FILLERS = {"um", "uh", "like", "you know", "erm", "ah"}
HEDGES = {"maybe", "perhaps", "i think", "i guess", "sort of", "kind of", "possibly"}
POLITE = {"please", "thanks", "thank you", "appreciate", "sorry"}

ABSTRACT = {
    "idea","concept","theory","approach","perspective","insight","imagine","creative",
    "explore","innovation","abstract","pattern","strategy","vision","principle"
}

STRUCTURE = {"first", "second", "third", "finally", "because", "therefore", "however", "overall"}

def compute_text_signals(text: str) -> dict:
    t = (text or "").strip().lower()
    if not t:
        return {"has_text": False}

    words = re.findall(r"[a-z']+", t)
    word_count = len(words)
    unique_count = len(set(words))
    unique_ratio = unique_count / max(1, word_count)

    filler_hits = sum(1 for w in FILLERS if w in t)
    hedge_hits = sum(1 for w in HEDGES if w in t)
    polite_hits = sum(1 for w in POLITE if w in t)

    abstract_hits = sum(1 for w in ABSTRACT if w in words)
    structure_hits = sum(1 for w in STRUCTURE if w in words)

    # normalize
    filler_score = filler_hits / max(1, len(FILLERS))
    hedging = hedge_hits / max(1, len(HEDGES))
    politeness = polite_hits / max(1, len(POLITE))

    # signals for proxies
    abstract_score = min(1.0, abstract_hits / 3.0)
    structure_score = min(1.0, structure_hits / 3.0)

    return {
        "has_text": True,
        "word_count": word_count,
        "unique_ratio": float(unique_ratio),
        "filler_score": float(min(1.0, filler_score)),
        "hedging": float(min(1.0, hedging)),
        "politeness": float(min(1.0, politeness)),
        "abstract_score": float(abstract_score),
        "structure_score": float(structure_score),
    }

