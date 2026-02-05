
from __future__ import annotations
from typing import Dict, Any, List, Optional

def traits_from_signals(signals: Dict[str, Any]) -> Dict[str, Any]:
    """
    Map signals -> SAFE indicators.
    Big Five proxy included only as optional low-confidence “coaching signal”.
    """
    emotion = signals.get("emotion", {}) or {}
    speech = signals.get("speech", {}) or {}
    text = signals.get("text", {}) or {}

    warnings: List[str] = []
    style: List[Dict[str, Any]] = []

    stress = float(emotion.get("stress", 0.0))
    arousal = float(emotion.get("arousal", 0.0))
    pause_ratio = float(speech.get("pause_ratio", 0.0))
    pace_proxy = float(speech.get("pace_proxy", 0.0))
    has_text = bool(text.get("has_text"))
    hedging = float(text.get("hedging", 0.0)) if text.get("has_text") else 0.0
    politeness = float(text.get("politeness", 0.0)) if text.get("has_text") else 0.0
    filler = float(text.get("filler_score", 0.0)) if text.get("has_text") else 0.0

    if stress > 0.65:
        style.append({"label": "stress_signal", "confidence": stress, "hint": "Consider pausing, breathing, and slowing delivery."})
    if arousal > 0.70 and pace_proxy > 6.0:
        style.append({"label": "high_energy_delivery", "confidence": min(1.0, arousal), "hint": "Great energy—ensure clarity and pacing."})
    if pause_ratio > 0.55:
        style.append({"label": "many_pauses", "confidence": min(1.0, pause_ratio), "hint": "Long pauses detected; consider preparing key points."})
    if hedging > 0.35:
        style.append({"label": "frequent_hedging", "confidence": hedging, "hint": "Try more direct phrasing when you’re confident."})
    if filler > 0.35:
        style.append({"label": "frequent_fillers", "confidence": filler, "hint": "Try reducing filler words for a stronger delivery."})
    if politeness > 0.6:
        style.append({"label": "polite_tone", "confidence": politeness, "hint": "Cooperative/polite language detected."})

    # return {"style_indicators": style, "big_five_proxy": big_five_proxy, "warnings": warnings}
     # ---- NEW: Openness + Conscientiousness proxies (require text signals)
    unique_ratio = float(text.get("unique_ratio", 0.0)) if has_text else 0.0
    abstract_score = float(text.get("abstract_score", 0.0)) if has_text else 0.0
    structure_score = float(text.get("structure_score", 0.0)) if has_text else 0.0

    # Openness proxy: vocabulary diversity + abstract language
    openness_proxy = None
    if has_text:
        openness_proxy = max(0.0, min(1.0, 0.55 * unique_ratio + 0.45 * abstract_score))

    # Conscientiousness proxy: structure + fewer fillers/hedges + fewer long pauses
    conscientiousness_proxy = None
    if has_text:
        conscientiousness_proxy = max(0.0, min(1.0,
            0.45 * structure_score
            + 0.25 * (1.0 - filler)
            + 0.20 * (1.0 - hedging)
            + 0.10 * (1.0 - min(1.0, pause_ratio))
        ))

    # Extraversion proxy: energy/activity (already used)
    extraversion_proxy = float(min(1.0, (pace_proxy / 10.0) + (arousal * 0.2)))

    # Agreeableness proxy: politeness language
    agreeableness_proxy = politeness if has_text else None

    # Neuroticism proxy: stress signal
    neuroticism_proxy = stress

    big_five_proxy: Optional[Dict[str, Any]] = {
        "_note": "Low-confidence proxy from short-window speech/text signals. Do NOT use for hiring decisions.",
        "openness_proxy": openness_proxy,
        "conscientiousness_proxy": conscientiousness_proxy,
        "extraversion_proxy": extraversion_proxy,
        "agreeableness_proxy": agreeableness_proxy,
        "neuroticism_proxy": neuroticism_proxy,
    }

    warnings.append("Trait proxies are not ground truth; use as coaching signals only (especially in employment contexts).")

    return {"style_indicators": style, "big_five_proxy": big_five_proxy, "warnings": warnings}
