from __future__ import annotations
from typing import Dict, Any

NEGATIVE = {"Angry", "Fear", "Sad", "Disgust"}

def fuse(audio_out: Dict[str, Any], face_out: Dict[str, Any]) -> Dict[str, Any]:
    stress = float((audio_out.get("emotions") or {}).get("stress", 0.0))
    transcript = (audio_out.get("transcript") or "").strip()

    fused = {
        "confidence": "Medium",
        "agreement": None,
        "notes": []
    }

    if not face_out or not face_out.get("has_face"):
        fused["confidence"] = "Medium" if transcript else "Low"
        fused["notes"].append("Face unavailable; using audio-only.")
        return fused

    face_label = face_out["face_emotion"]["label"]
    agree = (stress > 0.6 and face_label in NEGATIVE) or (stress < 0.4 and face_label == "Neutral")

    fused["agreement"] = "agree" if agree else "uncertain"
    fused["confidence"] = "High" if agree else "Medium"
    if not agree:
        fused["notes"].append("Audio/face signals do not fully agree; interpret cautiously.")
    return fused




# from __future__ import annotations
# from typing import Dict, Any

# def fuse_audio_video(audio_out: Dict[str, Any], face_out: Dict[str, Any]) -> Dict[str, Any]:
#     """
#     Simple, explainable fusion:
#     - If face is missing, rely on audio
#     - If both exist, compute agreement and adjust confidence
#     """
#     fused = {
#         "audio": audio_out,
#         "face": face_out,
#         "agreement": None,
#         "confidence": "Medium",
#         "notes": []
#     }

#     a = (audio_out.get("emotions") or {})
#     stress = float(a.get("stress", 0.0))

#     has_face = bool(face_out and face_out.get("has_face"))
#     if not has_face:
#         fused["confidence"] = "Medium" if audio_out.get("transcript") else "Low"
#         fused["notes"].append("Face signal unavailable; using audio only.")
#         return fused

#     face_label = face_out["face_emotion"]["label"]
#     face_probs = face_out["face_emotion"]["probs"]

#     # crude agreement rule: stress high and face is negative emotion => higher confidence
#     negative = {"Angry", "Fear", "Sad", "Disgust"}
#     agreement = "agree" if (stress > 0.6 and face_label in negative) or (stress < 0.4 and face_label == "Neutral") else "uncertain"
#     fused["agreement"] = agreement

#     if agreement == "agree":
#         fused["confidence"] = "High"
#     else:
#         fused["confidence"] = "Medium"
#         fused["notes"].append("Audio/face signals do not fully agree; interpret cautiously.")

#     return fused
