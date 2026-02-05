# src/employment_ai_traits/llm_phi_agent.py
from __future__ import annotations

import json
import re
import requests
from requests.exceptions import ReadTimeout, ConnectionError

OLLAMA_URL = "http://localhost:11434/api/generate"

# IMPORTANT: must match `ollama list` exactly.
# If `ollama list` shows something like "phi3:mini", set MODEL to that.
MODEL = "phi3.5"

# -----------------------------
# Prompts
# -----------------------------
WATCHDOG_PROMPT = """
You are a bias/validity watchdog for an online AI interview system.
You MUST return ONLY a JSON array of 0–3 short labels (1–2 words each).
Labels must be neutral, non-judgmental, and presentable in UI.

Goal: detect possible data-quality or validity risks that could cause bias or unfair interpretation.
Use ONLY the snapshot signals; do not invent facts.

Allowed label style examples:
- "Low Audio"
- "No Face"
- "Lighting"
- "ASR Drift"
- "Network Lag"
- "Off Camera"
- "Background Noise"
- "Low Confidence"

Rules:
- Return JSON array ONLY. No prose.
- Each label <= 18 characters.
- If no issues, return [].

SNAPSHOT JSON:
{SNAPSHOT}
""".strip()

REPORT_PROMPT = """
You are generating a short candidate-facing report for an interview analysis dashboard.
This is NOT for automated hiring decisions. Avoid sensitive inferences and avoid diagnosing personality.
Use careful wording and emphasize uncertainty and data quality.

Write Markdown with these sections:
1) Summary (2–4 bullet points)
2) Communication Signals (based on style indicators + transcript only)
3) Emotional Signals (based on face window average; describe as "observed facial expression signals")
4) Data Quality & Fairness Notes (include watchdog labels)
5) Recommendations for the interviewer (3 bullets)

Rules:
- Do not infer protected attributes.
- Do not claim truths about personality; say "signals suggest" / "may indicate".
- Keep it concise (max ~250 words).
- If data quality is low, say that clearly.

INPUT JSON:
{SUMMARY}
""".strip()

# -----------------------------
# Ollama helper
# -----------------------------
def ollama_generate(prompt: str, temperature: float = 0.0, timeout_s: int = 20, num_predict: int = 64) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout_s)
    r.raise_for_status()
    return (r.json().get("response") or "").strip()



def _extract_json_array(text: str):
    """
    LLM sometimes adds stray text. Try to extract the first JSON array.
    """
    m = re.search(r"\[[\s\S]*\]", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

def check_ollama() -> bool:
    """
    Quick sanity check to detect if Ollama is reachable.
    """
    try:
        _ = ollama_generate("Return []", temperature=0.0, timeout_s=10, num_predict=16)
        return True
    except Exception:
        return False

# -----------------------------
# Public API
# -----------------------------
def run_watchdog(snapshot: dict) -> list[str]:
    prompt = WATCHDOG_PROMPT.replace("{SNAPSHOT}", json.dumps(snapshot, ensure_ascii=False))

    # retry once, then fallback (never crash Streamlit)
    for attempt in range(2):
        try:
            out = ollama_generate(prompt, temperature=0.0, timeout_s=120, num_predict=96)

            labels = _extract_json_array(out)
            if not isinstance(labels, list):
                return ["FormatErr"]

            # clean labels: short, UI-friendly
            cleaned = []
            for x in labels:
                s = str(x).strip()
                s = re.sub(r"[^A-Za-z0-9 \-_/]", "", s)  # safe chars
                s = s[:18]
                if s:
                    cleaned.append(s)

            return cleaned[:3]

        except (ReadTimeout, ConnectionError):
            if attempt == 0:
                continue
            return ["LLMTimeout"]
        except Exception:
            return ["LLMError"]

def run_report(summary: dict) -> str:
    prompt = REPORT_PROMPT.replace("{SUMMARY}", json.dumps(summary, ensure_ascii=False))

    # For reports, allow a bit longer but keep bounded output
    for attempt in range(2):
        try:
            out = ollama_generate(prompt, temperature=0.2, timeout_s=180, num_predict=320)
            if not out:
                return "_(No report generated.)_"
            return out
        except (ReadTimeout, ConnectionError):
            if attempt == 0:
                continue
            return "### Candidate Report\n\n_(Report unavailable: LLM timeout.)_"
        except Exception:
            return "### Candidate Report\n\n_(Report unavailable: LLM error.)_"
    






# import json
    # import requests
    # from requests.exceptions import ReadTimeout, ConnectionError

    # OLLAMA_URL = "http://localhost:11434/api/generate"
    # MODEL = "phi3.5"   # IMPORTANT: must match `ollama list`

    # def ollama_generate(prompt: str, temperature: float = 0.0, timeout_s: int = 120) -> str:
    #     payload = {
    #         "model": MODEL,
    #         "prompt": prompt,
    #         "stream": False,
    #         "options": {
    #             "temperature": temperature,
    #             "num_predict": 128,   # keep responses short & fast
    #         },
    #     }
    #     r = requests.post(OLLAMA_URL, json=payload, timeout=timeout_s)
    #     r.raise_for_status()
    #     data = r.json()
    #     return (data.get("response") or "").strip()

    # def run_watchdog(snapshot: dict) -> list[str]:
    #     prompt = WATCHDOG_PROMPT.replace("{SNAPSHOT}", json.dumps(snapshot, ensure_ascii=False))

    #     # retry once, then fallback
    #     for attempt in range(2):
    #         try:
    #             out = ollama_generate(prompt, temperature=0.0, timeout_s=120)
    #             labels = json.loads(out)
    #             if isinstance(labels, list):
    #                 return [str(x)[:24] for x in labels][:3]  # max 3 short labels
    #             return ["FormatErr"]
    #         except (ReadTimeout, ConnectionError):
    #             if attempt == 0:
    #                 continue
    #             return ["LLMTimeout"]
    #         except Exception:
    #             return ["LLMError"]
