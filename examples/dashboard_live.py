import time
import pandas as pd
import streamlit as st
import html


from employment_ai_traits.live_rolling import LiveRollingAnalyzer, RollingConfig

st.set_page_config(page_title="Employment AI Traits (Live)", layout="wide")

# ----------------------------
# Helpers
# ----------------------------
def pct(x):
    if x is None:
        return "—"
    try:
        return f"{float(x) * 100:.0f}%"
    except Exception:
        return "—"

def safe_get(d, key, default=None):
    return d.get(key, default) if isinstance(d, dict) else default

def indicators_to_markdown(indicators):
    if not indicators:
        return "✅ No strong indicators detected."
    lines = []
    for i in indicators:
        label = i.get("label", "—")
        conf = i.get("confidence", None)
        hint = i.get("hint", "")
        lines.append(f"- **{label}** ({pct(conf)}): {hint}")
    return "\n".join(lines)

def add_history_row(history_df, out):
    emotions = out.get("emotions", {}) or {}
    speech = out.get("speech_patterns", {}) or {}
    text = out.get("text_signals", {}) or {}
    row = {
        "t": pd.Timestamp.now(),
        "stress": safe_get(emotions, "stress"),
        "arousal": safe_get(emotions, "arousal"),
        "valence": safe_get(emotions, "valence"),
        "energy_rms": safe_get(speech, "energy_rms"),
        "pause_ratio": safe_get(speech, "pause_ratio"),
        "pace_proxy": safe_get(speech, "pace_proxy"),
        "hedging": safe_get(text, "hedging"),
        "politeness": safe_get(text, "politeness"),
        "filler_score": safe_get(text, "filler_score"),
        "word_count": safe_get(text, "word_count"),
    }
    return pd.concat([history_df, pd.DataFrame([row])], ignore_index=True)

def limit_history(df, max_rows=120):
    # roughly last 10 minutes if hop=5s => 120 points
    if len(df) > max_rows:
        return df.iloc[-max_rows:].reset_index(drop=True)
    return df


# ----------------------------
# Session state init
# ----------------------------
if "running" not in st.session_state:
    st.session_state.running = False
if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=[
        "t","stress","arousal","valence","energy_rms","pause_ratio","pace_proxy",
        "hedging","politeness","filler_score","word_count"
    ])
if "last_out" not in st.session_state:
    st.session_state.last_out = None

#----------------------------
# TimeLine View
#

from collections import deque

if "timeline" not in st.session_state:
    st.session_state.timeline = deque(maxlen=12)  # last 12 windows

if "ema" not in st.session_state:
    st.session_state.ema = {}  # for smoothing


# ----------------------------
# Header + Controls
# ----------------------------
st.title("Live Speech Analysis (5–10s Rolling Window)")
st.caption("Shows *communication style indicators* + low-confidence trait proxies. Not for hiring decisions.")

with st.sidebar:
    st.header("Controls")

    window_seconds = st.slider("Window (seconds)", 5, 20, 10)
    hop_seconds = st.slider("Update every (seconds)", 2, 10, 5)

    whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=0)
    device = st.selectbox("Device", ["cpu"], index=0)

    compute_asr = st.checkbox("Enable transcript (ASR)", value=True)

    colA, colB, colC = st.columns(3)
    with colA:
        start_btn = st.button("▶ Start", use_container_width=True)
    with colB:
        stop_btn = st.button("⏹ Stop", use_container_width=True)
    with colC:
        reset_btn = st.button("↻ Reset", use_container_width=True)

    st.divider()
    show_debug = st.checkbox("Show validation/debug panel", value=True)
    show_charts = st.checkbox("Show charts", value=True)

if start_btn:
    st.session_state.running = True
if stop_btn:
    st.session_state.running = False
if reset_btn:
    st.session_state.history = st.session_state.history.iloc[0:0]
    st.session_state.last_out = None
    st.session_state.timeline.clear()
    st.session_state.ema = {}
# ----------------------------
# SnapShots Helper
# ----------------------------
def push_timeline(out):
    transcript = (out.get("transcript") or "").strip()
    if not transcript:
        return

    ts = pd.Timestamp.now().strftime("%H:%M:%S")
    traits = out.get("big_five_proxy") or {}
    indicators = out.get("style_indicators") or []

    st.session_state.timeline.appendleft({
        "time": ts,
        "transcript": transcript,
        "traits": traits,
        "indicators": indicators,
    })
# ----------------------------
# Chat Pubbles
# ----------------------------
def render_timeline():
    st.subheader("Transcript Timeline (most recent first)")
    for item in list(st.session_state.timeline):
        bubble = f"**[{item['time']}]** {html.escape(item['transcript'])}"
        st.markdown(
            f"""
            <div style="
                background:#f6f7fb;
                border:1px solid #e6e8f0;
                padding:10px 12px;
                border-radius:12px;
                margin-bottom:8px;">
                {bubble}
            </div>
            """,
            unsafe_allow_html=True
        )
# ----------------------------
# Confidence Measures
# ----------------------------
def ema_update(key, value, alpha=0.35):
    # Exponential Moving Average smoothing
    if value is None:
        return None
    value = float(value)
    prev = st.session_state.ema.get(key)
    if prev is None:
        st.session_state.ema[key] = value
    else:
        st.session_state.ema[key] = alpha * value + (1 - alpha) * prev
    return st.session_state.ema[key]

def confidence_band(value, warn_flags=0):
    """
    Very simple confidence heuristic:
    - penalize if there are warning flags
    - penalize if transcript is empty
    """
    if value is None:
        return ("Low", "red")
    base = 1.0 - 0.2 * warn_flags
    if base >= 0.8:
        return ("High", "green")
    if base >= 0.55:
        return ("Medium", "orange")
    return ("Low", "red")

# ----------------------------
# Layout placeholders
# ----------------------------
# top_traits = st.container()
# mid = st.container()
# bottom = st.container()
#top_transcript = st.container()
#top_predictions = st.container()
##bottom = st.container()


transcript_placeholder = st.empty()
#predictions_placeholder = st.empty()
bottom_placeholder = st.empty()


def render(out):
    traits = out.get("big_five_proxy") or {}
    indicators = out.get("style_indicators") or []
    transcript = (out.get("transcript") or "").strip()
    warnings = out.get("warnings") or []

    emotions = out.get("emotions", {}) or {}
    speech = out.get("speech_patterns", {}) or {}
    text = out.get("text_signals", {}) or {}

    # ---- Smooth key proxies (EMA)
    traits_smoothed = dict(traits)
    traits_smoothed["extraversion_proxy"] = ema_update("extraversion_proxy", traits.get("extraversion_proxy"))
    traits_smoothed["agreeableness_proxy"] = ema_update("agreeableness_proxy", traits.get("agreeableness_proxy"))
    traits_smoothed["neuroticism_proxy"] = ema_update("neuroticism_proxy", traits.get("neuroticism_proxy"))

    warn_flags = 1 if warnings else 0
    conf_label, conf_color = confidence_band(traits_smoothed.get("neuroticism_proxy"), warn_flags=warn_flags)

    # =========================
    # TOP AREA: Timeline + Latest
    # =========================
    with transcript_placeholder.container():
        left, right = st.columns([1.2, 1])

        with left:
            render_timeline()

        with right:
            st.subheader("Latest Window (Transcript)")
            st.caption(f"Window: {window_seconds}s • Updates every: {hop_seconds}s")
            if transcript:
                st.info(transcript)
            else:
                st.write("—")

            if warnings:
                st.warning("\n".join(warnings))

            st.subheader("Style Indicators")
            st.markdown(indicators_to_markdown(indicators))

            st.subheader("Predicted Personality Traits (Proxies)")
            emoji = {"High": "🟢", "Medium": "🟠", "Low": "🔴"}[conf_label]
            st.markdown(f"**Confidence:** {emoji} {conf_label}")

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Openness", pct(traits_smoothed.get("openness_proxy")))
            c2.metric("Conscientiousness", pct(traits_smoothed.get("conscientiousness_proxy")))
            c3.metric("Extraversion", pct(traits_smoothed.get("extraversion_proxy")))
            c4.metric("Agreeableness", pct(traits_smoothed.get("agreeableness_proxy")))
            c5.metric("Neuroticism", pct(traits_smoothed.get("neuroticism_proxy")))

            note = traits.get("_note", "")
            if note:
                st.caption(note)

    # =========================
    # BOTTOM: Charts + Debug
    # =========================
    with bottom_placeholder.container():
        if show_charts:
            st.subheader("Live Trends")
            df = st.session_state.history.copy()
            if len(df) >= 2:
                df = df.set_index("t")
                st.line_chart(df[["stress", "arousal", "pause_ratio"]])
                st.line_chart(df[["pace_proxy", "energy_rms"]])
                if compute_asr:
                    st.line_chart(df[["hedging", "politeness", "filler_score"]])
            else:
                st.caption("Charts will appear after a few updates.")

        if show_debug:
            with st.expander("Validation / Debug Values", expanded=False):
                st.json({"emotions": emotions, "speech": speech, "text": text})



# ----------------------------
# Run loop (live)
# ----------------------------
if st.session_state.running:
    cfg = RollingConfig(window_seconds=float(window_seconds), hop_seconds=float(hop_seconds))
    analyzer = LiveRollingAnalyzer(cfg=cfg, whisper_model=whisper_model, device=device, compute_asr=compute_asr)

    st.success("Listening… Speak into your mic. Use Stop in the sidebar to end.")
    for out in analyzer.run():
        if not st.session_state.running:
            break

        st.session_state.last_out = out
        st.session_state.history = add_history_row(st.session_state.history, out)
        st.session_state.history = limit_history(st.session_state.history, max_rows=240)

        push_timeline(out)
        render(out)
        time.sleep(0.1)


else:
    st.info("Click **Start** in the sidebar to begin.")
    if st.session_state.last_out is not None:
        st.caption("Last snapshot (from previous run):")
        render(st.session_state.last_out)

