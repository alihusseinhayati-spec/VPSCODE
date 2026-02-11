import time
import json
import tempfile
import subprocess
import pandas as pd
import streamlit as st
from collections import deque
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase, AudioProcessorBase
import av
import numpy as np
import threading
from streamlit_autorefresh import st_autorefresh
from employment_ai_traits.asr_fw import FasterWhisperASR
import streamlit as st
import hashlib


from employment_ai_traits.live_rolling import LiveRollingAnalyzer, RollingConfig
from employment_ai_traits.face_rolling import FaceRollingAnalyzer, FaceRollingConfig
from employment_ai_traits.llm_phi_agent import run_watchdog, run_report
from employment_ai_traits.fusion_av import fuse
from employment_ai_traits.file_rolling import FileRollingAnalyzer, FileRollingConfig


st.set_page_config(page_title="Interview Signals (Audio + Face)", layout="wide")

# ----------------------------
# LLM helpers (cache + warmup)
# ----------------------------
import html
# ----------------------------
# Simple auth
# ----------------------------
def check_password():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if st.session_state.authenticated:
        return True

    st.title("🔐 Secure Interview App")

    password = st.text_input("Password", type="password")

    # CHANGE THIS PASSWORD
    PASSWORD_HASH = hashlib.sha256("interview2026".encode()).hexdigest()

    if st.button("Login"):
        if hashlib.sha256(password.encode()).hexdigest() == PASSWORD_HASH:
            st.session_state.authenticated = True
            st.success("Access granted")
            st.rerun()
        else:
            st.error("Wrong password")

    st.stop()
    
check_password()

def render_badges(labels):
    if not labels:
        st.markdown("**Bias/validity flags:** None")
        return

    pills = "".join(
        f"<span style='display:inline-block;padding:4px 10px;margin:4px 6px 0 0;"
        f"border-radius:999px;background:#1f2937;color:#ffffff;font-size:12px;"
        f"border:1px solid #374151'>{html.escape(str(x))}</span>"
        for x in labels
    )
    st.markdown(f"**Bias/validity flags:** {pills}", unsafe_allow_html=True)

@st.cache_data(show_spinner=False, ttl=15)
def cached_watchdog(snapshot_json: str):
    return run_watchdog(json.loads(snapshot_json))

@st.cache_resource
def warmup_llm():
    # warm up ollama once per process (avoid first-call lag in the middle of interview)
    try:
        _ = run_watchdog({"warmup": True})
    except Exception:
        pass

warmup_llm()


from streamlit_webrtc import RTCConfiguration

RTC_CONFIGURATION = RTCConfiguration(
    {
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]},
            # TURN is strongly recommended for real-world networks:
            # {"urls": ["turn:turn.ai-interview.uk:3478"], "username": "user", "credential": "pass"},
        ]
    }
)


#----------------------------
# Fvideo class
#----------------------------
class UserCamProcessor:
    def __init__(self):
        self._lock = threading.Lock()
        self._latest = None

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        with self._lock:
            self._latest = img
        return frame

    def get_latest(self):
        with self._lock:
            return self.latest
            #return None if self._latest is None else self._latest.copy()


class MicAudioProcessor:
    def __init__(self):
        self._lock = threading.Lock()
        self._chunks = deque(maxlen=3000)  # buffers short audio frames
        self._sr = None

    def recv(self, frame):
        x = frame.to_ndarray()  # usually int16 or float
        # normalize to shape (samples, channels)
        if x.ndim == 2 and x.shape[0] in (1, 2) and x.shape[1] > x.shape[0]:
            x = x.T

        with self._lock:
            self._sr = frame.sample_rate
            self._chunks.append(x.copy())
        return frame

    def pop_audio(self):
        """Return mono float32 audio + sample_rate, or (None, None) if empty."""
        with self._lock:
            sr = self._sr
            if sr is None or len(self._chunks) == 0:
                return None, None
            x = np.concatenate(list(self._chunks), axis=0)
            self._chunks.clear()

        # mono
        if x.ndim == 2 and x.shape[1] > 1:
            x = x.mean(axis=1)
        elif x.ndim == 2:
            x = x[:, 0]

        x = x.astype(np.float32)
        # scale if int16-ish
        if np.max(np.abs(x)) > 1.5:
            x = x / 32768.0
        return x, sr
    
#----------------------------
#FFprobee
#----------------------------
import subprocess, json

def video_has_audio(path: str) -> bool:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "json",
        path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return False
    data = json.loads(res.stdout or "{}")
    return bool(data.get("streams"))


#----------------------------
# ASR Whisper 
#---------------------------
from scipy.signal import resample_poly

def start_asr_thread(audio_proc, poll_s: float, whisper_model: str, device: str):
    if st.session_state.asr_thread_started:
        return

    # Create ASR once
    if "live_asr" not in st.session_state:
        st.session_state.live_asr = FasterWhisperASR(model_size=whisper_model, device=device)

    st.session_state.asr_thread_started = True

    def worker():
        rolling = np.zeros(0, dtype=np.float32)
        target_sr = 16000

        while not st.session_state.stop_event.is_set():
            # Pause affects transcript too
            if st.session_state.paused:
                time.sleep(0.1)
                continue

            chunk, sr = audio_proc.pop_seconds(seconds=poll_s)
            if chunk is None or sr is None:
                time.sleep(0.05)
                continue

            if sr != target_sr:
                chunk = resample_poly(chunk, target_sr, sr)

            rolling = np.concatenate([rolling, chunk])
            # Keep last ~6–10 seconds context
            max_len = target_sr * 8
            if rolling.size > max_len:
                rolling = rolling[-max_len:]

            try:
                text = st.session_state.live_asr.transcribe_array(rolling, sr=target_sr)
                if text:
                    st.session_state.live_transcript.append(text)
            except Exception as e:
                st.session_state.live_transcript.append(f"[ASR error] {e}")

            time.sleep(poll_s)

        # thread ends when stop_event set
        st.session_state.asr_thread_started = False

    threading.Thread(target=worker, daemon=True).start()


# ----------------------------
# UI helpers
# ----------------------------
def pct(x):
    if x is None:
        return "—"
    try:
        return f"{float(x) * 100:.0f}%"
    except Exception:
        return "—"

def render_face_probs(face_probs: dict):
    df = pd.DataFrame({"emotion": list(face_probs.keys()), "prob": list(face_probs.values())})
    st.bar_chart(df.set_index("emotion"))

def indicators_to_markdown(indicators):
    if not indicators:
        return "✅ No strong indicators detected."
    lines = []
    for i in indicators:
        lines.append(f"- **{i.get('label','—')}** ({pct(i.get('confidence'))}): {i.get('hint','')}")
    return "\n".join(lines)

# ----------------------------
# Session state
# ----------------------------
from collections import deque
import threading

# ---- init only (NO buttons here) ----
if "running" not in st.session_state:
    st.session_state.running = False

if "analysis_running" not in st.session_state:
    st.session_state.analysis_running = False

if "paused" not in st.session_state:
    st.session_state.paused = False

if "stop_event" not in st.session_state:
    st.session_state.stop_event = threading.Event()

if "timeline" not in st.session_state:
    st.session_state.timeline = deque(maxlen=12)

if "watchdog_labels" not in st.session_state:
    st.session_state.watchdog_labels = []

if "last_watchdog_t" not in st.session_state:
    st.session_state.last_watchdog_t = 0.0

if "last_face" not in st.session_state:
    st.session_state.last_face = {"has_face": False}

if "last_audio" not in st.session_state:
    st.session_state.last_audio = {}

if "final_report_md" not in st.session_state:
    st.session_state.final_report_md = ""

if "report_requested" not in st.session_state:
    st.session_state.report_requested = False

if "report_generated" not in st.session_state:
    st.session_state.report_generated = False


# ----------------------------
# Page header
# ----------------------------
st.title("Interview Signals Dashboard (Audio + Face)")
st.caption("Designed for transparency and bias-aware interpretation. Not for automatic hiring decisions.")

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    mode = st.radio("Mode", ["Live (Webcam + Mic)", "Video file (MP4)"], index=0)

    window_seconds = st.slider("Window (seconds)", 1, 20, 10)

    # Allow 0.5s for live
    hop_seconds = st.slider("Update every (seconds)", 0.5, 20.0, 1.0, step=0.5)

    whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small"], index=0)
    device = st.selectbox("Device", ["cpu"], index=0)
    compute_asr = st.checkbox("Enable transcript (ASR)", value=True)

    st.divider()

    uploaded = None
    if mode == "Video file (MP4)":
        uploaded = st.file_uploader("Upload MP4", type=["mp4", "mov", "mkv"])

    col1, col2, col3 = st.columns(3)

    # START
    if col1.button("▶ Start", use_container_width=True):
        st.session_state.running = True
        st.session_state.analysis_running = True
        st.session_state.stop_event.clear()
        st.session_state.paused = False

        # reset run state
        st.session_state.timeline.clear()
        st.session_state.watchdog_labels = []
        st.session_state.last_watchdog_t = 0.0
        st.session_state.last_face = {"has_face": False}
        st.session_state.last_audio = {}
        st.session_state.final_report_md = ""
        st.session_state.report_requested = False
        st.session_state.report_generated = False

        # live-specific reset
        st.session_state.live_transcript = []
        st.session_state.asr_thread_started = False

    # PAUSE/RESUME toggle
    pause_label = "▶ Resume" if st.session_state.paused else "⏸ Pause"
    if col2.button(
        pause_label,
        use_container_width=True,
        disabled=not st.session_state.running,
    ):
        st.session_state.paused = not st.session_state.paused

    # STOP
    if col3.button(
        "⏹ Stop",
        use_container_width=True,
        disabled=not st.session_state.running,
    ):
        st.session_state.running = False
        st.session_state.analysis_running = False
        st.session_state.stop_event.set()
        st.session_state.report_requested = True
        st.session_state.paused = False
        st.session_state.asr_thread_started = False


        
# Layout placeholders
left = st.empty()
right = st.empty()
cam_box = st.empty()

# ----------------------------
# Functions
# ----------------------------
def push_timeline(ts, transcript):
    if transcript:
        st.session_state.timeline.appendleft({"time": ts, "text": transcript})

def render_ui(audio_out, face_out, fused):
    with left.container():
        st.subheader("Transcript Timeline")
        for item in list(st.session_state.timeline):
            st.markdown(f"**[{item['time']}]** {item['text']}")

    with right.container():
        st.subheader("Latest Window")
        transcript = (audio_out.get("transcript") or "").strip()

        render_badges(st.session_state.watchdog_labels)
        st.info(transcript if transcript else "—")

        conf = fused.get("confidence", "Medium")
        emoji = {"High": "🟢", "Medium": "🟠", "Low": "🔴"}.get(conf, "🟠")
        st.markdown(f"**Confidence:** {emoji} {conf}")

        if fused.get("agreement"):
            st.markdown(f"**Audio/Face agreement:** {fused['agreement']}")

        if fused.get("notes"):
            st.warning("\n".join(fused["notes"]))


        st.subheader("Style Indicators")
        st.markdown(indicators_to_markdown(audio_out.get("style_indicators") or []))

        traits = audio_out.get("big_five_proxy") or {}
        st.subheader("Trait Proxies (Low confidence)")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Openness", pct(traits.get("openness_proxy")))
        c2.metric("Conscientiousness", pct(traits.get("conscientiousness_proxy")))
        c3.metric("Extraversion", pct(traits.get("extraversion_proxy")))
        c4.metric("Agreeableness", pct(traits.get("agreeableness_proxy")))
        c5.metric("Neuroticism", pct(traits.get("neuroticism_proxy")))

        st.subheader("Facial Emotion (Window Average)")
        if face_out and face_out.get("has_face"):
            st.write(f"Top emotion: **{face_out['face_emotion']['label']}**")
            render_face_probs(face_out["face_emotion"]["probs"])
        else:
            st.write("— (no reliable face frames)")

        with st.expander("Debug / Raw outputs", expanded=False):
            st.json({"audio": audio_out, "face": face_out, "fusion": fused})

def generate_report_once(mode: str, window_seconds: int, hop_seconds: int):
    """
    Generate the report ONCE after user pressed Stop.
    Uses st.session_state.last_audio + last_face + watchdog_labels.
    """
    if not st.session_state.report_requested:
        return
    if st.session_state.report_generated:
        return
    if not st.session_state.last_audio:
        return

    summary = {
        "session": {
            "mode": mode,
            "window_seconds": window_seconds,
            "hop_seconds": hop_seconds,
        },
        "data_quality": {
            "last_watchdog_labels": st.session_state.watchdog_labels,
            "face_present": bool(st.session_state.last_face.get("has_face", False)),
            "face_frames": int(st.session_state.last_face.get("face_frames", 0) or 0),
        },
        "latest_audio": {
            "transcript": (st.session_state.last_audio.get("transcript") or "").strip(),
            "style_indicators": st.session_state.last_audio.get("style_indicators") or [],
            "big_five_proxy": st.session_state.last_audio.get("big_five_proxy") or {},
        },
        "latest_face": st.session_state.last_face,
    }

    with st.spinner("Generating candidate report..."):
        st.session_state.final_report_md = run_report(summary)

    st.session_state.report_generated = True
    st.session_state.report_requested = False

# ----------------------------
# If not running: show report (if exists) and stop
# ----------------------------
if not st.session_state.running:
    # If stop was pressed, generate report once
    generate_report_once(mode, window_seconds, hop_seconds)

    if st.session_state.final_report_md:
        st.subheader("Final Candidate Report")
        st.markdown(st.session_state.final_report_md)
    else:
        st.info("Click Start to begin.")
    st.stop()
# ----------------------------
# Ensure Live ASR + Live transcript state exists
# ----------------------------
if "live_transcript" not in st.session_state:
    st.session_state.live_transcript = []

if "asr_thread_started" not in st.session_state:
    st.session_state.asr_thread_started = False

# Create ASR model once (for live mode)
if "live_asr" not in st.session_state:
    from employment_ai_traits.asr_fw import FasterWhisperASR
    st.session_state.live_asr = FasterWhisperASR(model_size=whisper_model, device=device)

cfg_audio = RollingConfig(window_seconds=float(window_seconds), hop_seconds=float(hop_seconds))


# ============================================================
# LIVE MODE
# ============================================================
if mode == "Live (Webcam + Mic)":
   # refresh UI at hop_seconds cadence
    st_autorefresh(interval=int(float(hop_seconds) * 1000), key="live_refresh")

    # webrtc_ctx = webrtc_streamer(
    #     key="live-av",
    #     mode=WebRtcMode.SENDRECV,
    #     rtc_configuration=RTC_CONFIGURATION,
    #     media_stream_constraints={"video": True, "audio": True},
    #     video_processor_factory=UserCamProcessor,
    #     audio_processor_factory=MicAudioProcessor,
    #     async_processing=True,
    # )

    # # WebRTC access gate
    # if not webrtc_ctx.state.playing:
    #     st.info("Click Start in the WebRTC component to allow camera/mic access.")
    #     st.stop()
    webrtc_ctx = webrtc_streamer(
        key="live-av",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": True},
        video_processor_factory=UserCamProcessor,
        audio_processor_factory=MicAudioProcessor,
        async_processing=True,
    )

    if not webrtc_ctx.state.playing:
        st.info("Click ▶ Start to enable camera & microphone")
        st.stop()

        # Your app Start gate
        if st.session_state.stop_event.is_set() or not st.session_state.running:
            st.info("Press ▶ Start to begin analysis.")
            st.stop()

        # Build analyzers once (store in session_state like upload mode)
        if "face_live" not in st.session_state:
            cfg_face = FaceRollingConfig(
                window_seconds=float(window_seconds),
                hop_seconds=float(hop_seconds),
            )
            # source=None → external frames
            st.session_state.face_live = FaceRollingAnalyzer(cfg=cfg_face, source=None)

        if "live_asr" not in st.session_state:
            st.session_state.live_asr = FasterWhisperASR(model_size=whisper_model, device=device)

        if "audio_live" not in st.session_state:
            # lightweight live audio analyzer using your FasterWhisperASR
            st.session_state.audio_buf = np.zeros(0, dtype=np.float32)

        # Pause gate
        if st.session_state.paused:
            st.info("Paused.")
            st.stop()

        # ---- frame ----
        
        if webrtc_ctx.video_processor: 
            frame_bgr = webrtc_ctx.video_processor.get_latest() 
        else:
            frame_bgr=None
        if frame_bgr is None:
            st.warning("Waiting for camera frames...")
            st.stop()

        # ---- audio (mic -> ASR) produce aout like upload mode ----
        aout = None
        # if compute_asr and webrtc_ctx.audio_processor:
        #     x, sr = webrtc_ctx.audio_processor.pop_audio()
        #     if x is not None and sr is not None:
        if webrtc_ctx.audio_processor:
            result = webrtc_ctx.audio_processor.pop_audio()
            if result:
                x, sr = result
                if sr != 16000:
                    x = resample_poly(x, 16000, sr)
                # rolling window buffer
                st.session_state.audio_buf = np.concatenate([st.session_state.audio_buf, x])
                max_len = int(float(window_seconds) * 16000)
                if st.session_state.audio_buf.size > max_len:
                    st.session_state.audio_buf = st.session_state.audio_buf[-max_len:]

                # transcribe when enough data
                if st.session_state.audio_buf.size > int(0.5 * 16000):
                    text = st.session_state.live_asr.transcribe_array(st.session_state.audio_buf, sr=16000)
                    aout = {"transcript": text, "asr_conf": 0.0}

        # ---- face/emotion (same dict structure as upload mode) ----
        last_face = st.session_state.face_live.process_frame(frame_bgr)

        ts = pd.Timestamp.now().strftime("%H:%M:%S")

        # Timeline like upload mode
        if aout:
            transcript = (aout.get("transcript") or "").strip()
            push_timeline(ts, transcript)
            st.session_state.last_audio = aout
        else:
            st.session_state.last_audio = {}

        st.session_state.last_face = last_face

        # fuse + render like upload mode
        fused = fuse(aout or {}, last_face)
        render_ui(aout or {}, last_face, fused)

        # watchdog like upload mode
        now = time.time()
        if now - st.session_state.last_watchdog_t >= 10:
            st.session_state.last_watchdog_t = now
            snapshot = {
                "t": ts,
                "mode": "live",
                "audio": {"asr_conf": float((aout or {}).get("asr_conf", 0.0)) if aout else None},
                "video": {
                    "has_face": bool(last_face.get("has_face", False)),
                    "face_frames": int(last_face.get("face_frames", 0) or 0),
                    "top_emotion_conf": float(last_face.get("face_confidence", 0.0) or 0.0),
                },
            }
            st.session_state.watchdog_labels = cached_watchdog(json.dumps(snapshot, sort_keys=True))



# ============================================================
# FILE / UPLOAD MODE (keep your current logic)
# ============================================================
else:
    if uploaded is None:
        st.warning("Upload a video file first.")
        st.stop()

    import os

    has_audio = True
    tmp_wav = None

    # Save uploaded video to temp file
    tmp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp_video.write(uploaded.read())
    tmp_video.flush()
    tmp_video.close()

    # Probe for audio
    if not video_has_audio(tmp_video.name):
        has_audio = False
        st.warning("⚠️ This video has no audio track. Audio analysis and transcript will be skipped.")

    # Extract audio only if it exists
    if has_audio:
        tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp_wav.close()

        cmd = [
            "ffmpeg", "-y",
            "-i", tmp_video.name,
            "-map", "0:a:0",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            tmp_wav.name
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or os.path.getsize(tmp_wav.name) < 1024:
            st.warning("⚠️ Audio extraction failed. Continuing with video-only analysis.")
            has_audio = False

    # Show uploaded video always
    st.subheader("Uploaded video (playback)")
    st.video(tmp_video.name)

    # Show extracted audio only if we actually have it
    if has_audio and tmp_wav:
        st.caption("Extracted audio (debug)")
        st.audio(tmp_wav.name)

    # Build analyzers
    audio = None
    if has_audio and tmp_wav:
        cfg_file = FileRollingConfig(window_seconds=float(window_seconds), hop_seconds=float(hop_seconds))
        audio = FileRollingAnalyzer(
            tmp_wav.name,
            cfg=cfg_file,
            whisper_model=whisper_model,
            device=device,
            compute_asr=compute_asr,
        )

    cfg_face = FaceRollingConfig(window_seconds=float(window_seconds), hop_seconds=float(hop_seconds))
    face = FaceRollingAnalyzer(cfg=cfg_face, source=tmp_video.name)
    face.start()

    time.sleep(0.1)

    # Iterate
    audio_iter = audio.run() if (has_audio and audio) else [None]

    for aout in audio_iter:
        # STOP / RUN gate
        if st.session_state.stop_event.is_set() or not st.session_state.running:
            break

        # PAUSE gate
        while st.session_state.paused and not st.session_state.stop_event.is_set():
            time.sleep(0.1)

        if st.session_state.stop_event.is_set() or not st.session_state.running:
            break

        last_face = face.get_latest()
        ts = pd.Timestamp.now().strftime("%H:%M:%S")

        # Timeline + last_audio only if audio exists
        if has_audio and aout:
            transcript = (aout.get("transcript") or "").strip()
            push_timeline(ts, transcript)
            st.session_state.last_audio = aout
        else:
            st.session_state.last_audio = {}

        st.session_state.last_face = last_face

        fused = fuse(aout or {}, last_face)
        render_ui(aout or {}, last_face, fused)

        # Watchdog
        now = time.time()
        if now - st.session_state.last_watchdog_t >= 10:
            st.session_state.last_watchdog_t = now

            snapshot = {
                "t": ts,
                "mode": "file",
                "audio": {
                    "asr_conf": float((aout or {}).get("asr_conf", 0.0)) if has_audio else None,
                },
                "video": {
                    "has_face": bool(last_face.get("has_face", False)),
                    "face_frames": int(last_face.get("face_frames", 0) or 0),
                    "top_emotion_conf": float(last_face.get("face_confidence", 0.0) or 0.0),
                },
            }

            st.session_state.watchdog_labels = cached_watchdog(json.dumps(snapshot, sort_keys=True))

        time.sleep(0.05)

    face.stop()

    # Cleanup
    try:
        os.remove(tmp_video.name)
        if tmp_wav:
            os.remove(tmp_wav.name)
    except Exception:
        pass
