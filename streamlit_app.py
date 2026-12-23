import threading
import time
from pathlib import Path

import av
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from ultralytics import YOLO


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI Home Safety System",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 AI Home Safety Monitoring System")
st.write("Real-time camera detection using YOLO")


# =====================================
# LOAD YOLO MODEL
# =====================================

MODEL_PATH = Path(__file__).parent / "best.pt"


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


if not MODEL_PATH.exists():
    st.error("YOLO model file not found!")
    st.stop()

model = load_model()


# =====================================
# SHARED STATE
# =====================================

@st.cache_resource
def get_shared_state():
    # cache_resource keeps this single object alive across Streamlit reruns,
    # so the video thread and the dashboard always read/write the same data.
    return {
        "lock": threading.Lock(),
        "counts": {},
        "alert": False,
        "alert_class": "",
        "event_id": 0,
        "last_alert_time": 0.0,
        "confidence": 0.45,
        "alert_classes": [],
        "cooldown": 5,
    }


state = get_shared_state()


# =====================================
# ALARM SOUND
# =====================================

def alarm_sound_html(tag):
    # The tag is written into the HTML so each new alarm changes the iframe
    # content, which makes the browser reload it and play the beeps again.
    return f"""
<!-- {tag} -->
<script>
const ctx = new (window.AudioContext || window.webkitAudioContext)();
ctx.resume();
const gain = ctx.createGain();
gain.gain.value = 0.3;
gain.connect(ctx.destination);
for (let i = 0; i < 3; i++) {{
    const osc = ctx.createOscillator();
    osc.type = "square";
    osc.frequency.value = 700;
    osc.connect(gain);
    osc.start(ctx.currentTime + i * 0.5);
    osc.stop(ctx.currentTime + i * 0.5 + 0.3);
}}
setTimeout(() => ctx.close(), 2500);
</script>
"""


# =====================================
# VIDEO DETECTION
# =====================================

def video_frame_callback(frame):

    img = frame.to_ndarray(format="bgr24")

    with state["lock"]:
        confidence = state["confidence"]
        alert_classes = list(state["alert_classes"])
        cooldown = state["cooldown"]

    # YOLO prediction
    result = model.predict(
        img,
        conf=confidence,
        imgsz=640,
        verbose=False
    )[0]

    # Draw bounding boxes
    annotated = result.plot()

    # Count detected objects
    counts = {}
    for box in result.boxes:
        name = result.names[int(box.cls[0])]
        counts[name] = counts.get(name, 0) + 1

    # Which detected classes should trigger the alarm
    matching = [name for name in counts if name in alert_classes]

    now = time.monotonic()

    with state["lock"]:
        state["counts"] = counts

        if matching:
            # Visual alert on every detection
            state["alert"] = True
            state["alert_class"] = ", ".join(matching)

            # Sound is throttled by the cooldown
            if now - state["last_alert_time"] >= cooldown:
                state["event_id"] += 1
                state["last_alert_time"] = now
        else:
            state["alert"] = False
            state["alert_class"] = ""

    return av.VideoFrame.from_ndarray(annotated, format="bgr24")


# =====================================
# SIDEBAR SETTINGS
# =====================================

st.sidebar.header("Detection Settings")

available_classes = list(model.names.values())

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.10, 1.00, 0.25, 0.05
)

selected_classes = st.sidebar.multiselect(
    "Select objects that trigger alarm",
    available_classes,
    default=available_classes
)

cooldown = st.sidebar.slider(
    "Alarm Cooldown (seconds)",
    2, 15, 5
)

with state["lock"]:
    state["confidence"] = confidence
    state["alert_classes"] = selected_classes
    state["cooldown"] = cooldown


# =====================================
# BROWSER ALARM TEST
# =====================================

st.subheader("🔊 Alarm System")

st.write(
    "First enable browser audio. "
    "This allows the browser to play the alarm."
)

if st.button("Enable and Test Alarm"):
    # Unique tag per click so the sound plays on every click
    components.html(alarm_sound_html(f"test-{time.time()}"), height=0)


# =====================================
# LIVE CAMERA
# =====================================

st.subheader("📷 Live Camera Detection")

ctx = webrtc_streamer(
    key="home-safety-camera",
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=video_frame_callback,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True,
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    }
)


# =====================================
# DASHBOARD
# =====================================

@st.fragment(run_every="500ms")
def dashboard():

    with state["lock"]:
        counts = dict(state["counts"])
        alert = state["alert"]
        alert_class = state["alert_class"]
        event_id = state["event_id"]

    # Ignore alarms that fired before this page was opened
    if "alarm_baseline" not in st.session_state:
        st.session_state.alarm_baseline = event_id

    col1, col2, col3 = st.columns(3)

    col1.metric("Objects Detected", sum(counts.values()))
    col2.metric("Unique Classes", len(counts))
    col3.metric("Camera Status", "ACTIVE" if ctx.state.playing else "STOPPED")

    if alert:
        st.error(f"🚨 ALERT! Detected: {alert_class}")
    elif ctx.state.playing:
        st.success("Monitoring: No selected alert object detected")
    else:
        st.info("Camera is currently stopped.")

    if counts:
        st.write("### Detected Objects")
        st.json(counts)

    # This iframe stays mounted on every refresh. It only changes (and
    # beeps) when a new alarm event arrives.
    if event_id > st.session_state.alarm_baseline:
        alarm_html = alarm_sound_html(f"event-{event_id}")
    else:
        alarm_html = f"<!-- idle {event_id} -->"

    components.html(alarm_html, height=0)


dashboard()

st.divider()

st.caption(
    "AI Home Safety System | YOLO Live Object Detection"
)