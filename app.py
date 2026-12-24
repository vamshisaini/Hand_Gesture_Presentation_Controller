# ==========================================================
# Hand Gesture Recognition using ANN
# Streamlit Application
# ==========================================================

import streamlit as st

# Must be imported before TensorFlow / MediaPipe, otherwise Linux segfaults
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import cv2
import numpy as np
import tensorflow as tf
import joblib
import json
import os
import socket
import time

import av

from gesture_check import matches_shape
from relay import (MQTT_HOST, MQTT_PORT, PREVIEW_ADDRESS,
                   PREVIEW_WIDTH, clean_code,
                   new_client, topic)

from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI Presentation Controller",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=DM+Sans:wght@400;500;700&display=swap');
.stApp{background:radial-gradient(circle at 15% 10%,#14564f 0,transparent 40%),radial-gradient(circle at 90% 60%,#3a3320 0,transparent 40%),#071C1E;background-size:140% 140%;animation:drift 18s ease-in-out infinite alternate;font-family:'DM Sans',sans-serif}
@keyframes drift{to{background-position:30% 20%,70% 80%,0 0}}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1100px;padding-top:3.5rem}
section[data-testid="stSidebar"]{background:#0B2426;border-right:1px solid #D9B87155}
h1,h2,h3,.hero b,.card b,.stat b{font-family:'Fraunces',serif;color:#F6F0E1}
.hero{text-align:center;padding:1rem 0 1.5rem}
.hero b{display:block;font-size:clamp(2.4rem,6vw,4.6rem);line-height:1.1;background:linear-gradient(100deg,#D9B871 20%,#FFF3D1 45%,#D9B871 70%);background-size:250% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 7s linear infinite}
@keyframes shine{to{background-position:-250% 0}}
.hero p{max-width:36rem;margin:1rem auto;color:#B9D3CB;font-size:1.1rem}
.orb{width:120px;height:120px;margin:0 auto 1.2rem;border-radius:50%;display:grid;place-items:center;font-size:3.6rem;border:1px solid #D9B871;box-shadow:0 0 0 12px #D9B87118,0 0 0 26px #D9B8710c,0 0 50px #D9B87166;animation:pulse 3.5s ease-in-out infinite}
@keyframes pulse{50%{box-shadow:0 0 0 18px #D9B87122,0 0 0 40px #D9B87108,0 0 70px #D9B87199}}
.chips{display:flex;flex-wrap:wrap;gap:.6rem;justify-content:center}
.chip{padding:.45rem 1rem;border-radius:99px;border:1px solid #ffffff2e;background:#ffffff0d;color:#F6F0E1}
.chip.on{border-color:#7FD1B0;background:#7FD1B022}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1rem;margin-bottom:1rem}
.card,.stat{padding:1.3rem;border-radius:4px 28px;background:linear-gradient(150deg,#123A3B,#0B2426);border:1px solid #D9B87155;color:#B9D3CB;transition:transform .25s,border-color .25s}
.card:hover{transform:translateY(-6px);border-color:#D9B871}
.card b{display:block;font-size:1.25rem;margin-bottom:.4rem}
.card i{display:block;font-style:normal;font-size:2.8rem}
.stat{text-align:center}.stat b{display:block;font-size:2.4rem;color:#D9B871}
video{border:2px solid #D9B871;border-radius:20px;box-shadow:0 0 60px #D9B87144}
.stApp{isolation:isolate}
.stApp::before,.stApp::after{content:"";position:fixed;inset:0;pointer-events:none;z-index:-1}
.stApp::before{background:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI1MjAiIGhlaWdodD0iNTIwIiBzdHJva2U9IiNEOUI4NzEiIGZpbGw9IiNGNkRGQTQiIG9wYWNpdHk9Ii4xNiI+PGcgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMjAsMzApIHJvdGF0ZSgtMTIgMTAwIDEwMCkiPjxsaW5lIHgxPSIxMDAiIHkxPSIxOTAiIHgyPSI3MCIgeTI9IjE3MCIvPjxsaW5lIHgxPSI3MCIgeTE9IjE3MCIgeDI9IjQ4IiB5Mj0iMTQ1Ii8+PGxpbmUgeDE9IjQ4IiB5MT0iMTQ1IiB4Mj0iMzIiIHkyPSIxMjIiLz48bGluZSB4MT0iMzIiIHkxPSIxMjIiIHgyPSIyMCIgeTI9IjEwMCIvPjxsaW5lIHgxPSIxMDAiIHkxPSIxOTAiIHgyPSI3NSIgeTI9IjExMCIvPjxsaW5lIHgxPSI3NSIgeTE9IjExMCIgeDI9IjY4IiB5Mj0iNzUiLz48bGluZSB4MT0iNjgiIHkxPSI3NSIgeDI9IjY0IiB5Mj0iNTIiLz48bGluZSB4MT0iNjQiIHkxPSI1MiIgeDI9IjYxIiB5Mj0iMzAiLz48bGluZSB4MT0iMTAwIiB5MT0iMTA1IiB4Mj0iMTAwIiB5Mj0iNjYiLz48bGluZSB4MT0iMTAwIiB5MT0iNjYiIHgyPSIxMDAiIHkyPSI0MCIvPjxsaW5lIHgxPSIxMDAiIHkxPSI0MCIgeDI9IjEwMCIgeTI9IjE2Ii8+PGxpbmUgeDE9IjEyMyIgeTE9IjExMCIgeDI9IjEzMCIgeTI9Ijc1Ii8+PGxpbmUgeDE9IjEzMCIgeTE9Ijc1IiB4Mj0iMTM0IiB5Mj0iNTIiLz48bGluZSB4MT0iMTM0IiB5MT0iNTIiIHgyPSIxMzciIHkyPSIzMiIvPjxsaW5lIHgxPSIxMDAiIHkxPSIxOTAiIHgyPSIxNDMiIHkyPSIxMjIiLz48bGluZSB4MT0iMTQzIiB5MT0iMTIyIiB4Mj0iMTU4IiB5Mj0iOTgiLz48bGluZSB4MT0iMTU4IiB5MT0iOTgiIHgyPSIxNjciIHkyPSI4MCIvPjxsaW5lIHgxPSIxNjciIHkxPSI4MCIgeDI9IjE3NSIgeTI9IjYyIi8+PGxpbmUgeDE9Ijc1IiB5MT0iMTEwIiB4Mj0iMTAwIiB5Mj0iMTA1Ii8+PGxpbmUgeDE9IjEwMCIgeTE9IjEwNSIgeDI9IjEyMyIgeTI9IjExMCIvPjxsaW5lIHgxPSIxMjMiIHkxPSIxMTAiIHgyPSIxNDMiIHkyPSIxMjIiLz48Y2lyY2xlIGN4PSIxMDAiIGN5PSIxOTAiIHI9IjMiLz48Y2lyY2xlIGN4PSI3MCIgY3k9IjE3MCIgcj0iMyIvPjxjaXJjbGUgY3g9IjQ4IiBjeT0iMTQ1IiByPSIzIi8+PGNpcmNsZSBjeD0iMzIiIGN5PSIxMjIiIHI9IjMiLz48Y2lyY2xlIGN4PSIyMCIgY3k9IjEwMCIgcj0iMyIvPjxjaXJjbGUgY3g9Ijc1IiBjeT0iMTEwIiByPSIzIi8+PGNpcmNsZSBjeD0iNjgiIGN5PSI3NSIgcj0iMyIvPjxjaXJjbGUgY3g9IjY0IiBjeT0iNTIiIHI9IjMiLz48Y2lyY2xlIGN4PSI2MSIgY3k9IjMwIiByPSIzIi8+PGNpcmNsZSBjeD0iMTAwIiBjeT0iMTA1IiByPSIzIi8+PGNpcmNsZSBjeD0iMTAwIiBjeT0iNjYiIHI9IjMiLz48Y2lyY2xlIGN4PSIxMDAiIGN5PSI0MCIgcj0iMyIvPjxjaXJjbGUgY3g9IjEwMCIgY3k9IjE2IiByPSIzIi8+PGNpcmNsZSBjeD0iMTIzIiBjeT0iMTEwIiByPSIzIi8+PGNpcmNsZSBjeD0iMTMwIiBjeT0iNzUiIHI9IjMiLz48Y2lyY2xlIGN4PSIxMzQiIGN5PSI1MiIgcj0iMyIvPjxjaXJjbGUgY3g9IjEzNyIgY3k9IjMyIiByPSIzIi8+PGNpcmNsZSBjeD0iMTQzIiBjeT0iMTIyIiByPSIzIi8+PGNpcmNsZSBjeD0iMTU4IiBjeT0iOTgiIHI9IjMiLz48Y2lyY2xlIGN4PSIxNjciIGN5PSI4MCIgcj0iMyIvPjxjaXJjbGUgY3g9IjE3NSIgY3k9IjYyIiByPSIzIi8+PC9nPjxnIHRyYW5zZm9ybT0idHJhbnNsYXRlKDMwMCwyOTApIHJvdGF0ZSgxOCAxMDAgMTAwKSBzY2FsZSguOCkiPjxsaW5lIHgxPSIxMDAiIHkxPSIxOTAiIHgyPSI3MCIgeTI9IjE3MCIvPjxsaW5lIHgxPSI3MCIgeTE9IjE3MCIgeDI9IjQ4IiB5Mj0iMTQ1Ii8+PGxpbmUgeDE9IjQ4IiB5MT0iMTQ1IiB4Mj0iMzIiIHkyPSIxMjIiLz48bGluZSB4MT0iMzIiIHkxPSIxMjIiIHgyPSIyMCIgeTI9IjEwMCIvPjxsaW5lIHgxPSIxMDAiIHkxPSIxOTAiIHgyPSI3NSIgeTI9IjExMCIvPjxsaW5lIHgxPSI3NSIgeTE9IjExMCIgeDI9IjY4IiB5Mj0iNzUiLz48bGluZSB4MT0iNjgiIHkxPSI3NSIgeDI9IjY0IiB5Mj0iNTIiLz48bGluZSB4MT0iNjQiIHkxPSI1MiIgeDI9IjYxIiB5Mj0iMzAiLz48bGluZSB4MT0iMTAwIiB5MT0iMTA1IiB4Mj0iMTAwIiB5Mj0iNjYiLz48bGluZSB4MT0iMTAwIiB5MT0iNjYiIHgyPSIxMDAiIHkyPSI0MCIvPjxsaW5lIHgxPSIxMDAiIHkxPSI0MCIgeDI9IjEwMCIgeTI9IjE2Ii8+PGxpbmUgeDE9IjEyMyIgeTE9IjExMCIgeDI9IjEzMCIgeTI9Ijc1Ii8+PGxpbmUgeDE9IjEzMCIgeTE9Ijc1IiB4Mj0iMTM0IiB5Mj0iNTIiLz48bGluZSB4MT0iMTM0IiB5MT0iNTIiIHgyPSIxMzciIHkyPSIzMiIvPjxsaW5lIHgxPSIxMDAiIHkxPSIxOTAiIHgyPSIxNDMiIHkyPSIxMjIiLz48bGluZSB4MT0iMTQzIiB5MT0iMTIyIiB4Mj0iMTU4IiB5Mj0iOTgiLz48bGluZSB4MT0iMTU4IiB5MT0iOTgiIHgyPSIxNjciIHkyPSI4MCIvPjxsaW5lIHgxPSIxNjciIHkxPSI4MCIgeDI9IjE3NSIgeTI9IjYyIi8+PGxpbmUgeDE9Ijc1IiB5MT0iMTEwIiB4Mj0iMTAwIiB5Mj0iMTA1Ii8+PGxpbmUgeDE9IjEwMCIgeTE9IjEwNSIgeDI9IjEyMyIgeTI9IjExMCIvPjxsaW5lIHgxPSIxMjMiIHkxPSIxMTAiIHgyPSIxNDMiIHkyPSIxMjIiLz48Y2lyY2xlIGN4PSIxMDAiIGN5PSIxOTAiIHI9IjMiLz48Y2lyY2xlIGN4PSI3MCIgY3k9IjE3MCIgcj0iMyIvPjxjaXJjbGUgY3g9IjQ4IiBjeT0iMTQ1IiByPSIzIi8+PGNpcmNsZSBjeD0iMzIiIGN5PSIxMjIiIHI9IjMiLz48Y2lyY2xlIGN4PSIyMCIgY3k9IjEwMCIgcj0iMyIvPjxjaXJjbGUgY3g9Ijc1IiBjeT0iMTEwIiByPSIzIi8+PGNpcmNsZSBjeD0iNjgiIGN5PSI3NSIgcj0iMyIvPjxjaXJjbGUgY3g9IjY0IiBjeT0iNTIiIHI9IjMiLz48Y2lyY2xlIGN4PSI2MSIgY3k9IjMwIiByPSIzIi8+PGNpcmNsZSBjeD0iMTAwIiBjeT0iMTA1IiByPSIzIi8+PGNpcmNsZSBjeD0iMTAwIiBjeT0iNjYiIHI9IjMiLz48Y2lyY2xlIGN4PSIxMDAiIGN5PSI0MCIgcj0iMyIvPjxjaXJjbGUgY3g9IjEwMCIgY3k9IjE2IiByPSIzIi8+PGNpcmNsZSBjeD0iMTIzIiBjeT0iMTEwIiByPSIzIi8+PGNpcmNsZSBjeD0iMTMwIiBjeT0iNzUiIHI9IjMiLz48Y2lyY2xlIGN4PSIxMzQiIGN5PSI1MiIgcj0iMyIvPjxjaXJjbGUgY3g9IjEzNyIgY3k9IjMyIiByPSIzIi8+PGNpcmNsZSBjeD0iMTQzIiBjeT0iMTIyIiByPSIzIi8+PGNpcmNsZSBjeD0iMTU4IiBjeT0iOTgiIHI9IjMiLz48Y2lyY2xlIGN4PSIxNjciIGN5PSI4MCIgcj0iMyIvPjxjaXJjbGUgY3g9IjE3NSIgY3k9IjYyIiByPSIzIi8+PC9nPjwvc3ZnPg==");animation:glide 60s linear infinite}
.stApp::after{background-image:radial-gradient(2px 2px at 20px 30px,#F6DFA4,transparent),radial-gradient(1.5px 1.5px at 130px 90px,#7FD1B0,transparent),radial-gradient(1px 1px at 80px 160px,#fff,transparent);background-size:200px 200px;opacity:.45;animation:rise 30s linear infinite}
@keyframes glide{to{background-position:520px 520px}}
@keyframes rise{to{background-position:0 -400px}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>
<div class="hero"><div class="orb"><span>🖐️</span></div><b>Your hand is the remote</b>
<p>Move through your PowerPoint with a gesture. Stay with your audience, away from the keyboard.</p></div>
""")

status_bar = st.empty()

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).parent 

MODEL_PATH = PROJECT_ROOT / "models" / "hand_gesture_ann.keras"

HAND_LANDMARKER_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

SCALER_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "standard_scaler.pkl"
)

LABEL_MAPPING_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "label_mapping.json"
)

# ==========================================================
# Dataset Path
# ==========================================================

DATASET_PATH = Path(
    "datasets/raw/NUS Hand Posture dataset-II/Hand Postures"
)


CONFIDENCE_THRESHOLD = 0.70

HOLD_FRAMES = 5       # frames a gesture must stay the same before it is sent
MESSAGE_SECONDS = 2.5  # how long a result stays on screen

# ==========================================================
# Gesture Configuration
# ==========================================================

GESTURE_NAMES = {
    "h": "PAUSE / RESUME",
    "b": "NEXT SLIDE",
    "c": "PREVIOUS SLIDE",
}

ACTION_ICONS = {
    "h": "⏯️",
    "b": "➡️",
    "c": "⬅️",
}
# ==========================================================
# Presentation Commands
# ==========================================================

# Key presses happen in local_agent.py, on the presenter's laptop
PRESENTATION_COMMANDS = {"h", "b", "c"}

# ==========================================================
# Load Trained ANN Model
# ==========================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


# ==========================================================
# Load StandardScaler
# ==========================================================

@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)


# ==========================================================
# Load Label Mapping
# ==========================================================

@st.cache_data
def load_label_mapping():
    with open(LABEL_MAPPING_PATH, "r") as file:
        return json.load(file)


# ==========================================================
# Load Components
# ==========================================================

try:
    model = load_model()
    scaler = load_scaler()
    label_mapping = load_label_mapping()

except Exception as e:
    st.error("❌ Failed to load the required project files.")
    st.exception(e)
    st.stop()

# ==========================================================
# Link to the laptop agent
# ==========================================================

class AgentLink:

    def __init__(self):
        self.codes = set()
        self.replies = {}  # code -> (time, text)
        self.client = new_client()
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.connect_async(MQTT_HOST, MQTT_PORT, keepalive=30)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        for code in list(self.codes):
            client.subscribe(topic(code, "ack"))

    def _on_message(self, client, userdata, msg):
        code = msg.topic.split("/")[1]
        self.replies[code] = (time.time(), msg.payload.decode(errors="ignore"))

    def pair(self, code):
        if code not in self.codes:
            self.codes.add(code)
            self.client.subscribe(topic(code, "ack"))

    def send(self, code, message, kind="cmd"):
        if not code or not self.client.is_connected():
            return False
        self.client.publish(topic(code, kind), message)
        return True


@st.cache_resource
def load_agent_link():
    return AgentLink()


agent_link = load_agent_link()


class VideoProcessor(VideoProcessorBase):

    def __init__(self):
        self.detector = detector

        #self.overlay = status_overlay

        # Gesture state
        self.last_gesture = None
        self.gesture_ready = True

        # Prevent accidental repeated commands
        self.last_command_time = 0.0
        self.command_cooldown = 1.5

        self.latest_frame = None

        # Live Feedback
        self.current_gesture = "None"
        self.current_confidence = 0.0
        self.current_action = "Waiting for gesture..."
        self.status = "READY"

        # Pairing code of the laptop agent
        self.code = ""

        # Steady-gesture counter
        self.held_gesture = None
        self.held_count = 0
        self.failed_time = 0.0

        # Floating window updates
        self.preview = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.preview_time = 0.0
        self.shared_text = ""

    def current_status(self):
        now = time.time()
        if self.current_action == "UNKNOWN GESTURE":
            return "IGNORED"
        if now - self.failed_time < MESSAGE_SECONDS:
            return "NOT PAIRED / OFFLINE"
        if now - self.last_command_time < MESSAGE_SECONDS:
            reply_time, reply = agent_link.replies.get(self.code, (0.0, ""))
            return reply if reply_time >= self.last_command_time else "SENT"
        return "READY"

    def share(self, image):
        """Update the floating window on the presenter's laptop."""
        text = f"{self.current_action}  |  {self.status}"
        if self.code and text != self.shared_text:
            if agent_link.send(self.code, text, "state"):
                self.shared_text = text

        if time.time() - self.preview_time >= 0.1:
            self.preview_time = time.time()
            height, width = image.shape[:2]
            small = cv2.resize(
                image, (PREVIEW_WIDTH, int(PREVIEW_WIDTH * height / width)))
            ok, jpeg = cv2.imencode(".jpg", small,
                                    [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                try:
                    self.preview.sendto(jpeg.tobytes(), PREVIEW_ADDRESS)
                except OSError:
                    pass

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        self.latest_frame = img.copy()

        # BGR → RGB
        rgb_frame = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        # MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Detect hand
        result = self.detector.detect(mp_image)

        # --------------------------------------------------
        # NO HAND
        # --------------------------------------------------

        if not result.hand_landmarks:


            # Hand removed → system becomes ready
            self.gesture_ready = True
            self.last_gesture = None
            self.held_gesture = None
            self.held_count = 0

            self.current_gesture = "None"
            self.current_action = "Waiting for gesture..."
            self.status = self.current_status()
            self.share(img)

            return av.VideoFrame.from_ndarray(
                img,
                format="bgr24"
            )

        # --------------------------------------------------
        # HAND DETECTED
        # --------------------------------------------------

        hand_landmarks = result.hand_landmarks[0]

        features = extract_landmarks(
            hand_landmarks
        )

        if len(features) != 63:

            return av.VideoFrame.from_ndarray(
                img,
                format="bgr24"
            )


        # ANN prediction

        gesture, confidence, probabilities = (
            predict_gesture(features)
        )

        self.current_gesture = gesture.upper()
        self.current_confidence = confidence

        gesture_key = str(gesture).strip().lower()

        # Accept only a confident prediction whose finger shape also matches
        recognised = (
            gesture_key in PRESENTATION_COMMANDS
            and confidence >= CONFIDENCE_THRESHOLD
            and matches_shape(gesture_key, hand_landmarks)
        )

        if recognised:
            self.current_action = (
                f"{ACTION_ICONS[gesture_key]} {GESTURE_NAMES[gesture_key]}"
            )
            if gesture_key == self.held_gesture:
                self.held_count += 1
            else:
                self.held_gesture = gesture_key
                self.held_count = 1
        else:
            self.current_gesture = "UNKNOWN"
            self.current_action = "UNKNOWN GESTURE"
            self.held_gesture = None
            self.held_count = 0

        # Draw landmarks
        annotated_frame = draw_hand_landmarks(
            rgb_frame.copy(),
            hand_landmarks
        )

        # Draw bounding box
        annotated_frame = draw_bounding_box(
            annotated_frame,
            hand_landmarks
        )

        # --------------------------------------------------
        # COMMAND EXECUTION
        # --------------------------------------------------

        current_time = time.time()

        # Execute once per steady gesture
        if (
            self.gesture_ready
            and self.held_count >= HOLD_FRAMES
            and current_time - self.last_command_time >= self.command_cooldown
        ):

            if agent_link.send(self.code, gesture_key):

                self.last_command_time = current_time

                # Lock until the hand is removed
                self.gesture_ready = False

                self.last_gesture = gesture

            else:

                self.failed_time = current_time

        self.status = self.current_status()

        # RGB → BGR
        annotated_frame = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_RGB2BGR
        )

        # --------------------------------------------------
        # LIVE INFORMATION OVERLAY
        # --------------------------------------------------

        display_gesture = self.current_gesture

        if display_gesture != "NONE":

            confidence_text = (
                f"Confidence: "
                f"{self.current_confidence * 100:.1f}%"
            )

        else:

            confidence_text = "Confidence: --"

        

        cv2.putText(
            annotated_frame,
            confidence_text,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Action: {self.current_action}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Status: {self.status}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        self.share(annotated_frame)

        return av.VideoFrame.from_ndarray(
            annotated_frame,
            format="bgr24"
        )

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.header("Connect your laptop")
    st.write("Run `python local_agent.py`, then paste the code it shows.")

    code_input = st.text_input("Pairing code", placeholder="12-character code",type = "password")
    pairing_code = clean_code(code_input)

    if pairing_code:
        agent_link.pair(pairing_code)
        st.caption("Code saved. Open your slides and press F5.")
    elif code_input:
        st.caption("That code is not valid. Copy it again from the agent window.")

    st.divider()
    st.subheader("MediaPipe")
    st.write("Finds **21 landmarks** on your hand, each with x, y and z, giving **63 values**.")
    st.subheader("ANN")
    st.write("Layers of **128, 64 and 10 neurons**  " )


# ==========================================================
# Initialize MediaPipe Hand Landmarker
# ==========================================================

@st.cache_resource
def load_hand_landmarker():

    base_options = python.BaseOptions(
        model_asset_path=str(HAND_LANDMARKER_PATH)
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE
    )

    return vision.HandLandmarker.create_from_options(options)


try:
    detector = load_hand_landmarker()

except Exception as e:
    st.error("❌ Failed to initialize MediaPipe Hand Landmarker.")
    st.exception(e)
    st.stop()

# ==========================================================
# Extract Landmark Features
# ==========================================================

def extract_landmarks(hand_landmarks):

    features = []

    for landmark in hand_landmarks:

        features.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    return np.array(features, dtype=np.float32)


# ==========================================================
# Predict Gesture
# ==========================================================

def predict_gesture(features):

    # Scale the 63 landmark features
    scaled_features = scaler.transform(
        features.reshape(1, -1)
    )

    # Get class probabilities
    probabilities = model.predict(
        scaled_features,
        verbose=0
    )[0]

    # Get predicted class
    predicted_class = int(
        np.argmax(probabilities)
    )

    # Get confidence
    confidence = float(
        probabilities[predicted_class]
    )

    # Convert class number to gesture label
    gesture = label_mapping[str(predicted_class)]

    return gesture, confidence, probabilities


# ==========================================================
# Draw Hand Landmarks
# ==========================================================

def draw_hand_landmarks(image, hand_landmarks):

    height, width, _ = image.shape

    points = []

    # Draw landmark points
    for landmark in hand_landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

        cv2.circle(
            image,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    # MediaPipe hand connections
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17)
    ]

    # Draw connections
    for start, end in connections:

        cv2.line(
            image,
            points[start],
            points[end],
            (255, 255, 255),
            2
        )

    return image

# ==========================================================
# Draw Bounding Box
# ==========================================================

def draw_bounding_box(image, hand_landmarks):

    height, width, _ = image.shape

    x_coordinates = [
        int(landmark.x * width)
        for landmark in hand_landmarks
    ]

    y_coordinates = [
        int(landmark.y * height)
        for landmark in hand_landmarks
    ]

    x_min = max(min(x_coordinates) - 20, 0)
    y_min = max(min(y_coordinates) - 20, 0)

    x_max = min(max(x_coordinates) + 20, width)
    y_max = min(max(y_coordinates) + 20, height)

    cv2.rectangle(
        image,
        (x_min, y_min),
        (x_max, y_max),
        (255, 0, 0),
        2
    )

    return image



# ==========================================================
# Webcam Section
# ==========================================================

st.subheader("Live camera")
st.caption("Press START, show one gesture, then lower your hand before the next.")

# TURN credentials (needed on Streamlit Cloud) are read from app secrets.
# streamlit-webrtc picks them up from these environment variables.
for name in ("CLOUDFLARE_TURN_KEY_ID", "CLOUDFLARE_TURN_KEY_API_TOKEN"):
    try:
        os.environ.setdefault(name, st.secrets[name])
    except (KeyError, FileNotFoundError):
        pass

webrtc_ctx = webrtc_streamer(
    key="presentation-camera",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True,
)

if webrtc_ctx.video_processor:
    webrtc_ctx.video_processor.code = pairing_code

chips = [
    ("Camera live" if webrtc_ctx.state.playing else "Camera off",
     webrtc_ctx.state.playing),
    ("Gesture model loaded", True),
    ("Laptop code entered" if pairing_code else "Laptop code needed",
     bool(pairing_code)),
]
status_bar.html('<div class="chips">' + "".join(
    f'<span class="chip{" on" if ok else ""}">{text}</span>'
    for text, ok in chips) + "</div>")

st.subheader("Your three gestures")
st.html("""
<div class="grid">
<div class="card"><i>🖐️</i><b>Next slide</b>Open palm, all five fingers out</div>
<div class="card"><i>✌️</i><b>Previous slide</b>Index and middle fingers in a V</div>
<div class="card"><i>👆</i><b>Pause or resume</b>Thumb and index finger extended</div>
</div>
""")

