"""Settings shared by the web app and the laptop agent."""
import os
import re
import uuid

import paho.mqtt.client as mqtt

# Free public MQTT broker (no account needed). Override with env variables.
MQTT_HOST = os.getenv("MQTT_HOST", "broker.hivemq.com")
MQTT_PORT = int(os.getenv("MQTT_PORT", "8883"))
MQTT_TLS = os.getenv("MQTT_TLS", "1") == "1"


# Camera preview for the floating window. Stays on this computer.
PREVIEW_ADDRESS = ("127.0.0.1", 50555)
PREVIEW_WIDTH = 480  # floating window width in pixels; keep it 640 or less


def topic(code, kind):
    return f"hand-gesture-ppt/{code}/{kind}"


def clean_code(text):
    """Return a valid pairing code, or an empty string."""
    code = (text or "").strip().upper()
    return code if re.fullmatch(r"[A-Z0-9]{8,32}", code) else ""


def new_client():
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"gesture-{uuid.uuid4().hex[:12]}",
    )
    if MQTT_TLS:
        client.tls_set()
    return client
