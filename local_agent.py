"""
Run this on the Windows laptop that shows the presentation:

    python local_agent.py

It prints a pairing code. Type that code into the web app's sidebar.
"""
import secrets
import subprocess
import sys
import time
from pathlib import Path

import pyautogui
import pygetwindow as gw
import win32api
import win32con
import win32gui
import win32process

import floating_window
from relay import MQTT_HOST, MQTT_PORT, clean_code, new_client, topic

# gesture label -> (command name, key, spoken message)
COMMANDS = {
    "h": ("START / RESUME", "s", "Pause or resume executed"),
    "b": ("NEXT SLIDE", "right", "Next slide executed"),
    "c": ("PREVIOUS SLIDE", "left", "Previous slide executed"),
}
CODE_FILE = Path(__file__).parent / ".pairing_code"


def get_code():
    """Reuse the saved code so it only has to be typed once."""
    if CODE_FILE.exists():
        code = clean_code(CODE_FILE.read_text())
        if code:
            return code
    code = secrets.token_hex(6).upper()
    CODE_FILE.write_text(code)
    return code


def speak(message):
    subprocess.Popen(
        [
            "powershell", "-NoProfile", "-Command",
            "Add-Type -AssemblyName System.Speech; "
            "(New-Object System.Speech.Synthesis.SpeechSynthesizer)"
            f".Speak('{message}')",
        ],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def bring_window_to_foreground(hwnd):
    try:
        current = win32api.GetCurrentThreadId()
        foreground = win32process.GetWindowThreadProcessId(
            win32gui.GetForegroundWindow())[0]
        target = win32process.GetWindowThreadProcessId(hwnd)[0]
        attached = []
        try:
            for thread in {foreground, target}:
                if thread and thread != current:
                    win32process.AttachThreadInput(current, thread, True)
                    attached.append(thread)
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.BringWindowToTop(hwnd)
            win32gui.SetForegroundWindow(hwnd)
        finally:
            for thread in attached:
                win32process.AttachThreadInput(current, thread, False)
        return True
    except Exception as e:
        print("Foreground error:", e)
        return False


def find_powerpoint_slideshow():
    for window in gw.getAllWindows():
        title = (window.title or "").lower()
        if ("slide show" in title or "slideshow" in title) and window.visible:
            return window
    return None


def execute(gesture):
    name, key, message = COMMANDS[gesture]
    window = find_powerpoint_slideshow()
    if window is None:
        return "NO SLIDESHOW FOUND"
    if not bring_window_to_foreground(window._hWnd):
        return "COULD NOT FOCUS SLIDESHOW"
    time.sleep(0.3)
    pyautogui.press(key)
    speak(message)
    return f"EXECUTED {name}"


def main():
    code = get_code()
    state = {"text": "Ready"}  # shown in the floating window

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            print("Connection refused:", reason_code)
            return
        client.subscribe(topic(code, "cmd"))
        client.subscribe(topic(code, "state"))
        print(f"Connected.\n\n    PAIRING CODE:  {code}\n\n"
              "Enter it in the web app, then start your slideshow (F5).")

    def on_message(client, userdata, msg):
        if msg.topic == topic(code, "state"):
            state["text"] = msg.payload.decode(errors="ignore")[:80]
            return
        gesture = msg.payload.decode(errors="ignore")
        # Only the three known gestures are accepted
        if msg.retain or gesture not in COMMANDS:
            return
        result = execute(gesture)
        print(result)
        client.publish(topic(code, "ack"), result)

    client = new_client()
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
    except OSError as e:
        sys.exit(f"Could not reach {MQTT_HOST}:{MQTT_PORT} ({e})")

    client.loop_start()
    try:
        floating_window.run(find_powerpoint_slideshow, state)
    finally:
        client.loop_stop()
        print("Stopped.")


if __name__ == "__main__":
    main()
