"""Small always-on-top window shown while a PowerPoint slide show is running."""
import io
import signal
import socket
import time
import tkinter as tk

import win32con
import win32gui
from PIL import Image, ImageTk

from relay import PREVIEW_ADDRESS, PREVIEW_WIDTH as WIDTH


def run(find_slideshow, state):
    """state is a dict whose "text" entry is updated by the MQTT thread."""
    root = tk.Tk()
    root.title("Gesture Preview")  # must not contain "slide show"
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.0)  # invisible until a slide show starts
    root.configure(bg="#071C1E")
    root.geometry(f"+{root.winfo_screenwidth() - WIDTH - 20}+20")

    picture = tk.Label(root, bg="#071C1E", fg="#B9D3CB", width=66, height=18,
                       text="Waiting for camera...")
    picture.pack()
    caption = tk.Label(root, bg="#071C1E", fg="#D9B871",
                       font=("Segoe UI", 15, "bold"), wraplength=WIDTH)
    caption.pack(fill="x", pady=4)

    # Never take keyboard focus away from the slide show
    root.update_idletasks()
    hwnd = win32gui.GetParent(root.winfo_id()) or root.winfo_id()
    style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
    win32gui.SetWindowLong(
        hwnd, win32con.GWL_EXSTYLE,
        style | win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW)

    # Drag with the mouse to move it
    drag = {}

    def start_drag(event):
        drag["x"] = event.x_root - root.winfo_x()
        drag["y"] = event.y_root - root.winfo_y()

    def move(event):
        root.geometry(f"+{event.x_root - drag['x']}+{event.y_root - drag['y']}")

    root.bind_all("<Button-1>", start_drag)
    root.bind_all("<B1-Motion>", move)

    # Camera frames from app.py (only arrive when it runs on this laptop)
    preview = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    preview.bind(PREVIEW_ADDRESS)
    preview.setblocking(False)
    last_frame = 0.0

    def update_picture():
        nonlocal last_frame
        data = None
        while True:  # keep only the newest frame
            try:
                data = preview.recv(65535)
            except OSError:
                break
        if data:
            image = ImageTk.PhotoImage(Image.open(io.BytesIO(data)))
            picture.configure(image=image, width=image.width(),
                              height=image.height())
            picture.image = image
            last_frame = time.time()
        elif last_frame and time.time() - last_frame > 2:
            picture.configure(image="", width=66, height=18,
                              text="Camera stopped")
            picture.image = None
            last_frame = 0.0
        caption.configure(text=state["text"])
        root.after(60, update_picture)

    def watch_slideshow():
        if find_slideshow():
            root.attributes("-alpha", 0.95)
            win32gui.SetWindowPos(
                hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                win32con.SWP_NOMOVE | win32con.SWP_NOSIZE
                | win32con.SWP_NOACTIVATE)
        else:
            root.attributes("-alpha", 0.0)
        root.after(700, watch_slideshow)

    signal.signal(signal.SIGINT, lambda *_: root.destroy())  # Ctrl+C
    update_picture()
    watch_slideshow()
    root.mainloop()
    preview.close()
