# Hand Gesture Presentation Controller

Control a PowerPoint presentation using hand gestures through a browser-based camera interface.

## How it works

1. The Streamlit app captures webcam video in the browser.
2. MediaPipe extracts hand landmarks.
3. A trained ANN classifies the gesture.
4. The app sends the selected command through MQTT.
5. A lightweight Windows agent running on the presentation laptop receives the command and controls PowerPoint.

## Project structure

- `app.py` — Streamlit interface and live gesture recognition.
- `models/` — trained ANN and MediaPipe hand-landmarker models.
- `datasets/processed/` — scaler and label mapping required for inference.
- `gesture_check.py`, `relay.py` — gesture validation and MQTT communication.
- `local_agent.py`, `floating_window.py` — Windows-side PowerPoint controller.
- `requirements.txt` — cloud/web application dependencies.
- `requirements-agent.txt` — Windows laptop agent dependencies.
- `packages.txt` — Linux system packages for Streamlit Community Cloud.
- `notebooks/` — model development and data preparation notebooks.

## Deploy the web app on Streamlit Community Cloud

1. Push the contents of this project folder to a GitHub repository.
2. In Streamlit Community Cloud, create an app using that repository, branch `main`, and entrypoint `app.py`.
3. Use Python 3.11
4. Add the Cloudflare TURN credentials described in `DEPLOY.md` under the app's Streamlit Secrets.
5. Deploy and check the app logs if the build fails.

## Run the PowerPoint agent on Windows

On the laptop that will run the presentation:

```bash
pip install -r requirements-agent.txt
python local_agent.py
```

Copy the pairing code printed in the terminal into the deployed Streamlit app's sidebar. Start the camera and open the PowerPoint slideshow.

## Run locally

```bash
pip install -r requirements.txt -r requirements-agent.txt
streamlit run app.py
```

In a second terminal:

```bash
python local_agent.py
```

## Security note

Do not commit `.streamlit/secrets.toml`, `.pairing_code`, API tokens, or other credentials. Keep the pairing code private. The project uses a public MQTT broker for its demo relay, so this is intended for demonstration rather than sensitive or production use.
