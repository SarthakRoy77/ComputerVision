# Face Tracking & Recognition App

A simple Python + OpenCV + Machine Learning app that:
1. Starts with a **training phase**: asks for a person's name, asks for permission to take photos, captures 25 face photos via webcam, and trains an **LBPH (Local Binary Patterns Histograms)** ML face recognizer.
2. Tracks **all faces** in the live camera feed and draws bounding boxes around them.
3. Displays the **registered person's name** (in green) with a match percentage, or **Unknown Person** (in red) if the face is not registered.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

## Controls
- **Training Phase:** Press `SPACE` to allow/start taking photos, or `Q` to cancel.
- **Live Recognition:** Press `R` to register a new person and retrain, or `Q` to quit.

## Folder Structure
- `app.py` — Main application
- `requirements.txt` — Python dependencies
- `dataset/<name>/` — Auto-created folder storing captured face photos
- `model/` — Auto-created folder storing `trainer.yml` and `labels.json`
