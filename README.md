# Gesture-Controlled VLC Player: A Vision-Based Human-Computer Interface

A real-time, contactless media control system that lets you control VLC Media Player using hand gestures captured through a standard webcam — no specialized hardware required.

---

## Overview

This project combines computer vision and machine learning to detect and classify hand gestures, mapping them to VLC Media Player commands such as play, pause, volume control, forward, and backward. Built entirely on open-source tools, it runs in real-time with minimal latency.

**Authors:** Gondrala Saicharan 


---

## Features

- Real-time hand gesture detection via webcam
- Contactless control of VLC Media Player (play, pause, volume up/down, forward, backward)
- MediaPipe-based 21-point hand landmark tracking
- Multiple ML models: CNN (spatial gestures), RNN (dynamic gestures), ANN (static/simple gestures)
- Works under moderate lighting and background variation
- No depth sensors or specialized hardware needed
- Cross-platform: Windows and Linux

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.7+ |
| Computer Vision | OpenCV |
| Hand Tracking | MediaPipe Hands API |
| ML Models | TensorFlow / Keras (CNN, RNN, ANN) |
| Automation | PyAutoGUI |
| Media Player | VLC Media Player |
| IDE | VS Code / PyCharm / Jupyter Notebook |

---

## System Requirements

### Hardware

| Component | Minimum | Recommended |
|---|---|---|
| Processor | Intel Core i3 (or AMD equivalent) | Intel Core i5 or higher |
| RAM | 4 GB | 8 GB or more |
| Storage | 500 MB free | 1 GB free |
| Webcam | 720p HD USB (built-in or external) | 1080p HD with autofocus |

### Software

- OS: Windows 10 or later / Linux Ubuntu 20.04 or later
- Python 3.7 or higher
- VLC Media Player (latest version with hotkey mapping support)

---

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/gesture-vlc-player.git
cd gesture-vlc-player

# Install dependencies
pip install opencv-python mediapipe pyautogui numpy tensorflow keras
```

Make sure VLC Media Player is installed and hotkey mapping is enabled.

---

## Usage

```bash
python main.py
```

1. Ensure your webcam is connected and unobstructed.
2. Open VLC Media Player with a media file.
3. Run the script — your webcam feed will appear.
4. Perform hand gestures in front of the camera to control playback.

---

## How It Works

1. **Frame Capture** — OpenCV captures live video frames from the webcam.
2. **Preprocessing** — Grayscale conversion, thresholding, contour detection isolate the hand region.
3. **Landmark Detection** — MediaPipe Hands detects 21 key landmarks per hand in real-time.
4. **Gesture Classification** — CNN/RNN/ANN models classify the gesture from landmark coordinates.
5. **Command Execution** — PyAutoGUI maps the classified gesture to a VLC hotkey action.

---

## Gesture-to-Command Mapping

| Gesture | VLC Command |
|---|---|
| Open palm | Play / Pause |
| Swipe right | Forward |
| Swipe left | Backward |
| Thumb up | Volume Up |
| Thumb down | Volume Down |

*(Exact mappings may vary based on trained model configuration)*

---

## Model Details

- **CNN** — Extracts spatial features from gesture images for static gesture classification.
- **RNN** — Captures temporal patterns for dynamic/motion gestures.
- **ANN** — Lightweight model for simpler static gestures.

---

## Project Structure

```
gesture-vlc-player/
├── main.py                # Entry point
├── gesture_recognition/   # ML model definitions and inference
├── hand_tracking/         # MediaPipe integration
├── vlc_controller/        # PyAutoGUI VLC command mapping
├── models/                # Trained model weights
├── data/                  # Training dataset
└── requirements.txt
```

---
