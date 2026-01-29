# Watching Eyes

Small Python app that shows a pair of eyes which follow a detected face from your webcam.

Prerequisites
- Python 3.8+
- Camera permissions granted for your OS

Install

```bash
python -m pip install -r requirements.txt
```

Run

```bash
python watching_eyes.py
```

Using a virtual environment (recommended)

- Create and activate a venv, install dependencies, then run:

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python watching_eyes.py

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python watching_eyes.py
```

Notes
- On first run macOS will ask for camera access — allow it. If you previously denied access, reset with `tccutil reset Camera` and retry.
- Adjust eye geometry inside `watching_eyes.py` if you want different sizes or spacing.
