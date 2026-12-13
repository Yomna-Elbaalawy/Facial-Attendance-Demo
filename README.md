# Local Face-Recognition Attendance Prototype

A small Flask application that captures a camera frame in the browser, detects a face, and can record a recognized label with a timestamp in a local SQLite database. The source release contains no attendance records, face photographs, face embeddings, or trained identity models.

## Current status

This is a local prototype, not a ready-to-deploy attendance product. Recognition is unavailable until you provide compatible model artifacts locally. The model-training pipeline is not included.

The application binds to `127.0.0.1` by default. It has no user authentication or liveness detection. Its request throttle is in-process and is not a production security control. Do not expose it to a public network or use its output for consequential decisions without consent, security controls, representative evaluation, and human review.

## Features

- Browser camera capture after the user selects **Start camera**.
- JPEG/PNG request validation, payload size limits, and maximum image dimensions.
- Face detection with OpenCV's bundled Haar cascade.
- Face embedding inference with FaceNet and classification with a locally supplied classifier.
- A configurable confidence threshold; lower-confidence predictions are returned as unknown.
- Local attendance records containing a recognized label and timestamp.
- A short duplicate-scan cooldown to avoid recording the same label repeatedly.
- A lightweight per-client request interval for the single-process local demo.
- Camera frames are processed in memory and are not saved as image files by the application.

## Requirements

- Python 3.10 or 3.11.
- A browser with camera access. Browsers generally allow camera access on `localhost` or over HTTPS.
- Python packages in `requirements.txt`.

## Install and run

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install packages and start the local application:

```bash
python -m pip install -r requirements.txt
python main.py
```

Open `http://127.0.0.1:5002` and grant camera permission when prompted. Without local model artifacts, the page loads but recognition requests return an explanatory `503` response.

## Local model artifacts

Model files are intentionally excluded from this repository. To enable recognition, place trusted artifacts in `private_models/`, or set `RECOGNITION_MODEL_DIR` to a private local directory containing:

```text
facenet_finetuned.weights.h5
svc_model.pkl
class_names.json
```

`class_names.json` must be a JSON list ordered by the integer class IDs used by the classifier. The classifier must expose `predict_proba()` and integer `classes_` values that correspond to that list. Set `FACE_MATCH_THRESHOLD` to a value from `0` to `1`; the default is `0.85`.

Only load `svc_model.pkl` files created by a trusted training process. Python pickle files can execute code when loaded. This repository does not contain the training images, training script, class labels, embeddings, or trained model files. Use data only with the subjects' informed consent and keep model artifacts outside public source control.

## Data handling

On first run, Flask creates `instance/attendance.db`. It stores recognized labels and timestamps. The application does not store camera frames or profile photographs. Delete the local database when it is no longer needed. Do not commit the database, local model directory, images, or embeddings.

## Project layout

```text
Facial-Attendance-Demo/
├── extensions.py
├── main.py
├── ml_models/
│   ├── __init__.py
│   └── recognition_service.py
├── models/
│   ├── __init__.py
│   └── attendance.py
├── routes/
│   ├── __init__.py
│   └── attendance_routes.py
├── static/
│   └── index.html
├── requirements.txt
└── .gitignore
```

## Validation

Run a syntax check with:

```bash
python -m compileall -q .
```

The recognition path also requires local model artifacts and should be evaluated on consented test data before use.
