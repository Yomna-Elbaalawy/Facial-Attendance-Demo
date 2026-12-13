"""Local face-recognition adapter.

Biometric model files are intentionally not shipped with this source release.
Only load model artifacts from a trusted local training process.
"""

import json
import os
import pickle
import threading
from pathlib import Path

import cv2 as cv
import numpy as np


class ModelNotConfiguredError(RuntimeError):
    """Raised when required local recognition artifacts are unavailable."""


_MODEL_LOCK = threading.Lock()
_MODELS_LOADED = False
_FACENET_MODEL = None
_CLASSIFIER = None
_CLASS_NAMES = None
_FACE_DETECTOR = None


def _model_directory():
    configured = os.environ.get("RECOGNITION_MODEL_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / "private_models"


def load_recognition_models():
    """Load trusted local assets once; no biometric assets are included in Git."""
    global _MODELS_LOADED, _FACENET_MODEL, _CLASSIFIER, _CLASS_NAMES, _FACE_DETECTOR

    if _MODELS_LOADED:
        return

    with _MODEL_LOCK:
        if _MODELS_LOADED:
            return

        model_dir = _model_directory()
        weights_path = model_dir / "facenet_finetuned.weights.h5"
        classifier_path = model_dir / "svc_model.pkl"
        labels_path = model_dir / "class_names.json"
        missing = [path.name for path in (weights_path, classifier_path, labels_path) if not path.is_file()]
        if missing:
            raise ModelNotConfiguredError(
                "Local recognition model files are missing: " + ", ".join(missing)
            )

        try:
            # Pickle may execute code during loading; only use an artifact you trust.
            with classifier_path.open("rb") as model_file:
                classifier = pickle.load(model_file)

            with labels_path.open("r", encoding="utf-8") as labels_file:
                class_names = json.load(labels_file)

            if not isinstance(class_names, list) or not class_names or not all(
                isinstance(label, str) and 0 < len(label.strip()) <= 100 for label in class_names
            ):
                raise ValueError("class_names.json must contain a non-empty list of labels up to 100 characters")
            if not hasattr(classifier, "predict_proba") or not hasattr(classifier, "classes_"):
                raise ValueError("The local classifier must support predict_proba and expose classes_")

            from keras_facenet import FaceNet

            facenet_model = FaceNet().model
            facenet_model.load_weights(str(weights_path))

            cascade_path = Path(cv.data.haarcascades) / "haarcascade_frontalface_default.xml"
            face_detector = cv.CascadeClassifier(str(cascade_path))
            if face_detector.empty():
                raise ValueError("OpenCV's frontal-face cascade could not be loaded")

        except Exception as error:
            raise ModelNotConfiguredError(
                "Local recognition models could not be loaded. Check their format and compatibility."
            ) from error

        _FACENET_MODEL = facenet_model
        _CLASSIFIER = classifier
        _CLASS_NAMES = class_names
        _FACE_DETECTOR = face_detector
        _MODELS_LOADED = True


def recognize_face_from_image(image_bgr):
    """Return a label, ``Unknown``, or ``NO_FACE_DETECTED`` for one BGR frame."""
    load_recognition_models()

    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")

    image_rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
    image_gray = cv.cvtColor(image_bgr, cv.COLOR_BGR2GRAY)
    faces = _FACE_DETECTOR.detectMultiScale(
        image_gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40),
    )
    if len(faces) == 0:
        return "NO_FACE_DETECTED"

    # Process the largest detected face to avoid arbitrary first-face selection.
    x, y, width, height = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    face = image_rgb[y:y + height, x:x + width]
    if face.size == 0:
        return "Unknown"

    face = cv.resize(face, (160, 160), interpolation=cv.INTER_AREA)
    face = (face.astype(np.float32) / 127.5) - 1.0
    features = _FACENET_MODEL.predict(np.expand_dims(face, axis=0), verbose=0)

    probabilities = np.asarray(_CLASSIFIER.predict_proba(features))[0]
    classes = np.asarray(_CLASSIFIER.classes_)
    if probabilities.size == 0 or len(probabilities) != len(classes):
        return "Unknown"

    best_position = int(np.argmax(probabilities))
    try:
        threshold = float(os.environ.get("FACE_MATCH_THRESHOLD", "0.85"))
    except ValueError:
        threshold = 0.85
    if not 0.0 <= threshold <= 1.0:
        threshold = 0.85
    if float(probabilities[best_position]) < threshold:
        return "Unknown"

    try:
        class_index = int(classes[best_position])
    except (TypeError, ValueError):
        return "Unknown"

    if class_index < 0 or class_index >= len(_CLASS_NAMES):
        return "Unknown"
    return _CLASS_NAMES[class_index]
