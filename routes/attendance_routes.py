import base64
import binascii
import threading
import time
from datetime import datetime, timedelta

import cv2 as cv
import numpy as np
from flask import Blueprint, current_app, jsonify, request

from extensions import db
from ml_models.recognition_service import (
    ModelNotConfiguredError,
    recognize_face_from_image,
)
from models.attendance import Attendance

attendance_bp = Blueprint("attendance", __name__)

MAX_IMAGE_BYTES = 3 * 1024 * 1024
MAX_IMAGE_PIXELS = 1920 * 1080
ATTENDANCE_COOLDOWN = timedelta(seconds=30)
MIN_RECOGNITION_INTERVAL = 1.0
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = {}
SUPPORTED_DATA_URL_HEADERS = {
    "data:image/jpeg;base64",
    "data:image/png;base64",
}


def _is_rate_limited(client_key):
    now = time.monotonic()
    with _REQUEST_LOCK:
        previous = _LAST_REQUEST_AT.get(client_key)
        if previous is not None and now - previous < MIN_RECOGNITION_INTERVAL:
            return True

        _LAST_REQUEST_AT[client_key] = now
        expired = [key for key, value in _LAST_REQUEST_AT.items() if now - value > 60]
        for key in expired:
            _LAST_REQUEST_AT.pop(key, None)
        return False


def _decode_image_data_url(value):
    if not isinstance(value, str):
        raise ValueError("Image data must be a data URL")

    header, separator, encoded = value.partition(",")
    if not separator or header.lower() not in SUPPORTED_DATA_URL_HEADERS:
        raise ValueError("Only base64 JPEG and PNG images are accepted")

    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("Image data is not valid base64") from error

    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is empty or exceeds the size limit")

    image = cv.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image could not be decoded")

    height, width = image.shape[:2]
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError("Image dimensions exceed the allowed limit")
    return image


@attendance_bp.post("/recognize")
def recognize_and_log_attendance():
    if _is_rate_limited(request.remote_addr or "local"):
        return jsonify({"error": "Please wait before sending another recognition request."}), 429

    if not request.is_json:
        return jsonify({"error": "Send a JSON request."}), 415

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return jsonify({"error": "No image data was provided."}), 400

    try:
        image = _decode_image_data_url(payload["image"])
    except ValueError as error:
        current_app.logger.info("Rejected invalid image request: %s", error)
        return jsonify({"error": "Image data is invalid or unsupported."}), 400

    try:
        result = recognize_face_from_image(image)
    except ModelNotConfiguredError:
        current_app.logger.warning("Recognition request received without local model assets.")
        return jsonify({"error": "Recognition models are not configured on this machine."}), 503
    except Exception:
        current_app.logger.exception("Face recognition failed.")
        return jsonify({"error": "Face recognition failed."}), 500

    if result == "NO_FACE_DETECTED":
        return jsonify({"name": result, "message": "No face was detected."}), 200
    if result == "Unknown":
        return jsonify({"name": result, "message": "No confident match was found."}), 200
    if not isinstance(result, str) or not result.strip() or len(result) > 100:
        current_app.logger.error("Recognition service returned an invalid result.")
        return jsonify({"error": "Recognition returned an invalid result."}), 500

    now = datetime.utcnow()
    last_record = (
        Attendance.query.filter_by(name=result)
        .order_by(Attendance.timestamp.desc())
        .first()
    )
    if last_record and now - last_record.timestamp < ATTENDANCE_COOLDOWN:
        return jsonify({
            "name": result,
            "time": last_record.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "message": "Attendance was already recorded recently.",
            "duplicate": True,
        }), 200

    try:
        record = Attendance(name=result, timestamp=now)
        db.session.add(record)
        db.session.commit()
    except Exception:
        db.session.rollback()
        current_app.logger.exception("Attendance record could not be saved.")
        return jsonify({"error": "Attendance could not be recorded."}), 500

    return jsonify({
        "name": result,
        "time": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "message": "Attendance recorded.",
        "duplicate": False,
    }), 200
