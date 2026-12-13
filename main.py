import os
import secrets
from pathlib import Path

from flask import Flask, jsonify, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from extensions import db
from models.attendance import Attendance  # Register the model before create_all.
from routes.attendance_routes import attendance_bp

BASE_DIR = Path(__file__).resolve().parent


def create_app():
    app = Flask(
        __name__,
        static_folder=str(BASE_DIR / "static"),
        instance_relative_config=True,
    )
    app.config.update(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
        SQLALCHEMY_DATABASE_URI=os.environ.get(
            "DATABASE_URL",
            f"sqlite:///{Path(app.instance_path) / 'attendance.db'}",
        ),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        MAX_CONTENT_LENGTH=4 * 1024 * 1024,
    )

    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    db.init_app(app)

    with app.app_context():
        db.create_all()

    app.register_blueprint(attendance_bp)

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(_error):
        return jsonify({"error": "Image request is too large."}), 413

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5002"))
    app.run(host="127.0.0.1", port=port, debug=False)
