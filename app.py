from flask import Flask, render_template, request, redirect, url_for
import os
from ultralytics import YOLO
import cv2

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
DETECTED_FOLDER = "static/detected"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DETECTED_FOLDER, exist_ok=True)

model = YOLO("best.pt")

# Global state
last_uploaded = None
last_detected = None

detection_counts = {
    "crocodile crack": 0,
    "lateral crack": 0,
    "longitudinal crack": 0,
    "pothole": 0
}

accuracy = 0


@app.route("/")
def home():
    return render_template("home.html",
                           uploaded=last_uploaded,
                           detected=last_detected,
                           counts=detection_counts,
                           accuracy=accuracy)


@app.route("/upload", methods=["POST"])
def upload():
    global detection_counts, accuracy, last_uploaded, last_detected

    file = request.files["image"]

    if file:
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        last_uploaded = file.filename

        results = model(filepath)[0]

        # Reset counts
        for key in detection_counts:
            detection_counts[key] = 0

        # Count detections
        for box in results.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label in detection_counts:
                detection_counts[label] += 1

        # Accuracy
        if len(results.boxes) > 0:
            accuracy = round(results.boxes.conf.mean().item() * 100, 2)
        else:
            accuracy = 0

        # Save detected image
        img = results.plot()
        detected_path = os.path.join(DETECTED_FOLDER, file.filename)
        cv2.imwrite(detected_path, img)
        last_detected = file.filename

    return redirect(url_for("home"))


@app.route("/images")
def images():
    imgs = os.listdir(UPLOAD_FOLDER)
    return render_template("images.html", images=imgs)


@app.route("/detected")
def detected():
    imgs = os.listdir(DETECTED_FOLDER)
    return render_template("detected.html", images=imgs)


if __name__ == "__main__":
    app.run(debug=True)