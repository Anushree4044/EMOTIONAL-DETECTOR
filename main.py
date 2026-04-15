from flask import Flask, render_template, request, redirect
from tensorflow.keras.models import load_model 
from tensorflow.keras.preprocessing.image import img_to_array
import cv2
import numpy as np
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

# Load Haar cascade and emotion classifier
face_classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
classifier = load_model("model.h5")  # Ensure this file exists in the same directory

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def detect_emotion(image_path):
    frame = cv2.imread(image_path)

    if frame is None:
        return None, "Error: Image not found or unable to load.", None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    detected_emotion = "No Face Detected"

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

        if np.sum([roi_gray]) != 0:
            roi = roi_gray.astype("float") / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            prediction = classifier.predict(roi)[0]
            detected_emotion = emotion_labels[prediction.argmax()]
            label_position = (x, y - 10)
            cv2.putText(frame, detected_emotion, label_position, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    output_path = os.path.join(app.config["UPLOAD_FOLDER"], "output.jpg")
    cv2.imwrite(output_path, frame)

    return output_path, "Emotion Detected Successfully!", detected_emotion


@app.route("/", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)

        file = request.files["file"]

        if file.filename == "":
            return redirect(request.url)

        if file:
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], "uploaded.jpg")
            file.save(file_path)

            processed_image, message, detected_emotion = detect_emotion(file_path)
            return render_template("index.html", uploaded_image=processed_image, message=message, emotion=detected_emotion)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
