import gradio as gr
import cv2
import numpy as np


print("OpenCV Version:", cv2.__version__)
print("OpenCV File:", cv2.__file__)
print("Cascade:", hasattr(cv2, "CascadeClassifier"))
print(dir(cv2)[:20])
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("mask_model.h5")

# Load OpenCV's built-in Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def detect_mask(image):
    if image is None:
        return None
        
    # Convert RGB (Gradio format) to BGR (OpenCV format)
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))
        face = face / 255.0
        face = np.reshape(face, (1, 100, 100, 3))

        # Predict
        prediction = model.predict(face, verbose=0)
        label = np.argmax(prediction)

        if label == 0:
            text = "Mask"
            color = (0, 255, 0) # Green
        else:
            text = "No Mask"
            color = (0, 0, 255) # Red

        # Draw bounding box and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            text,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    # Convert back to RGB for Gradio
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# Define Gradio Interface with Webcam and Upload support
demo = gr.Interface(
    fn=detect_mask,
    inputs=gr.Image(sources=["webcam", "upload"], type="numpy", label="Upload Image or Use Webcam"),
    outputs=gr.Image(type="numpy", label="Detection Result"),
    title="😷 Face Mask Detection Dashboard",
    description="This application detects whether a person is wearing a face mask or not. You can upload an image or use your webcam directly from your browser.",
    theme="soft"
)

import os

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )