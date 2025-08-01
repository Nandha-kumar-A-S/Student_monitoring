import cv2
from ultralytics import YOLO
import mediapipe as mp
from behavior_utils import detect_behavior

model = YOLO("yolov8n.pt")  # Use this to detect mobile phones
cap = cv2.VideoCapture(0)

def gen_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break

        behavior = detect_behavior(frame)
        results = model(frame)[0]

        phone_detected = any('cell phone' in model.names[int(cls)] for cls in results.boxes.cls)

        label = "Normal"
        if behavior == "sleeping":
            label = "Sleeping"
        elif behavior == "distracted":
            label = "Distracted"
        elif phone_detected:
            label = "Using Phone"

        cv2.putText(frame, f"Behavior: {label}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
