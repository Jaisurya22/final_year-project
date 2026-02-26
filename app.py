"""
Railway Track Intrusion Detection + Blynk + Email Alert
--------------------------------------------------------
Detect Person, Animals, Vehicles on railway track.
If detected:
    - Draw bounding boxes
    - Save image
    - Send email alert
    - Update Blynk Cloud
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os
import time
import yagmail
import requests
from datetime import datetime

# ================= CONFIGURATION =================

MODEL_PATH = "yolov8s.pt"
WEBCAM_INDEX = 0
CONFIDENCE_THRESHOLD = 0.4
CAPTURE_DIR = "railway_detected"
ALERT_COOLDOWN = 20  # seconds

# ================= EMAIL CONFIG =================
SENDER_EMAIL = "bloghosting34@gmail.com"
APP_PASSWORD = "fcmipzqwssucvdtv"
RECEIVER_EMAIL = "mayugamdoc@gmail.com"

# ================= BLYNK CONFIG =================
BLYNK_TOKEN = "HDXN7xYFFycHgcCkb-pqKq_5o33WkL2r"

# V0 -> String
# V1 -> Integer (1 or 0)
BLYNK_STRING_URL = f"https://blynk.cloud/external/api/update?token={BLYNK_TOKEN}&V6="
BLYNK_INT_URL = f"https://blynk.cloud/external/api/update?token={BLYNK_TOKEN}&V8="

# ================= DETECTION CLASSES =================

ANIMAL_CLASSES = [
    "dog", "cat", "cow", "horse", "sheep",
    "elephant", "bear", "zebra", "giraffe"
]

VEHICLE_CLASSES = [
    "car", "bus", "truck", "train"
]

# ======================================================


# ================= EMAIL SETUP =================
yag = yagmail.SMTP(SENDER_EMAIL, APP_PASSWORD)

def send_email(image_path):
    try:
        yag.send(
            to=RECEIVER_EMAIL,
            subject="🚨 Railway Track Intrusion Detected",
            contents="Warning! Object detected on railway track.",
            attachments=image_path
        )
        print("📧 Email sent")
    except Exception as e:
        print("Email error:", e)


# ================= BLYNK UPDATE =================
def update_blynk(detected_classes):
    try:
        if detected_classes:
            class_string = ", ".join(set(detected_classes))
            requests.get(BLYNK_STRING_URL + class_string)
            requests.get(BLYNK_INT_URL + "1")
            print("📡 Blynk Updated → Detection")
        else:
            requests.get(BLYNK_INT_URL + "0")
            print("📡 Blynk Updated → No Detection")
    except Exception as e:
        print("Blynk error:", e)


# ================= UTILITY =================
def draw_label(img, text, x1, y1, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, y1 - h - 6), (x1 + w + 6, y1), color, -1)
    cv2.putText(img, text, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


# ================= LOAD MODEL =================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model not found!")

model = YOLO(MODEL_PATH)
print("✅ YOLO Model Loaded")

names = model.model.names

person_ids = [i for i, n in names.items() if "person" in n.lower()]
animal_ids = [i for i, n in names.items()
              if any(a in n.lower() for a in ANIMAL_CLASSES)]
vehicle_ids = [i for i, n in names.items()
               if any(v in n.lower() for v in VEHICLE_CLASSES)]

if not os.path.exists(CAPTURE_DIR):
    os.makedirs(CAPTURE_DIR)

# ================= START CAMERA =================
cap = cv2.VideoCapture(WEBCAM_INDEX)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

print("🎥 Monitoring Railway Track... Press Q to exit.")

last_alert_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=CONFIDENCE_THRESHOLD)[0]

    detected = False
    detected_classes = []

    if results.boxes is not None:

        boxes = results.boxes.xyxy.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()

        for box, cid, conf in zip(boxes, class_ids, confs):

            x1, y1, x2, y2 = map(int, box)

            if cid in person_ids:
                label = f"Person {conf:.2f}"
                color = (0, 255, 0)
                detected_classes.append("Person")
                detected = True

            elif cid in animal_ids:
                label = f"Animal {conf:.2f}"
                color = (255, 0, 0)
                detected_classes.append("Animal")
                detected = True

            elif cid in vehicle_ids:
                label = f"Vehicle {conf:.2f}"
                color = (0, 165, 255)
                detected_classes.append("Vehicle")
                detected = True
            else:
                continue

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            draw_label(frame, label, x1, y1, color)

    # ================= ALERT + BLYNK =================
    update_blynk(detected_classes)

    if detected and (time.time() - last_alert_time > ALERT_COOLDOWN):
        last_alert_time = time.time()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(CAPTURE_DIR, f"intrusion_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        print("📁 Image Saved")

        send_email(filename)

    # ==================================================

    cv2.imshow("Railway Intrusion Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ System Stopped")