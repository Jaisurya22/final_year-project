"""
Railway Track Intrusion Detection
Press SPACE to capture and predict
Press Q to quit
"""

import cv2
from ultralytics import YOLO
import os
import yagmail
import requests
from datetime import datetime

# ================= CONFIG =================

MODEL_PATH = "yolov8s.pt"
CONFIDENCE_THRESHOLD = 0.4
CAPTURE_DIR = "railway_detected"

# Email
SENDER_EMAIL = "bloghosting34@gmail.com"
APP_PASSWORD = "fcmipzqwssucvdtv"
RECEIVER_EMAIL = "jaisuriyajai99@gmail.com"

# Blynk
BLYNK_TOKEN = "HDXN7xYFFycHgcCkb-pqKq_5o33WkL2r"

BLYNK_STRING_URL = f"https://blynk.cloud/external/api/update?token={BLYNK_TOKEN}&V6="
BLYNK_INT_URL = f"https://blynk.cloud/external/api/update?token={BLYNK_TOKEN}&V8="
BLYNK_GPS_URL = f"https://blynk.cloud/external/api/get?token={BLYNK_TOKEN}&V3"

ANIMAL_CLASSES = ["dog","cat","cow","horse","sheep","elephant"]
VEHICLE_CLASSES = ["car","bus","truck","train"]

# ==========================================

yag = yagmail.SMTP(SENDER_EMAIL, APP_PASSWORD)

def fetch_location_link():
    """Fetch full Google Maps link from V3"""
    try:
        response = requests.get(BLYNK_GPS_URL)
        maps_link = response.text.strip()

        if maps_link:
            # Ensure https is added if missing
            if not maps_link.startswith("http"):
                maps_link = "https://" + maps_link
            return maps_link
        else:
            return None

    except Exception as e:
        print("GPS Fetch Error:", e)
        return None


def send_email(image_path, detected_objects):
    try:
        maps_link = fetch_location_link()

        if maps_link:
            location_text = f"""
🌍 Location Link:
{maps_link}
"""
        else:
            location_text = "📍 Location Not Available"

        yag.send(
            to=RECEIVER_EMAIL,
            subject="🚨 Railway Track Intrusion Detected",
            contents=f"""
🚨 Intrusion Alert 🚨

Detected Object(s): {detected_objects}

{location_text}

Time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
""",
            attachments=image_path
        )

        print("📧 Email Sent with Maps Link")

    except Exception as e:
        print("Email Error:", e)


def update_blynk(detected_classes):
    try:
        if detected_classes:
            unique_classes = list(set(detected_classes))
            class_string = ", ".join(unique_classes)

            requests.get(BLYNK_STRING_URL + class_string)
            requests.get(BLYNK_INT_URL + "1")
        else:
            requests.get(BLYNK_INT_URL + "0")

    except Exception as e:
        print("Blynk Error:", e)


def draw_label(img, text, x1, y1, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, y1 - h - 6), (x1 + w + 6, y1), color, -1)
    cv2.putText(img, text, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255,255,255), 1, cv2.LINE_AA)


# ================= MAIN =================

model = YOLO(MODEL_PATH)
print("✅ YOLO Model Loaded")

names = model.model.names

person_ids = [i for i,n in names.items() if "person" in n.lower()]
animal_ids = [i for i,n in names.items()
              if any(a in n.lower() for a in ANIMAL_CLASSES)]
vehicle_ids = [i for i,n in names.items()
               if any(v in n.lower() for v in VEHICLE_CLASSES)]

if not os.path.exists(CAPTURE_DIR):
    os.makedirs(CAPTURE_DIR)

cap = cv2.VideoCapture(0)
print("🎥 Press SPACE to Capture | Q to Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Railway Monitoring", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == 32:
        print("📸 Capturing Frame...")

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
                    color = (0,255,0)
                elif cid in animal_ids:
                    color = (255,0,0)
                elif cid in vehicle_ids:
                    color = (0,165,255)
                else:
                    continue

                label = f"{names[cid]} {conf:.2f}"
                detected_classes.append(names[cid])
                detected = True

                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                draw_label(frame,label,x1,y1,color)

        update_blynk(detected_classes)

        if detected:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(CAPTURE_DIR, f"intrusion_{timestamp}.jpg")
            cv2.imwrite(filename, frame)

            detected_string = ", ".join(set(detected_classes))
            send_email(filename, detected_string)
        else:
            print("✅ No Object Detected")

        cv2.imshow("Prediction Result", frame)
        cv2.waitKey(2000)

cap.release()
cv2.destroyAllWindows()
print("✅ System Closed")