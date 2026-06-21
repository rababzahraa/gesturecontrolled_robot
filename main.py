import cv2
import mediapipe as mp
import csv
import time

# --------------------------------------------------------
# CHANGE THIS for each gesture you collect:
# "forward" / "backward" / "left" / "right" / "stop"
# --------------------------------------------------------
gesture_name = "stop"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# --------------------------------------------------------
# Webcam
# --------------------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("❌ Error: Could not open webcam")
    exit()

# --------------------------------------------------------
# CSV File

f = open(f"{gesture_name}.csv", "a", newline='')
writer = csv.writer(f)

sample_count = 0

print(f"\n{'='*45}")
print(f"  Collecting gesture: {gesture_name.upper()}")
print(f"  Press Q to stop collecting.")
print(f"{'='*45}\n")
print("Starting in 2 seconds — get your hand ready...")
time.sleep(2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            landmarks = []
            for lm in handLms.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])  # 21 landmarks × 3 = 63 values

            # IMPROVEMENT: validate length before saving.
            # Protects against corrupted/partial rows in your CSV
            # which would otherwise break training later.
            if len(landmarks) == 63:
                writer.writerow(landmarks)
                sample_count += 1

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # IMPROVEMENT: live sample counter on screen so you know
    # when you've hit your target (300-500 samples recommended)
    cv2.rectangle(frame, (0, 0), (640, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"Gesture: {gesture_name.upper()}  |  Samples: {sample_count}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 0), 2)

    cv2.imshow("Collecting Gesture Data", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
f.close()
cv2.destroyAllWindows()

print(f"\n✅ Done! Collected {sample_count} samples for '{gesture_name}'")
print(f"   Saved to: {gesture_name}.csv\n")
