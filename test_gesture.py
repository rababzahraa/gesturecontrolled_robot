# test_gesture.py
import cv2
import mediapipe as mp
import joblib
import time
from collections import deque

# -----------------------------
# 1️⃣ Load trained model
# -----------------------------
model = joblib.load("gesture_model.pkl")

# -----------------------------
# Numeric label → gesture name
# BUG FIX: your original dict was missing a comma after
# 3 (RIGHT), which causes a SyntaxError / TypeError in Python
# because {3: "RIGHT" 4: "STOP"} is invalid syntax.
# Also added the STOP gesture (4), which was missing entirely.
# -----------------------------
labels = {
    0: "FORWARD",
    1: "BACKWARD",
    2: "LEFT",
    3: "RIGHT",
    4: "STOP"
}

# -----------------------------
# IMPROVEMENT: Gesture Smoothing Buffer
# Eliminates single-frame jitter. Without this, one bad frame
# (motion blur, partial occlusion) instantly flips the displayed
# gesture, causing flickering and false triggers.
# A gesture is only "confirmed" when 70% of the last 10 frames agree.
# -----------------------------
class GestureBuffer:
    def __init__(self, window=10, threshold=0.7):
        self.window = deque(maxlen=window)
        self.threshold = threshold
        self.confirmed = "NONE"

    def update(self, raw_pred):
        self.window.append(raw_pred)
        counts = {}
        for g in self.window:
            counts[g] = counts.get(g, 0) + 1
        best = max(counts, key=counts.get)
        if counts[best] / len(self.window) >= self.threshold:
            self.confirmed = best
        else:
            self.confirmed = "NONE"
        return self.confirmed

    def confidence(self):
        if not self.window:
            return 0.0
        counts = {}
        for g in self.window:
            counts[g] = counts.get(g, 0) + 1
        best = max(counts, key=counts.get)
        return counts[best] / len(self.window)

# -----------------------------
# IMPROVEMENT: Cooldown Gate
# Without this, holding a gesture steady would print/trigger
# the SAME command dozens of times per second. This forces a
# 1-second gap and requires the gesture to actually change
# before firing again.
# -----------------------------
COOLDOWN_SEC = 1.0
last_trigger_time = 0
last_sent_gesture = "NONE"

def should_send(gesture):
    global last_trigger_time, last_sent_gesture
    now = time.time()
    if (gesture != "NONE"
            and gesture != last_sent_gesture
            and now - last_trigger_time > COOLDOWN_SEC):
        last_trigger_time = now
        last_sent_gesture = gesture
        return True
    return False

# -----------------------------
# 2️⃣ Setup Mediapipe Hands
# IMPROVEMENT: raised confidence thresholds from 0.7 to 0.75
# for slightly more reliable detection (optional, can revert to 0.7)
# -----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)
mp_draw = mp.solutions.drawing_utils

# -----------------------------
# 3️⃣ Start Webcam
# -----------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("❌ Error: Could not open webcam")
    exit()

buffer = GestureBuffer(window=10, threshold=0.7)
current_gesture = "NONE"

# Colour per gesture for clearer HUD feedback
gesture_colors = {
    "FORWARD":  (0, 200, 0),
    "BACKWARD": (0, 140, 255),
    "LEFT":     (255, 180, 0),
    "RIGHT":    (255, 180, 0),
    "STOP":     (0, 0, 220),
    "NONE":     (160, 160, 160),
}

print("Gesture Recognition running. Press Q to quit.\n")

# -----------------------------
# 4️⃣ Main Loop
# -----------------------------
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
                landmarks.extend([lm.x, lm.y, lm.z])

            # ✅ Safety check
            if len(landmarks) == 63:
                raw_prediction = model.predict([landmarks])[0]
                raw_gesture = labels[raw_prediction]

                # IMPROVEMENT: pass through smoothing buffer instead
                # of using the raw single-frame prediction directly
                current_gesture = buffer.update(raw_gesture)

                # IMPROVEMENT: only print/trigger on confirmed,
                # cooldown-approved gesture changes
                if should_send(current_gesture):
                    print(f"✅ Gesture Confirmed: {current_gesture}")

            mp_draw.draw_landmarks(
                frame, handLms, mp_hands.HAND_CONNECTIONS
            )

    # -----------------------------
    # Show gesture + confidence bar
    # IMPROVEMENT: added confidence bar and colour coding
    # so you can visually see how "sure" the buffer is.
    # -----------------------------
    color = gesture_colors.get(current_gesture, (160, 160, 160))
    conf_pct = int(buffer.confidence() * 100)

    cv2.rectangle(frame, (0, 0), (640, 80), (15, 15, 15), -1)

    cv2.putText(
        frame,
        f"Gesture: {current_gesture}",
        (15, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        color,
        3
    )

    bar_w = int(600 * buffer.confidence())
    cv2.rectangle(frame, (15, 62), (615, 70), (60, 60, 60), -1)
    if bar_w > 0:
        cv2.rectangle(frame, (15, 62), (15 + bar_w, 70), color, -1)
    cv2.putText(frame, f"{conf_pct}%", (575, 69),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------
# 5️⃣ Release resources
# -----------------------------
cap.release()
cv2.destroyAllWindows()
