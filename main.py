import cv2
import mediapipe as mp
import csv

# --- mediapipe setup ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
drawing = mp.solutions.drawing_utils

# --- camera ---
def find_macbook_camera():
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            cap.release()
            continue
        if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280:
            return cap
        cap.release()
    return cv2.VideoCapture(0)

cap = find_macbook_camera()

# --- the signs to collect, in order ---
SIGNS   = ["1", "2", "3", "4", "5"]
SAMPLES = 200       # examples per sign
CSV     = "data.csv"

# wipe any old data so we start fresh
with open(CSV, "w", newline="") as f:
    pass

print("=== Data Collection ===")
print("For each number, hold up your hand gesture and press SPACE to record.")
print("You can show either hand or both hands; each detected hand is saved separately.")
print("Hold still and steady while it counts to 50.\n")

for sign in SIGNS:
    count      = 0
    collecting = False

    print(f"--- Get ready for: {sign} ---")
    print(f"Hold up {sign} finger(s), then press SPACE.")

    while count < SAMPLES:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            collecting = True

        if result.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                hand_label = handedness.classification[0].label

                if collecting and count < SAMPLES:
                    lm = hand_landmarks.landmark
                    row = [sign, hand_label] + [v for pt in lm for v in (pt.x, pt.y, pt.z)]
                    with open(CSV, "a", newline="") as f:
                        csv.writer(f).writerow(row)
                    count += 1

                drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                h, w = frame.shape[:2]
                wrist = hand_landmarks.landmark[0]
                cv2.putText(frame, hand_label,
                            (max(10, int(wrist.x * w) - 40), max(30, int(wrist.y * h) - 25)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # status text
        if collecting:
            status = f"Recording {sign}... {count}/{SAMPLES}"
            color  = (0, 255, 0)
        else:
            status = f"Show {sign} finger(s) — press SPACE to start"
            color  = (0, 200, 255)

        cv2.putText(frame, status, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        # big number in corner so you know which sign you're on
        cv2.putText(frame, sign, (580, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 4)

        cv2.imshow("Collect Data", frame)

    print(f"Done with {sign}! ({count} samples saved)\n")

cap.release()
cv2.destroyAllWindows()
print("All done! data.csv is ready.")
