import cv2
import mediapipe as mp
from collections import deque

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
drawing = mp.solutions.drawing_utils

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

def count_fingers(pts, hand_label):
    count = 0

    # thumb: flip logic depending on which hand
    if hand_label == "Right":
        if pts[4][0] < pts[2][0]:
            count += 1
    else:
        if pts[4][0] > pts[2][0]:
            count += 1

    # four fingers: tip above knuckle = up
    for tip, pip in [(8,6), (12,10), (16,14), (20,18)]:
        if pts[tip][1] < pts[pip][1]:
            count += 1

    return count

recent = {
    "Left": deque(maxlen=7),
    "Right": deque(maxlen=7),
}

print("Running! Works with both hands now. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame  = cv2.flip(frame, 1)
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    displays = []

    if result.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            hand_label = handedness.classification[0].label

            drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            lm = hand_landmarks.landmark
            pts = [(pt.x, pt.y, pt.z) for pt in lm]

            number = count_fingers(pts, hand_label)
            recent[hand_label].append(number)

            stable_number = number
            if recent[hand_label].count(number) >= 5:
                stable_number = number

            h, w = frame.shape[:2]
            wrist_x = int(pts[0][0] * w)
            wrist_y = int(pts[0][1] * h)
            color = (0, 255, 0) if hand_label == "Left" else (255, 180, 0)

            cv2.putText(frame, f"{hand_label}: {stable_number}",
                        (max(10, wrist_x - 70), max(30, wrist_y - 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            displays.append((hand_label, stable_number, color))

    if displays:
        total = sum(number for _, number, _ in displays)
        for i, (hand_label, number, color) in enumerate(displays):
            cv2.putText(frame, f"{hand_label}: {number}",
                        (40, 70 + i * 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
        cv2.putText(frame, f"Total: {total}", (40, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    else:
        cv2.putText(frame, "Show your fingers...", (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)

    cv2.imshow("Finger Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
