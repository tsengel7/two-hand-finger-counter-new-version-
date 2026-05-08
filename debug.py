import cv2
import mediapipe as mp
import pickle
import numpy as np

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
drawing = mp.solutions.drawing_utils

def count_fingers(pts, hand_label):
    finger_states = []

    if hand_label == "Right":
        thumb_out = pts[4][0] < pts[2][0]
    else:
        thumb_out = pts[4][0] > pts[2][0]

    finger_states.append(1.0 if thumb_out else 0.0)
    finger_states.append(1.0 if pts[8][1] < pts[6][1] else 0.0)
    finger_states.append(1.0 if pts[12][1] < pts[10][1] else 0.0)
    finger_states.append(1.0 if pts[16][1] < pts[14][1] else 0.0)
    finger_states.append(1.0 if pts[20][1] < pts[18][1] else 0.0)

    return finger_states

def build_features(raw, finger_states, hand_label):
    features = raw + finger_states
    expected = getattr(model, "n_features_in_", len(features))
    if expected == len(features) + 2:
        features += [
            1.0 if hand_label == "Left" else 0.0,
            1.0 if hand_label == "Right" else 0.0,
        ]
    return [features]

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

print("Show one or both hands and watch what the model thinks. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame  = cv2.flip(frame, 1)
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_index, (hand_landmarks, handedness) in enumerate(zip(result.multi_hand_landmarks, result.multi_handedness)):
            hand_label = handedness.classification[0].label
            drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            lm = hand_landmarks.landmark
            pts = [(pt.x, pt.y, pt.z) for pt in lm]
            raw = [v for pt in pts for v in pt]
            finger_states = count_fingers(pts, hand_label)
            features = build_features(raw, finger_states, hand_label)

            proba = model.predict_proba(features)[0]
            classes = model.classes_

            bar_x = 20 + hand_index * 380
            cv2.putText(frame, f"{hand_label} hand: {int(sum(finger_states))}",
                        (bar_x, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            for i, (cls, prob) in enumerate(zip(classes, proba)):
                bar_y = 80 + i * 50
                bar_len = int(prob * 300)
                is_4 = cls == "4"

                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + 300, bar_y + 30), (50, 50, 50), -1)

                color = (0, 100, 255) if is_4 else (0, 200, 100)
                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + bar_len, bar_y + 30), color, -1)

                cv2.putText(frame, f"{cls}: {prob*100:.0f}%",
                            (bar_x + 8, bar_y + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (255, 255, 255), 2)

            names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
            states = ["UP" if s == 1.0 else "down" for s in finger_states]
            for i, (name, state) in enumerate(zip(names, states)):
                color = (0, 255, 0) if state == "UP" else (100, 100, 100)
                cv2.putText(frame, f"{name}: {state}",
                            (bar_x, 360 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Debug - Show 4 fingers", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
