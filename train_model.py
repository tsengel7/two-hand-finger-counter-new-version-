import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle
import numpy as np

# --- load raw data ---
df = pd.read_csv("data.csv", header=None)
labels = df.iloc[:, 0]
has_hand_labels = df.shape[1] == 65

if has_hand_labels:
    hand_labels = df.iloc[:, 1].astype(str).values
    raw = df.iloc[:, 2:].astype(float).values
else:
    hand_labels = np.array(["Right"] * len(df))
    raw = df.iloc[:, 1:].astype(float).values  # shape: (samples, 63)

def add_finger_features(landmarks_flat, hand_label):
    """
    Takes the 63 raw numbers and adds 5 extra features:
    one per finger, each is 1.0 (up) or 0.0 (down)
    """
    # reshape into 21 points of (x, y, z)
    pts = landmarks_flat.reshape(21, 3)

    # fingertip y vs knuckle y: if tip is above knuckle, finger is up.
    finger_up = []

    if hand_label == "Right":
        thumb_out = pts[4][0] < pts[2][0]
    else:
        thumb_out = pts[4][0] > pts[2][0]
    finger_up.append(1.0 if thumb_out else 0.0)

    finger_up.append(1.0 if pts[8][1] < pts[6][1] else 0.0)
    finger_up.append(1.0 if pts[12][1] < pts[10][1] else 0.0)
    finger_up.append(1.0 if pts[16][1] < pts[14][1] else 0.0)
    finger_up.append(1.0 if pts[20][1] < pts[18][1] else 0.0)

    return finger_up

def hand_features(hand_label):
    return [1.0 if hand_label == "Left" else 0.0,
            1.0 if hand_label == "Right" else 0.0]

# --- build enhanced feature set ---
print("Adding finger state features...")
enhanced = []
for row, hand_label in zip(raw, hand_labels):
    finger_feats = add_finger_features(row, hand_label)
    features = list(row) + finger_feats
    if has_hand_labels:
        features += hand_features(hand_label)
    enhanced.append(features)

X = np.array(enhanced)
y = labels

extra = " + 5 finger states + 2 hand labels" if has_hand_labels else " + 5 finger states"
print(f"Features per sample: {X.shape[1]} (63 landmarks{extra})")
print(f"Total samples: {len(y)}")

# --- train ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test) * 100
print(f"Accuracy: {accuracy:.1f}%")

# --- show where it's confused ---
from sklearn.metrics import confusion_matrix
y_pred = model.predict(X_test)
cm     = confusion_matrix(y_test, y_pred, labels=["1","2","3","4","5"])
print("\nConfusion matrix (rows=actual, cols=predicted):")
print("     1    2    3    4    5")
for label, row in zip(["1","2","3","4","5"], cm):
    print(f"  {label}  {row}")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("\nModel saved!")
