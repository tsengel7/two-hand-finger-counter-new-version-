# Two-Hand Finger Counter

Real-time hand recognition project that uses a webcam, OpenCV, and MediaPipe to track both hands, distinguish left from right, and count raised fingers for each hand.

## What It Does

- Detects up to two hands at the same time
- Labels each detected hand as `Left` or `Right`
- Counts raised fingers separately for each hand
- Shows the total number of raised fingers on screen
- Draws MediaPipe hand landmarks in real time
- Supports collecting new hand landmark data and retraining a classifier

## How It Works

The app captures live webcam video with OpenCV, sends each frame to MediaPipe Hands, then reads the 21 landmark points for every detected hand. It counts fingers by comparing fingertip positions with lower finger joints, with separate thumb logic for left and right hands.

## Files

- `recognize.py` - main live two-hand finger counter
- `main.py` - collects hand landmark data into `data.csv`
- `train_model.py` - trains the classifier and saves `model.pkl`
- `debug.py` - shows model confidence and per-finger up/down states
- `data.csv` - collected landmark training data
- `model.pkl` - trained model file

## Setup

Install the dependencies:

```bash
pip install opencv-python mediapipe scikit-learn pandas numpy
```

On Apple Silicon Macs, you may need:

```bash
pip install opencv-python mediapipe-silicon scikit-learn pandas numpy
```

## Run

Start the live finger counter:

```bash
python3 recognize.py
```

Press `Q` to quit.

## Collect New Data

Run the data collection script:

```bash
python3 main.py
```

For each number, show the hand gesture and press `SPACE` to start recording. You can show either hand or both hands. Each detected hand is saved separately with its left/right label.

## Train the Model

After collecting new data, retrain the model:

```bash
python3 train_model.py
```

This updates `model.pkl`.

## Debug

Use the debug view to inspect predictions and finger states:

```bash
python3 debug.py
```

## Built With

- Python
- OpenCV
- MediaPipe
- scikit-learn
- pandas
