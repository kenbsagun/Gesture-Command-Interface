# Gesture-Command-Interface
# Gesture Command Interface v1.0

A real-time gesture recognition system that uses computer vision and machine learning to control physical hardware through hand gestures. The project recognizes four different gestures using a webcam, classifies them with a Random Forest model, and sends commands to an Adafruit Metro M0 over USB serial to control a servo motor and passive buzzer.

---

## Features

- 🖐️ Real-time hand tracking using MediaPipe
- 🤖 Machine learning gesture classification with Random Forest
- 📷 Live webcam processing with OpenCV
- 🔌 USB serial communication between Python and the Metro M0
- ⚙️ Servo motor control based on recognized gestures
- 🔊 Passive buzzer audio feedback
- ✅ Five-frame stability filtering for reliable recognition

---

## Gesture Controls

| Gesture | Action |
|----------|--------|
| 🖐️ Open Palm | Centers the servo (90°) and plays a medium beep |
| 👈 Point Left | Rotates the servo left (10°) and plays a high beep |
| 👉 Point Right | Rotates the servo right (170°) and plays a higher beep |
| ✊ Fist | Holds the current servo position and plays a low confirmation beep |

---

## Hardware

- Adafruit Metro M0 Express
- SG90 Micro Servo
- Passive Buzzer
- USB Webcam
- Breadboard
- Jumper Wires
- USB Cable

---

## Software

- Python 3
- OpenCV
- MediaPipe Tasks API
- NumPy
- scikit-learn
- Joblib
- PySerial
- CircuitPython
- Adafruit Motor Library

---

## How It Works

1. The webcam captures a live video stream.
2. MediaPipe detects a hand and extracts 21 landmarks.
3. Each landmark contributes x, y, and z coordinates, creating a 63-feature input vector.
4. A Random Forest classifier predicts the current gesture.
5. The prediction must remain consistent for five consecutive frames before being accepted.
6. Python sends the gesture over USB serial to the Metro M0.
7. The Metro moves the servo and plays a buzzer tone based on the received gesture.

```
Webcam
   │
   ▼
MediaPipe Hand Tracking
   │
   ▼
21 Hand Landmarks
   │
   ▼
63 Feature Vector
   │
   ▼
Random Forest Classifier
   │
   ▼
5-Frame Stability Filter
   │
   ▼
USB Serial
   │
   ▼
Adafruit Metro M0
   ├── Servo Motor
   └── Passive Buzzer
```

---

## Machine Learning

The gesture classifier was trained using a custom dataset collected through the webcam. Each training sample consists of:

- 21 hand landmarks
- x, y, and z coordinates for each landmark
- 63 numerical features
- A corresponding gesture label

A **Random Forest Classifier** was trained on this dataset because it provides fast inference, high accuracy, and performs well on structured landmark data.

---

## Project Structure

```text
Gesture-Command-Interface/
│
├── gesture_interface.py      # Main gesture recognition program
├── model_sampling.py         # Collects training samples
├── train_model.py            # Trains the Random Forest model
├── gesture_model.pkl         # Trained ML model
├── gesture_data.csv          # Collected training data
├── hand_landmarker.task      # MediaPipe hand model
│
└── Metro/
    ├── boot.py
    └── code.py
```

---

## Future Improvements

- Additional gesture support
- Two-hand recognition
- Bluetooth or Wi-Fi communication
- Desktop GUI
- Smart home integration
- Robotic arm control

---

## Author

**Kenneth Sagun**

Incoming Electrical Engineering student at the University of California, San Diego with interests in machine learning, embedded systems, computer vision, and autonomous robotics.

---

## License

This project is licensed under the MIT License.