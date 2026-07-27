import os
import time
from collections import deque

import cv2
import joblib
import mediapipe as mp
import numpy as np
import serial

PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_FOLDER, "gesture_model.pkl")
HAND_MODEL_PATH = os.path.join(PROJECT_FOLDER, "hand_landmarker.task")

SERIAL_PORT = "COM6"
BAUD_RATE = 115200
CONFIDENCE_THRESHOLD = 0.70
REQUIRED_STABLE_FRAMES = 5

connection = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)

print("Connected to Metro on", SERIAL_PORT)

gesture_model = joblib.load(MODEL_PATH)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH), running_mode=VisionRunningMode.IMAGE, num_hands=1, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)

landmarker = HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not open webcam.")
    connection.close()
    landmarker.close()
    raise SystemExit

gesture_history = deque(maxlen=REQUIRED_STABLE_FRAMES)
last_sent_gesture = None

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame)
        media_pipe_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = landmarker.detect(media_pipe_image)

        displayed_gesture = "No hand detected"
        displayed_confidence = 0.0
        stability_text = "Stable: 0/" + str(REQUIRED_STABLE_FRAMES)

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]
            frame_height, frame_width, _ = frame.shape

            for start_index, end_index in HAND_CONNECTIONS:
                start_landmark = hand_landmarks[start_index]
                end_landmark = hand_landmarks[end_index]

                start_point = (int(start_landmark.x * frame_width), int(start_landmark.y * frame_height))
                end_point = (int(end_landmark.x * frame_width), int(end_landmark.y * frame_height))

                cv2.line(frame, start_point, end_point, (255, 255, 255), 2)

            features = []

            for landmark in hand_landmarks:
                features.extend([landmark.x, landmark.y, landmark.z])

                point = (int(landmark.x * frame_width), int(landmark.y * frame_height))
                cv2.circle(frame, point, 5, (0, 255, 0), -1)

            features_array = np.array(features, dtype=np.float32).reshape(1, -1)

            prediction = str(gesture_model.predict(features_array)[0])
            probabilities = gesture_model.predict_proba(features_array)[0]
            confidence = float(np.max(probabilities))

            displayed_gesture = prediction
            displayed_confidence = confidence

            if confidence >= CONFIDENCE_THRESHOLD:
                gesture_history.append(prediction)

                matching_frames = gesture_history.count(prediction)
                stability_text = "Stable: " + str(matching_frames) + "/" + str(REQUIRED_STABLE_FRAMES)

                gesture_is_stable = len(gesture_history) == REQUIRED_STABLE_FRAMES and all(gesture == prediction for gesture in gesture_history)

                if gesture_is_stable and prediction != last_sent_gesture:
                    connection.write((prediction + "\n").encode())
                    connection.flush()

                    print("Sent:", prediction)

                    last_sent_gesture = prediction
            else:
                gesture_history.clear()
                stability_text = "Confidence too low"

        else:
            gesture_history.clear()

        cv2.putText(frame, "Gesture: " + displayed_gesture, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Confidence: " + str(round(displayed_confidence * 100, 1)) + "%", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, stability_text, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, "Press Q to quit", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Gesture Command Interface", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    landmarker.close()
    connection.close()

    print("Program closed.")