import cv2
import time
import pickle
import mediapipe as mp

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam.")
    exit()

with open("gesture_model.pkl", "rb") as file:
    model = pickle.load(file)

base_options = mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task")

options = mp.tasks.vision.HandLandmarkerOptions(base_options=base_options, running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)

hand_connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.monotonic() * 1000)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        prediction_text = "No hand detected"

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            height, width, channels = frame.shape
            features = []

            for landmark in hand_landmarks:
                features.append(landmark.x)
                features.append(landmark.y)
                features.append(landmark.z)

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            for start_index, end_index in hand_connections:
                start = hand_landmarks[start_index]
                end = hand_landmarks[end_index]

                start_x = int(start.x * width)
                start_y = int(start.y * height)
                end_x = int(end.x * width)
                end_y = int(end.y * height)

                cv2.line(frame, (start_x, start_y), (end_x, end_y), (255, 255, 255), 2)

            prediction = model.predict([features])[0]
            probabilities = model.predict_proba([features])[0]
            confidence = max(probabilities)

            prediction_text = prediction + " - " + str(round(confidence * 100, 1)) + "%"

        cv2.putText(frame, prediction_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Gesture Command Interface", frame)

        if cv2.waitKey(1) == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()