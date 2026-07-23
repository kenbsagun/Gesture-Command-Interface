import cv2
import csv
import time
import os
import mediapipe as mp

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam.")
    exit()

csv_path = os.path.abspath("gesture_data.csv")

print("Samples will be saved here:")
print(csv_path)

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

gesture_labels = {
    ord("1"): "open_palm",
    ord("2"): "fist",
    ord("3"): "point_left",
    ord("4"): "point_right"
}

sample_counts = {
    "open_palm": 0,
    "fist": 0,
    "point_left": 0,
    "point_right": 0
}

status_message = "Hold up a hand and press 1, 2, 3, or 4"
status_time = time.time()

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

        features = None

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

            cv2.putText(frame, "Hand detected", (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        else:
            cv2.putText(frame, "No hand detected", (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, "1: Open Palm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "2: Fist", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "3: Point Left", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "4: Point Right", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "This session:", (10, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Palm: " + str(sample_counts["open_palm"]), (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Fist: " + str(sample_counts["fist"]), (10, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Left: " + str(sample_counts["point_left"]), (10, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Right: " + str(sample_counts["point_right"]), (10, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if time.time() - status_time < 2:
            cv2.putText(frame, status_message, (10, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Gesture Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key in gesture_labels:
            if features is None:
                status_message = "No hand detected. Nothing saved."
                status_time = time.time()
                print(status_message)

            else:
                label = gesture_labels[key]

                with open(csv_path, "a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([label] + features)

                sample_counts[label] += 1

                status_message = "Saved: " + label
                status_time = time.time()

                print(status_message)
                print("Session count:", sample_counts[label])

cap.release()
cv2.destroyAllWindows()