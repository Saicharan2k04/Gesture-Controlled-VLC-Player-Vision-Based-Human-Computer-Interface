# -*- coding: utf-8 -*-
import cv2
import pandas as pd
from math import sqrt
import mediapipe as mp

# Mediapipe Hands
mp_hands = mp.solutions.hands

# Wrist (0) → all other landmarks (1..20)
pairs = [(0, i) for i in range(1, 21)]

data_buffer = []
gesture_label = "unknown"

def compute_distances(landmarks):
    distances = []
    for i, j in pairs:
        xi, yi, zi = landmarks[i].x, landmarks[i].y, landmarks[i].z
        xj, yj, zj = landmarks[j].x, landmarks[j].y, landmarks[j].z
        distances.append(sqrt((xi - xj)**2 + (yi - yj)**2 + (zi - zj)**2))
    distances.append(gesture_label)
    return distances


def main():
    global data_buffer, gesture_label

    # Ask for gesture name
    gesture_label = input("Enter gesture label: ").strip()
    if not gesture_label:
        print("No gesture label entered. Exiting.")
        return

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    print(f"Collecting data for gesture '{gesture_label}'... Press 'q' to stop.")

    try:
        with mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        ) as hands:

            while True:
                success, frame = cap.read()
                if not success:
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                if results.multi_hand_landmarks:
                    lm = results.multi_hand_landmarks[0]
                    data_buffer.append(compute_distances(lm.landmark))

                cv2.putText(frame, "Press 'q' to stop & save", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imshow("Gesture Data Collection (Webcam)", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Save CSV
    if data_buffer:
        columns = [f"dist_{i}_{j}" for i, j in pairs] + ['label']
        df = pd.DataFrame(data_buffer, columns=columns)
        filename = f"{gesture_label}.csv"
        df.to_csv(filename, index=False, encoding='utf-8-sig')

        print(f"Saved {len(data_buffer)} samples to '{filename}'.")
    else:
        print("No data collected.")


if __name__ == "__main__":
    main()
