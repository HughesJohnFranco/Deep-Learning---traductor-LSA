import os
import cv2
import numpy as np
from mediapipe.python.solutions.holistic import (
    FACEMESH_CONTOURS,
    POSE_CONNECTIONS,
    HAND_CONNECTIONS,
)
from mediapipe.python.solutions.drawing_utils import draw_landmarks, DrawingSpec


def mediapipe_detection(image, model):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    results = model.process(image_rgb)
    return results


def create_folder(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def there_hand(results) -> bool:
    return bool(results.left_hand_landmarks or results.right_hand_landmarks)


def draw_keypoints(image, results):
    if results.face_landmarks:
        draw_landmarks(
            image,
            results.face_landmarks,
            FACEMESH_CONTOURS,
            DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
            DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1),
        )
    if results.pose_landmarks:
        draw_landmarks(
            image,
            results.pose_landmarks,
            POSE_CONNECTIONS,
            DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
            DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2),
        )
    if results.left_hand_landmarks:
        draw_landmarks(
            image,
            results.left_hand_landmarks,
            HAND_CONNECTIONS,
            DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
            DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
        )
    if results.right_hand_landmarks:
        draw_landmarks(
            image,
            results.right_hand_landmarks,
            HAND_CONNECTIONS,
            DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
            DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
        )


def save_frames(frames, output_folder: str):
    create_folder(output_folder)
    for idx, frame in enumerate(frames, start=1):
        frame_path = os.path.join(output_folder, f"{idx}.jpg")
        cv2.imwrite(frame_path, cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA))
