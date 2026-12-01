"""Optional MediaPipe pose input. The game can also run using a mouse."""
from pathlib import Path
import time
from urllib.request import urlretrieve

import cv2
import numpy as np
from .tracking import PoseFilter


MODEL = Path(__file__).resolve().parent.parent / "assets" / "pose_landmarker_lite.task"


class CameraPose:
    def __init__(self, index):
        import mediapipe as mp
        if not MODEL.exists():
            raise FileNotFoundError("Run python -m shadow_pong.camera to download the pose model.")
        self.mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            # Read through Python so native loaders never receive a Windows Unicode path.
            base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )
        self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            self.close()
            raise RuntimeError("Camera could not be opened.")
        self.timestamp = 0
        self.filter = PoseFilter()
        self.last_valid_time = None
        self.last_points = None
        self.reverse_order = None

    def missing(self, now):
        # Bridge a few missed detections without flickering or moving the paddle.
        if self.last_valid_time is not None and now-self.last_valid_time <= .15:
            return self.last_points.copy()
        self.filter.reset()
        return None

    def read(self):
        now = time.monotonic()
        ok, frame = self.capture.read()
        if not ok:
            return self.missing(now)
        # Unmirrored pose: coordinates are mirrored below for screen-space controls.
        self.timestamp = max(self.timestamp + 1, time.monotonic_ns() // 1000000)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.landmarker.detect_for_video(image, self.timestamp)
        if not result.pose_landmarks:
            return self.missing(now)
        landmarks = [result.pose_landmarks[0][i] for i in [11, 12, 13, 14, 15, 16]]
        if min(p.visibility for p in landmarks) < .5:
            return self.missing(now)
        points = np.array([[1-p.x, p.y] for p in landmarks], dtype=np.float32)
        center = points[:2].mean(0)
        width = np.linalg.norm(points[1]-points[0])
        if width < .03:
            return self.missing(now)
        # Training convention: first shoulder on screen left, second on screen right.
        if self.reverse_order is None:
            self.reverse_order = points[0, 0] > points[1, 0]
        if self.reverse_order:
            points = points[[1, 0, 3, 2, 5, 4]]
        self.last_points = self.filter.update((points-center)/width, now)
        self.last_valid_time = now
        return self.last_points.copy()

    def close(self):
        if hasattr(self, "capture"):
            self.capture.release()
        self.landmarker.close()


if __name__ == "__main__":
    MODEL.parent.mkdir(exist_ok=True)
    temporary = MODEL.with_suffix(".download")
    urlretrieve("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task", temporary)
    temporary.replace(MODEL)
    print(MODEL)
