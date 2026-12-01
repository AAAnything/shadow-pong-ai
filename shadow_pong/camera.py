"""Optional MediaPipe pose input. The game can also run using a mouse."""
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlretrieve

import cv2
import numpy as np


MODEL = Path(__file__).resolve().parent.parent / "assets" / "pose_landmarker_lite.task"


class OneEuroFilter:
    """Smooth a signal more when it is still, and less when it is moving quickly.

    cutoff = min_cutoff + beta * |speed|
    alpha = 1 / (1 + 1 / (2 * pi * cutoff * dt))
    """

    def __init__(self, min_cutoff=1.0, beta=1.1, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def _alpha(self, dt, cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def apply(self, x, timestamp):
        x = np.asarray(x, dtype=np.float32)
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = timestamp
            return x.copy()
        dt = max((timestamp - self.t_prev) / 1000.0, 1e-3)
        delta = x - self.x_prev
        dist = np.linalg.norm(delta, axis=-1, keepdims=True)
        delta = delta * np.minimum(1.0, 0.28 / np.maximum(dist, 1e-6))
        x = self.x_prev + delta
        dx = (x - self.x_prev) / dt
        alpha_d = self._alpha(dt, self.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = self._alpha(dt, cutoff)
        x_hat = alpha * x + (1.0 - alpha) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = timestamp
        return x_hat.astype(np.float32)


def mediapipe_model_path():
    """MediaPipe cannot open a model when the path contains non-ASCII characters."""
    if not MODEL.exists():
        raise FileNotFoundError("Run python -m shadow_pong.camera to download the pose model.")
    ascii_path = Path(tempfile.gettempdir()) / MODEL.name
    if not ascii_path.exists() or ascii_path.stat().st_size != MODEL.stat().st_size:
        shutil.copyfile(MODEL, ascii_path)
    return str(ascii_path)


class CameraPose:
    def __init__(self, index):
        import mediapipe as mp
        self.mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=mediapipe_model_path()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.3,
            min_pose_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self.capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.capture.isOpened():
            self.capture = cv2.VideoCapture(index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.capture.isOpened():
            self.close()
            raise RuntimeError("Camera could not be opened.")
        self.timestamp = 0
        self.filter = OneEuroFilter()
        self.wrist_id = None

    def read(self):
        """Return mirrored joints, the paddle-hand index, a preview, and a status string."""
        ok, frame = self.capture.read()
        if not ok:
            return None, 5, None, "no_camera"
        self.timestamp = max(self.timestamp + 1, time.monotonic_ns() // 1000000)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.landmarker.detect_for_video(image, self.timestamp)
        raw = result.pose_landmarks[0] if result.pose_landmarks else None
        chosen = None
        points = None
        hand_index = 5
        status = "no_person"
        if raw is not None:
            chosen = self._choose_wrist(raw)
            hand_index = 4 if chosen == 15 else 5
            if raw[chosen].visibility < 0.4:
                status = "hands_out"
                chosen = None
            else:
                status = "ok"
                points = self._image_points(raw, self.timestamp)
        preview = self._preview(frame, raw, chosen)
        return points, hand_index, preview, status

    def _choose_wrist(self, raw):
        """Keep the same hand until the other one is clearly more visible."""
        left, right = raw[15].visibility, raw[16].visibility
        if self.wrist_id is None:
            self.wrist_id = 16 if right >= left else 15
        elif self.wrist_id == 16 and left > right + 0.18:
            self.wrist_id = 15
        elif self.wrist_id == 15 and right > left + 0.18:
            self.wrist_id = 16
        return self.wrist_id

    def _image_points(self, raw, timestamp):
        """Mirrored camera coordinates: x=0 is the left of the preview, y=1 is the bottom."""
        landmarks = [raw[i] for i in (11, 12, 13, 14, 15, 16)]
        points = np.array([[1 - p.x, p.y] for p in landmarks], dtype=np.float32)
        return self.filter.apply(points, timestamp)

    def _preview(self, frame, raw, wrist_index):
        view = cv2.resize(cv2.flip(frame, 1), (240, 180))
        if raw is None:
            return view
        height, width = view.shape[:2]
        for index in (11, 12, 13, 14, 15, 16):
            x = int(np.clip((1 - raw[index].x) * width, 0, width - 1))
            y = int(np.clip(raw[index].y * height, 0, height - 1))
            color = (80, 220, 80) if index == wrist_index else (210, 210, 210)
            cv2.circle(view, (x, y), 6 if index == wrist_index else 3, color, -1)
        return view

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
