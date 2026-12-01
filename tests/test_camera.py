import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from shadow_pong import camera


class CameraLoadingTests(unittest.TestCase):
    def test_unicode_model_path_is_loaded_as_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "中文模型.task"
            model.write_bytes(b"test model content")
            mp = MagicMock()
            capture = MagicMock()
            capture.isOpened.return_value = True
            with patch.dict("sys.modules", {"mediapipe": mp}), patch.object(camera, "MODEL", model), patch.object(camera.cv2, "VideoCapture", return_value=capture):
                source = camera.CameraPose(0)
                mp.tasks.BaseOptions.assert_called_once_with(model_asset_buffer=b"test model content")
                source.close()
                capture.release.assert_called_once()

    def test_short_tracking_loss_holds_position_then_resets(self):
        import numpy as np
        from shadow_pong.tracking import RightArmTracker
        source = camera.CameraPose.__new__(camera.CameraPose)
        source.arm_tracker = RightArmTracker()
        source.last_points = np.ones((6, 2), dtype=np.float32)
        source.last_valid_time = 1.
        np.testing.assert_array_equal(source.missing(1.1), source.last_points)
        self.assertIsNone(source.missing(1.2))
        self.assertIsNone(source.arm_tracker.filter.position)


if __name__ == "__main__":
    unittest.main()
