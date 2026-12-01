import unittest
import numpy as np
from shadow_pong.tracking import PoseFilter, RightArmTracker


class FilterTests(unittest.TestCase):
    def test_idle_arm_and_body_are_fixed_and_scale_stops_changing(self):
        tracker = RightArmTracker()
        arm = np.array([[300, 200], [350, 270], [420, 250]], dtype=np.float32)
        for i in range(25):
            first = tracker.update(arm, i/30)
        scale = tracker.scale
        moved = arm + [50, -20]
        second = tracker.update(moved, 1.)
        np.testing.assert_allclose(first, second, atol=1e-6)
        for i in range(10):
            second = tracker.update(arm * 1.2, 1.1+i/30)
        np.testing.assert_array_equal(first[[0, 1, 2, 4]], second[[0, 1, 2, 4]])
        self.assertEqual(tracker.scale, scale)

    def test_right_arm_noise_and_single_frame_glitch(self):
        tracker = RightArmTracker()
        rng = np.random.default_rng(14)
        arm = np.array([[300, 200], [350, 270], [420, 250]], dtype=np.float32)
        output = []
        raw = []
        for i in range(240):
            noisy = arm + rng.normal(0, 2, arm.shape)
            raw.append((noisy[2]-noisy[0]))
            output.append(tracker.update(noisy, i/30)[5])
        self.assertLess(np.std(output[40:], axis=0).max(), np.std(raw[40:], axis=0).max()/tracker.scale*.5)
        before = tracker.update(arm, 8.)
        glitch = arm.copy()
        glitch[2] += [100, 100]
        after = tracker.update(glitch, 8.03)
        self.assertLess(np.linalg.norm(after[5]-before[5]), .05)

    def test_stationary_jitter_is_reduced(self):
        random = np.random.default_rng(42)
        noisy = random.normal(0, .025, (300, 6, 2)).astype(np.float32)
        smoothing = PoseFilter()
        filtered = np.stack([smoothing.update(points, i/30) for i, points in enumerate(noisy)])
        self.assertLess(filtered[30:].std(), noisy[30:].std() * .65)

    def test_fast_movement_and_reset(self):
        smoothing = PoseFilter()
        zeros = np.zeros((6, 2), dtype=np.float32)
        smoothing.update(zeros, 0.)
        for i in range(1, 31):
            smoothing.update(zeros, i/30)
        moving = np.ones((6, 2), dtype=np.float32)
        first = smoothing.update(moving, 31/30)
        second = smoothing.update(moving, 32/30)
        self.assertGreater(first.min(), .7)
        self.assertGreater(second.min(), .9)
        smoothing.reset()
        np.testing.assert_array_equal(smoothing.update(zeros, 3.), zeros)


if __name__ == "__main__":
    unittest.main()
