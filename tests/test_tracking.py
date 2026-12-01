import unittest
import numpy as np
from shadow_pong.tracking import PoseFilter


class FilterTests(unittest.TestCase):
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
