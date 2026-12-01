import unittest
import numpy as np
import torch
from shadow_pong.game import Ball, camera_paddle_position
from shadow_pong.motion import MotionModel, loss_function, retarget, synthetic


class CoreTests(unittest.TestCase):
    def test_camera_hand_can_cover_full_vertical_playfield(self):
        shoulder = np.array([.5, 0.])
        raised = camera_paddle_position(shoulder+[0, .1], shoulder, 1.5)
        lowered = camera_paddle_position(shoulder+[0, .9], shoulder, 1.5)
        middle = camera_paddle_position(shoulder+[0, .5], shoulder, 1.5)
        self.assertEqual(raised[1], 100.)
        self.assertEqual(lowered[1], 650.)
        self.assertEqual(middle[1], 375.)
        np.testing.assert_array_equal(camera_paddle_position(shoulder+[10, 10], shoulder, 1.5), [1065, 650])

    def test_calibration_centers_raised_or_lowered_neutral_hand(self):
        shoulder = np.array([.5, 0.])
        for neutral_y in [-1., -.4, .2, .9]:
            neutral = np.array([.1, neutral_y])
            middle = camera_paddle_position(shoulder+neutral, shoulder, 1.5, neutral)
            raised = camera_paddle_position(shoulder+neutral-[0, .4], shoulder, 1.5, neutral)
            lowered = camera_paddle_position(shoulder+neutral+[0, .4], shoulder, 1.5, neutral)
            self.assertAlmostEqual(middle[1], 375.)
            self.assertEqual(raised[1], 100.)
            self.assertEqual(lowered[1], 650.)

    def test_retarget_batch_and_identity(self):
        x, target = synthetic(3, 1)
        self.assertEqual(target.shape, (3, 8, 6, 2))
        points = x[:, :, :12].numpy().reshape(3, 8, 6, 2)
        np.testing.assert_allclose(retarget(points, 1), points, atol=1e-7)

    def test_models_backward(self):
        x, target = synthetic(4, 2)
        for kind in ["mlp", "gru"]:
            model = MotionModel(kind)
            prediction = model(x)
            self.assertEqual(prediction.shape, target.shape)
            loss = loss_function(prediction, target, True)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(loss_function(target, target, True).item(), 0)

    def test_hit_and_miss(self):
        ball = Ball()
        ball.position[:] = [680, 300]
        paddle = np.array([700., 300.])
        ball.update(.05, paddle, paddle)
        self.assertEqual(ball.score, 1)
        self.assertLess(ball.velocity[0], 0)
        ball.reset()
        ball.position[:] = [680, 100]
        ball.update(.05, paddle, paddle)
        self.assertEqual(ball.score, 0)

    def test_fast_paddle_sweep(self):
        ball = Ball()
        ball.position[:] = [700, 300]
        ball.update(.02, np.array([650., 300.]), np.array([800., 300.]))
        self.assertEqual(ball.score, 1)


if __name__ == "__main__":
    unittest.main()
