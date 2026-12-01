"""Speed-adaptive filtering for normalized pose coordinates."""
import numpy as np


class PoseFilter:
    def __init__(self, min_cutoff=1.5, beta=2.5):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.reset()

    def reset(self):
        self.previous_raw = None
        self.position = None
        self.velocity = None
        self.timestamp = None

    @staticmethod
    def alpha(cutoff, dt):
        return 1 - np.exp(-2 * np.pi * cutoff * dt)

    def update(self, points, timestamp):
        points = np.asarray(points, dtype=np.float32)
        if self.position is None:
            self.position = points.copy()
            self.velocity = np.zeros_like(points)
        else:
            dt = np.clip(timestamp-self.timestamp, .001, .2)
            velocity = (points-self.previous_raw)/dt
            self.velocity += self.alpha(1., dt) * (velocity-self.velocity)
            speed = np.linalg.norm(self.velocity, axis=-1, keepdims=True)
            cutoff = self.min_cutoff + self.beta * speed
            self.position += self.alpha(cutoff, dt) * (points-self.position)
        self.previous_raw = points.copy()
        self.timestamp = timestamp
        return self.position.copy()
