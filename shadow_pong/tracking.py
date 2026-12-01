"""Speed-adaptive filtering for normalized pose coordinates."""
import numpy as np


class PoseFilter:
    def __init__(self, min_cutoff=1.5, beta=2.5, deadband=0.):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.deadband = deadband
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
            displacement = points-self.position
            displacement = np.where(np.linalg.norm(displacement, axis=-1, keepdims=True) <= self.deadband, 0., displacement)
            self.position += self.alpha(cutoff, dt) * displacement
        self.previous_raw = points.copy()
        self.timestamp = timestamp
        return self.position.copy()


class RightArmTracker:
    """Anchor the body and calibrate scale using only the right arm."""
    def __init__(self):
        self.filter = PoseFilter(min_cutoff=.8, beta=1.2, deadband=.025)
        self.recalibrate()

    def recalibrate(self):
        self.scales = []
        self.samples = []
        self.scale = None
        self.filter.reset()

    def update(self, arm, timestamp):
        shoulder, elbow, wrist = np.asarray(arm, dtype=np.float32)
        length = np.linalg.norm(elbow-shoulder) + np.linalg.norm(wrist-elbow)
        if length < 20:
            return None
        if len(self.scales) < 20:
            self.scales.append(length/1.05)
            self.scale = float(np.median(self.scales))
        relative = np.stack([elbow-shoulder, wrist-shoulder])/self.scale
        self.samples.append(relative)
        self.samples = self.samples[-3:]
        stable = self.filter.update(np.median(self.samples, axis=0), timestamp)
        points = np.array([[-.5, 0], [.5, 0], [-.7, .6], [.5, .6], [-.6, 1.2], [.5, 1.2]], dtype=np.float32)
        points[[3, 5]] = stable + [.5, 0]
        return points
