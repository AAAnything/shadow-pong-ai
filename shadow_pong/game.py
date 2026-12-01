import argparse
from collections import deque
import time

import cv2
import numpy as np
from .motion import retarget
from .avatar import draw_avatar

WIDTH, HEIGHT = 1100, 720


def camera_paddle_position(wrist, shoulder, sensitivity, neutral=(0., .5)):
    # Center the playfield on the user's calibrated, comfortable hand position.
    relative = np.asarray(wrist)-np.asarray(shoulder)
    fraction = np.clip(.5 + (relative-neutral)/[1.6, 1.]*sensitivity, 0., 1.)
    return np.array([500., 100.]) + fraction * [WIDTH-535., HEIGHT-170.]


class Ball:
    def __init__(self):
        self.reset()

    def reset(self):
        self.position = np.array([160., 280.])
        self.velocity = np.array([320., 95.])
        self.score = 0

    def update(self, dt, paddle, previous):
        # Substeps cover fast ball movement and the entire paddle sweep.
        steps = max(1, int(np.linalg.norm(paddle-previous)/8), int(np.linalg.norm(self.velocity)*dt/8))
        for step in range(steps):
            old = self.position.copy()
            old_paddle = previous + (paddle-previous)*step/steps
            current = previous + (paddle-previous)*(step+1)/steps
            self.position += self.velocity * dt/steps
            if self.position[1] < 70 or self.position[1] > HEIGHT-25:
                self.position[1] = np.clip(self.position[1], 70, HEIGHT-25)
                self.velocity[1] *= -1
            if self.position[0] < 28:
                self.position[0] = 28
                self.velocity[0] = abs(self.velocity[0])
            before = old[0] + 12 - old_paddle[0]
            after = self.position[0] + 12 - current[0]
            if self.velocity[0] > 0 and before <= 0 <= after:
                fraction = -before/max(after-before, 1e-8)
                collision_y = old[1] + (self.position[1]-old[1])*fraction
                paddle_y = old_paddle[1] + (current[1]-old_paddle[1])*fraction
                if abs(collision_y-paddle_y) < 64:
                    self.position[0] = current[0]-13
                    self.velocity[0] = -min(abs(self.velocity[0])*1.03, 650)
                    self.velocity[1] = float(np.clip((collision_y-paddle_y)*5, -350, 350))
                    self.score += 1
            if self.position[0] > WIDTH+20:
                self.reset()
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--ratio", type=float, default=1.)
    parser.add_argument("--sensitivity", type=float, default=1.5, help="Camera motion gain, from 0.5 to 3.0")
    parser.add_argument("--frames", type=int, default=0, help="Close after N frames for a GUI smoke check")
    args = parser.parse_args()
    if not .8 <= args.ratio <= 1.3:
        parser.error("ratio must be between 0.8 and 1.3")
    if not .5 <= args.sensitivity <= 3.:
        parser.error("sensitivity must be between 0.5 and 3.0")
    model = None
    if args.checkpoint:
        from .motion import load_model
        model = load_model(args.checkpoint)
    camera = None
    if args.camera is not None:
        from .camera import CameraPose
        camera = CameraPose(args.camera)
    window = "Shadow Pong"
    mouse = np.array([850., 350.])
    history = deque(maxlen=8)
    neutral_samples = []
    neutral = np.array([0., .5])
    ball = Ball()
    previous = None
    last_time = time.perf_counter()
    paused = False
    frames = 0
    try:
        cv2.namedWindow(window)
        def on_mouse(event, x, y, flags, param):
            mouse[:] = [x, y]
        cv2.setMouseCallback(window, on_mouse)
        while True:
            now = time.perf_counter()
            dt = min(now-last_time, .05)
            last_time = now
            image = np.full((HEIGHT, WIDTH, 3), (28, 22, 18), dtype=np.uint8)
            points = np.array([[-.5, 0], [.5, 0], [-.8, .5], [.8, .5], [-1, 1], [1, 1]], np.float32)
            points[5] = (mouse-[790, 260])/150
            if camera:
                points = camera.read()
            tracked = points is not None
            calibrating = camera is not None and (len(camera.arm_tracker.scales) < 20 or len(neutral_samples) < 20)
            if tracked:
                history.append(np.r_[points.flatten(), args.ratio].astype(np.float32))
                if model:
                    import torch
                    inputs = np.stack([history[0]]*(8-len(history)) + list(history))
                    with torch.no_grad():
                        output = model(torch.from_numpy(inputs)[None])[0, -1].numpy()
                else:
                    output = retarget(points, args.ratio)
                screen = output*150 + [790, 260]
                # Keep the idle arm and torso fixed, including learned-model mode.
                screen[[0, 1, 2, 4]] = np.array([[-.5, 0], [.5, 0], [-.7, .6], [-.6, 1.2]])*150 + [790, 260]
                if camera:
                    screen[[3, 5]] = screen[1] + (output[[3, 5]]-output[1])*150*args.sensitivity
                paddle = np.clip(screen[5], [500, 100], [WIDTH-35, HEIGHT-70])
                if camera:
                    if len(neutral_samples) < 20:
                        neutral_samples.append((output[5]-output[1]).copy())
                        neutral = np.median(neutral_samples, axis=0)
                    paddle = camera_paddle_position(output[5], output[1], args.sensitivity, neutral)
                if previous is None:
                    previous = paddle.copy()
                if not paused and not calibrating:
                    ball.update(dt, paddle, previous)
                previous = paddle.copy()
                draw_avatar(image, screen, paddle)
            else:
                history.clear()
                previous = None
            cv2.line(image, (20, 65), (20, HEIGHT-15), (100, 180, 230), 6)
            cv2.circle(image, tuple(ball.position.astype(int)), 12, (90, 210, 255), -1, cv2.LINE_AA)
            mode = model.kind.upper() if model else "RULE"
            status = "TRACKING LOST - paused" if not tracked else "CALIBRATING - comfortable hand position" if calibrating else "PAUSED" if paused else "PLAY"
            gain = f"   Gain {args.sensitivity:.1f}x" if camera else ""
            cv2.putText(image, f"SHADOW PONG   {ball.score} hits   {mode}   {status}{gain}", (35, 36), cv2.FONT_HERSHEY_SIMPLEX, .7, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(image, "Right hand | +/- sensitivity | C calibrate | SPACE pause | R reset | ESC exit", (40, HEIGHT-20), cv2.FONT_HERSHEY_SIMPLEX, .55, (175, 175, 175), 1, cv2.LINE_AA)
            cv2.imshow(window, image)
            frames += 1
            key = cv2.waitKey(1) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1 or (args.frames and frames >= args.frames):
                break
            if key == ord("r"):
                ball.reset()
            if camera and key in (ord("+"), ord("="), ord("-")):
                change = -.1 if key == ord("-") else .1
                args.sensitivity = float(np.clip(round(args.sensitivity+change, 1), .5, 3.))
                previous = None
            if key == ord("c") and camera:
                camera.arm_tracker.recalibrate()
                history.clear()
                neutral_samples.clear()
                previous = None
            if key == 32:
                paused = not paused
    finally:
        if camera:
            camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
