import argparse
from collections import deque
import time

import cv2
import numpy as np
from .motion import retarget

WIDTH, HEIGHT = 1100, 720
# One shoulder-width of wrist motion becomes this many pixels. 150 left the
# paddle in a short band while the ball used the full table.
POSE_SCALE = 340.0
POSE_ORIGIN = np.array([620.0, 130.0])
PLAY_ORIGIN = np.array([28.0, 58.0])
PLAY_SPAN = np.array([WIDTH - 56.0, HEIGHT - 100.0])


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
    parser.add_argument("--frames", type=int, default=0, help="Close after N frames for a GUI smoke check")
    args = parser.parse_args()
    if not .8 <= args.ratio <= 1.3:
        parser.error("ratio must be between 0.8 and 1.3")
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
    ball = Ball()
    previous = None
    last_points = None
    last_hand = 5
    missed = 0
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
            points[5] = (mouse - POSE_ORIGIN) / POSE_SCALE
            preview = None
            pose_status = ""
            hand_index = 5
            if camera:
                seen, hand_index, preview, pose_status = camera.read()
                if seen is None and last_points is not None and missed < 6:
                    missed += 1
                    points = last_points
                    hand_index = last_hand
                else:
                    points = seen
                    if seen is not None:
                        missed = 0
                        last_points = seen
                        last_hand = hand_index
            tracked = points is not None
            if tracked:
                if camera:
                    screen = points * PLAY_SPAN + PLAY_ORIGIN
                else:
                    history.append(np.r_[points.flatten(), args.ratio].astype(np.float32))
                    if model:
                        import torch
                        inputs = np.stack([history[0]]*(8-len(history)) + list(history))
                        with torch.no_grad():
                            output = model(torch.from_numpy(inputs)[None])[0, -1].numpy()
                    else:
                        output = retarget(points, args.ratio)
                    screen = output * POSE_SCALE + POSE_ORIGIN
                paddle = np.clip(screen[hand_index], [28, 70], [WIDTH - 28, HEIGHT - 42])
                if previous is None:
                    previous = paddle.copy()
                if not paused:
                    ball.update(dt, paddle, previous)
                previous = paddle.copy()
                for a, b in [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]:
                    cv2.line(image, tuple(screen[a].astype(int)), tuple(screen[b].astype(int)), (210, 205, 195), 12, cv2.LINE_AA)
                cv2.rectangle(image, tuple((paddle-[8, 52]).astype(int)), tuple((paddle+[8, 52]).astype(int)), (130, 230, 90), -1)
            else:
                history.clear()
                previous = None
            cv2.line(image, (20, 65), (20, HEIGHT-15), (100, 180, 230), 6)
            cv2.circle(image, tuple(ball.position.astype(int)), 12, (90, 210, 255), -1, cv2.LINE_AA)
            mode = model.kind.upper() if model else "RULE"
            if not tracked and pose_status == "hands_out":
                status = "MOVE BACK - show a hand"
            elif not tracked:
                status = "TRACKING LOST - paused"
            elif paused:
                status = "PAUSED"
            else:
                status = "PLAY"
            if preview is not None:
                image[48:48 + preview.shape[0], 24:24 + preview.shape[1]] = preview
            cv2.putText(image, f"SHADOW PONG   {ball.score} hits   {mode}   {status}", (35, 36), cv2.FONT_HERSHEY_SIMPLEX, .7, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(image, "Hand in the preview moves the paddle to the same spot | SPACE pause | R reset | ESC exit", (40, HEIGHT-20), cv2.FONT_HERSHEY_SIMPLEX, .5, (175, 175, 175), 1, cv2.LINE_AA)
            cv2.imshow(window, image)
            frames += 1
            key = cv2.waitKey(1) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1 or (args.frames and frames >= args.frames):
                break
            if key == ord("r"):
                ball.reset()
            if key == 32:
                paused = not paused
    finally:
        if camera:
            camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
