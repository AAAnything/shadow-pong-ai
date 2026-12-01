"""Render an upper-body silhouette from shoulder, elbow and wrist controls."""
import cv2
import numpy as np


def draw_avatar(image, joints, paddle):
    points = np.asarray(joints, dtype=np.float32).copy()
    points[5] = paddle
    center = points[:2].mean(axis=0)
    width = float(np.clip(np.linalg.norm(points[1]-points[0]), 85, 210))
    radius = max(8, int(width*.105))
    fill = (112, 101, 84)
    outline = (157, 141, 113)

    def pixel(point):
        return tuple(np.rint(point).astype(int))

    def limb(start, end, thickness, color):
        cv2.line(image, pixel(start), pixel(end), color, thickness*2, cv2.LINE_AA)
        cv2.circle(image, pixel(start), thickness, color, -1, cv2.LINE_AA)
        cv2.circle(image, pixel(end), thickness, color, -1, cv2.LINE_AA)

    # Only the arms are tracked. Head and torso are decorative geometry attached
    # to the shoulder center, so they do not imply additional pose measurements.
    waist_y = center[1] + width*1.15
    torso = np.array([
        points[0] + [-radius*.25, 0],
        points[1] + [radius*.25, 0],
        center + [width*.33, width*1.1],
        center + [-width*.33, width*1.1],
    ], dtype=np.int32)
    cv2.fillConvexPoly(image, torso, fill, cv2.LINE_AA)
    cv2.ellipse(image, pixel([center[0], waist_y]), (int(width*.33), int(width*.14)), 0, 0, 360, fill, -1, cv2.LINE_AA)
    neck = center + [0, -width*.23]
    limb(center, neck, int(width*.1), fill)
    head = center + [0, -width*.49]
    cv2.ellipse(image, pixel(head), (int(width*.205), int(width*.25)), 0, 0, 360, outline, -1, cv2.LINE_AA)
    cv2.ellipse(image, pixel(head), (int(width*.205)-2, int(width*.25)-2), 0, 0, 360, fill, -1, cv2.LINE_AA)

    for shoulder, elbow, wrist in [(0, 2, 4), (1, 3, 5)]:
        limb(points[shoulder], points[elbow], radius+2, outline)
        limb(points[elbow], points[wrist], radius, outline)
        limb(points[shoulder], points[elbow], radius, fill)
        limb(points[elbow], points[wrist], radius-2, fill)
        cv2.circle(image, pixel(points[wrist]), radius, fill, -1, cv2.LINE_AA)

    cv2.rectangle(image, pixel(paddle-[8, 52]), pixel(paddle+[8, 52]), (130, 230, 90), -1)
