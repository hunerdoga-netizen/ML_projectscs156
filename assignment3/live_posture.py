"""Live tango posture check from the webcam (press q to quit).

Stand side-on to the camera. The script measures how far your torso leans
from vertical (+ = forward) with the signed trunk lean of the notebook,
compares it with the H2 threshold and colours the frame border.
"""
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

# Cut point of heuristic H2, learned on all good/arch frames (notebook, Section
# 7.3): a trunk lean above this many degrees counts as "not good".
LEAN_NOT_GOOD_ABOVE = 3.4
SMOOTH_FRAMES = 10      # average over ~1/3 second so the label doesn't flicker

pose = mp.solutions.pose.Pose(model_complexity=1)
draw = mp.solutions.drawing_utils
camera = cv2.VideoCapture(0)
recent_leans = deque(maxlen=SMOOTH_FRAMES)


def point(landmarks, index, width, height):
    """Landmark position in pixels."""
    p = landmarks[index]
    return np.array([p.x * width, p.y * height])


def hip_angle(shoulder, hip, knee):
    """Angle at the hip between shoulder and knee (Pipeline 1 feature)."""
    u, v = shoulder - hip, knee - hip
    cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


while True:
    ok, frame = camera.read()
    if not ok:
        break
    height, width = frame.shape[:2]
    result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    status, colour = "No one in frame", (150, 150, 150)
    lm = result.pose_landmarks.landmark if result.pose_landmarks else None
    # MediaPipe guesses landmarks it cannot see, so check shoulders, hips and
    # the left knee are really visible before measuring anything.
    visible = lm is not None and all(
        lm[i].visibility > 0.5
        and 0 <= lm[i].x <= 1
        and 0 <= lm[i].y <= 1
        for i in (11, 12, 23, 24, 25)
    )
    if lm is not None and not visible:
        status = "Step back - show shoulders, hips and knees"
        recent_leans.clear()

    if visible:
        shoulders = (point(lm, 11, width, height) + point(lm, 12, width, height)) / 2
        hips = (point(lm, 23, width, height) + point(lm, 24, width, height)) / 2
        nose = point(lm, 0, width, height)

        # Which way am I facing? The nose sits ahead of the hips.
        facing = 1 if nose[0] > hips[0] else -1
        torso = shoulders - hips
        # Signed lean from vertical: + = forward (slouch), - = back (arch)
        lean = np.degrees(np.arctan2(torso[0] * facing, -torso[1]))
        recent_leans.append(lean)
        smooth_lean = np.mean(recent_leans)

        angle = hip_angle(
            point(lm, 11, width, height),
            point(lm, 23, width, height),
            point(lm, 25, width, height),
        )

        if smooth_lean > LEAN_NOT_GOOD_ABOVE:
            status, colour = "Not good - lift your chest", (0, 0, 255)
        else:
            status, colour = "Good axis!", (0, 200, 0)

        draw.draw_landmarks(
            frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
        )
        cv2.putText(
            frame,
            f"lean {smooth_lean:+.0f} deg   hip angle {angle:.0f} deg",
            (20, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

    cv2.rectangle(frame, (0, 0), (width - 1, height - 1), colour, 14)
    cv2.putText(frame, status, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 3)
    cv2.imshow("Tango posture check (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
