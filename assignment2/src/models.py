"""Wrappers for MediaPipe Pose, Keypoint R-CNN and ResNet-18 extraction."""

import numpy as np, torch, torchvision
import mediapipe as mp
from torchvision import transforms as T
from .config import SEED, MAX_PEOPLE, SCORE_THR


def calculate_angle(a, b, c):
    """Angle in degrees at point b between a and c (as in Pipeline 1)."""
    a, b, c = map(np.array, (a, b, c))
    rad = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(
        a[1] - b[1], a[0] - b[0]
    )
    # Fold into 0-180 degrees: the angle is unsigned.
    ang = abs(rad * 180.0 / np.pi)
    return 360.0 - ang if ang > 180.0 else ang


class MediaPipeExtractor:
    """MediaPipe Pose (static images): 33 landmarks (x, y, visibility) + left
    shoulder-hip-knee angle."""

    def __init__(self):
        """Create the Pose model."""
        # static_image_mode: treat every frame on its own (no tracking).
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=True, min_detection_confidence=0.5
        )

    def __call__(self, rgb):
        """Return (landmarks (33,3) or NaN, angle or NaN)."""
        # No person found: return NaN so the frame is dropped later.
        r = self.pose.process(rgb)
        if not r.pose_landmarks:
            return np.full((33, 3), np.nan, np.float32), np.nan
        lm = np.array(
            [[p.x, p.y, p.visibility] for p in r.pose_landmarks.landmark],
            np.float32,
        )
        # Landmarks used by the angle: left shoulder, left hip, left knee.
        L = mp.solutions.pose.PoseLandmark
        ang = calculate_angle(
            lm[L.LEFT_SHOULDER.value, :2],
            lm[L.LEFT_HIP.value, :2],
            lm[L.LEFT_KNEE.value, :2],
        )
        return lm, ang


class KeypointRCNN:
    """torchvision Keypoint R-CNN (COCO); keeps ALL people with score >
    SCORE_THR, padded to MAX_PEOPLE."""

    def __init__(self, device="cpu"):
        """Load pretrained weights."""
        self.device = device
        self.m = (
            torchvision.models.detection.keypointrcnn_resnet50_fpn(
                weights="DEFAULT"
            )
            .eval()
            .to(device)
        )

    @torch.no_grad()
    def __call__(self, rgb):
        """Return (kp (P,17,3) normalized x,y + keypoint score, box_scores (P,),
        n_people); NaN padded."""
        # Image -> float tensor in [0, 1], as torchvision expects.
        h, w = rgb.shape[:2]
        x = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .float()
            .div(255)
            .to(self.device)
        )
        o = self.m([x])[0]
        # Keep confident people only, at most MAX_PEOPLE.
        keep = (o["scores"] > SCORE_THR).nonzero().flatten()[:MAX_PEOPLE]
        # Pad with NaN so every frame has the same array shape.
        kp = np.full((MAX_PEOPLE, 17, 3), np.nan, np.float32)
        sc = np.full(MAX_PEOPLE, np.nan, np.float32)
        for j, k in enumerate(keep.tolist()):
            p = o["keypoints"][k].cpu().numpy()
            s = o["keypoints_scores"][k].cpu().numpy()
            # Store positions as fractions of the image width and height.
            kp[j, :, 0] = p[:, 0] / w
            kp[j, :, 1] = p[:, 1] / h
            kp[j, :, 2] = s
            sc[j] = o["scores"][k].item()
        return kp, sc, len(keep)


class ResNetFeatures:
    """Frozen ResNet-18 -> 512-d features, 224x224 resize + ImageNet
    normalization."""

    def __init__(self, pretrained=True, device="cpu"):
        """Build ResNet-18 with ImageNet weights, or random weights under a
        fixed seed."""
        # Fixed seed: the random-weight network is the same on every run.
        torch.manual_seed(SEED)
        m = torchvision.models.resnet18(
            weights="IMAGENET1K_V1" if pretrained else None
        )
        # Drop the 1000-class layer: the output is the 512 pooled features.
        m.fc = torch.nn.Identity()
        self.m = m.eval().to(device)
        self.device = device
        self.tf = T.Compose(
            [
                T.ToPILImage(),
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    @torch.no_grad()
    def __call__(self, rgb):
        """Return a (512,) float32 feature vector."""
        return (
            self.m(self.tf(rgb)[None].to(self.device))[0]
            .cpu()
            .numpy()
            .astype(np.float32)
        )
