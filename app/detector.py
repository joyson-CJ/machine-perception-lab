"""YOLO11s-OBB (DOTA-v1.0) object detector, CPU-only, via ONNX Runtime.

Same model and thresholds as X-AnyLabeling's "YOLO11s_obb (DOTA-v1.0)".
Returns rotated boxes: (class_name, score, cx, cy, w, h, angle_radians).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

CLASSES = [
    "plane", "ship", "storage tank", "baseball diamond", "tennis court",
    "basketball court", "ground track field", "harbor", "bridge",
    "large vehicle", "small vehicle", "helicopter", "roundabout",
    "soccer ball field", "swimming pool",
]

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "..", "models", "yolo11s-obb.onnx")


@dataclass
class Detection:
    label: str
    score: float
    cx: float
    cy: float
    w: float
    h: float
    angle: float  # radians

    def corners(self):
        c, s = math.cos(self.angle), math.sin(self.angle)
        pts = []
        for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x = dx * self.w / 2
            y = dy * self.h / 2
            pts.append((self.cx + x * c - y * s, self.cy + x * s + y * c))
        return pts


def _letterbox(img: np.ndarray, size: int):
    """img: HxWx3 uint8 RGB -> padded size x size, plus scale & pad."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    from PIL import Image
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    out = np.full((size, size, 3), 114, np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out, r, left, top


def _probiou_nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float):
    """Rotated NMS using covariance (ProbIoU) like Ultralytics."""
    order = scores.argsort()[::-1]
    boxes = boxes[order]
    a, b, c = _covariance(boxes)
    n = len(boxes)
    keep = []
    suppressed = np.zeros(n, bool)
    x, y = boxes[:, 0], boxes[:, 1]
    eps = 1e-7
    for i in range(n):
        if suppressed[i]:
            continue
        keep.append(order[i])
        j = np.arange(i + 1, n)
        j = j[~suppressed[j]]
        if len(j) == 0:
            continue
        a1, b1, c1 = a[i], b[i], c[i]
        a2, b2, c2 = a[j], b[j], c[j]
        dx, dy = x[i] - x[j], y[i] - y[j]
        t1 = ((a1 + a2) * dy ** 2 + (b1 + b2) * dx ** 2) / ((a1 + a2) * (b1 + b2) - (c1 + c2) ** 2 + eps) * 0.25
        t2 = ((c1 + c2) * (x[j] - x[i]) * dy) / ((a1 + a2) * (b1 + b2) - (c1 + c2) ** 2 + eps) * 0.5
        t3 = np.log(((a1 + a2) * (b1 + b2) - (c1 + c2) ** 2)
                    / (4 * np.sqrt(np.clip(a1 * b1 - c1 ** 2, 0, None) * np.clip(a2 * b2 - c2 ** 2, 0, None)) + eps) + eps) * 0.5
        bd = np.clip(t1 + t2 + t3, eps, 100.0)
        hd = np.sqrt(1.0 - np.exp(-bd) + eps)
        iou = 1 - hd
        suppressed[j[iou > iou_thr]] = True
    return np.array(keep, int)


def _covariance(boxes):
    w, h, r = boxes[:, 2], boxes[:, 3], boxes[:, 4]
    a, b = w ** 2 / 12, h ** 2 / 12
    cos, sin = np.cos(r), np.sin(r)
    return a * cos ** 2 + b * sin ** 2, a * sin ** 2 + b * cos ** 2, (a - b) * cos * sin


class Detector:
    def __init__(self, model_path: str = DEFAULT_MODEL, conf: float = 0.25, iou: float = 0.7):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(os.path.abspath(model_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.size = self.sess.get_inputs()[0].shape[2]
        self.conf = conf
        self.iou = iou

    def __call__(self, rgb: np.ndarray, conf: float | None = None, heat: bool = False):
        """Detect objects. With heat=True returns (detections, plane_heatmap HxW in 0..1)."""
        conf = self.conf if conf is None else conf
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, -1)
        rgb = np.ascontiguousarray(rgb[..., :3])
        img, r, left, top = _letterbox(rgb, self.size)
        x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        raw = self.sess.run(None, {self.input_name: x})[0][0]  # (4+nc+1, N)
        dets = self._decode(raw.T, conf, r, left, top)
        if not heat:
            return dets
        return dets, self._heatmap(raw[4], r, left, top, rgb.shape[:2])

    def _heatmap(self, plane_scores, r, left, top, hw):
        """Per-location 'plane' score from all three detection scales, in image coordinates."""
        from PIL import Image
        maps, i = [], 0
        for stride in (8, 16, 32):
            g = self.size // stride
            m = plane_scores[i:i + g * g].reshape(g, g).astype(np.float32)
            i += g * g
            maps.append(np.asarray(Image.fromarray(m, mode="F").resize((self.size, self.size), Image.BILINEAR)))
        h = np.max(maps, 0)
        H, W = hw
        nh, nw = int(round(H * r)), int(round(W * r))
        h = h[top:top + nh, left:left + nw]
        return np.asarray(Image.fromarray(h, mode="F").resize((W, H), Image.BILINEAR)).clip(0, 1)

    def _decode(self, out, conf, r, left, top):
        nc = len(CLASSES)
        cls_scores = out[:, 4:4 + nc]
        cls = cls_scores.argmax(1)
        score = cls_scores.max(1)
        m = score > conf
        if not m.any():
            return []
        boxes = np.concatenate([out[m, :4], out[m, 4 + nc:4 + nc + 1]], 1)
        score, cls = score[m], cls[m]
        keep = _probiou_nms(boxes, score, self.iou)
        dets = []
        for k in keep:
            cx, cy, w, h, a = boxes[k]
            dets.append(Detection(CLASSES[cls[k]], float(score[k]),
                                  float((cx - left) / r), float((cy - top) / r),
                                  float(w / r), float(h / r), float(a)))
        dets.sort(key=lambda d: -d.score)
        return dets


if __name__ == "__main__":  # quick CLI: python detector.py image.png
    import sys
    import time
    from PIL import Image
    det = Detector()
    for p in sys.argv[1:]:
        im = np.asarray(Image.open(p).convert("RGB"))
        t = time.time()
        d = det(im)
        print(f"{os.path.basename(p)}: {len(d)} objects in {time.time() - t:.2f}s ->",
              ", ".join(f"{x.label} {x.score:.2f}" for x in d[:8]))
