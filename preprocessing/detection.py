"""Pinned ONNX detectors. Boxes are xyxy in oriented source pixels."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from mstg.data import digest


def restore(boxes, width, height, resized):
    boxes = boxes * np.array([width / resized[0], height / resized[1]] * 2)
    return np.clip(boxes, 0, [width, height] * 2)


def decode(name, out, size):
    centers = []
    for stride in (8, 16, 32):
        grid = np.indices((size // stride,) * 2)[::-1].reshape(2, -1).T
        centers.append(np.repeat(grid, 2, axis=0).astype(np.float32) * stride)
    if name == "scrfd":
        scores = np.concatenate(out[:3]).reshape(-1)
        boxes = []
        for c, stride, dist in zip(centers, (8, 16, 32), out[3:6], strict=True):
            d = dist.reshape(-1, 4) * stride
            if len(d) != len(c):
                raise ValueError("Unexpected SCRFD anchor count")
            boxes.append(np.column_stack((c - d[:, :2], c + d[:, 2:])))
        return np.concatenate(boxes), scores
    loc, conf = out[0][0], out[1][0]
    priors = np.concatenate(
        [np.tile([s, s * 2], len(c) // 2) for s, c in zip((16, 64, 256), centers)]
    )[:, None]
    xy = np.concatenate([c + s / 2 for c, s in zip(centers, (8, 16, 32))])
    xy += loc[:, :2] * 0.1 * priors
    half = priors * np.exp(loc[:, 2:] * 0.2) / 2
    return np.column_stack((xy - half, xy + half)), conf[:, 1]


class Detectors:
    def __init__(self, cfg, device="cpu"):
        import onnxruntime as ort

        self.cfg = cfg
        self.nets = {}
        self.provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        if self.provider not in ort.get_available_providers():
            raise ValueError(f"Missing {self.provider}")
        opts = ort.SessionOptions()
        # Dynamic 1024 retry exceeds the model's static 640 output annotations.
        # Check runtime shapes in decode instead.
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 3
        for name, (filename, checksum) in cfg["models"].items():
            path = Path(__file__).parent / "models" / filename
            if name not in ("scrfd", "retina") or digest(path) != checksum:
                raise ValueError(f"Invalid detector or checksum for {name}")
            net = ort.InferenceSession(str(path), opts, providers=[self.provider])
            if net.get_providers()[0] != self.provider:
                raise RuntimeError("Provider unavailable")
            self.nets[name] = net
        cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.haar = cv2.CascadeClassifier(str(cascade))
        self.identity = [ort.__version__, cv2.__version__, self.provider, digest(cascade)]

    def infer(self, name, rgb, size):
        if name == "haar":
            gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            boxes, _, scores = self.haar.detectMultiScale3(
                gray, 1.1, 5, minSize=(40, 40), outputRejectLevels=True
            )
            return [
                {"box": [int(x), int(y), int(x + w), int(y + h)], "score": float(p)}
                for (x, y, w, h), p in zip(boxes, scores)
            ]
        h, w = rgb.shape[:2]
        ratio = size / max(h, w)
        dims = max(1, round(w * ratio)), max(1, round(h * ratio))
        canvas = np.zeros((size, size, 3), np.float32)
        canvas[: dims[1], : dims[0]] = cv2.resize(rgb, dims)
        if name == "scrfd":
            image = (canvas - 127.5) / 128
        else:
            image = canvas[:, :, ::-1] - np.array([104, 117, 123], np.float32)
        net = self.nets[name]
        blob = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        boxes, scores = decode(name, net.run(None, {net.get_inputs()[0].name: blob}), size)
        if not (np.isfinite(boxes).all() and np.isfinite(scores).all()):
            raise ValueError("Nonfinite detector output")
        keep = scores >= self.cfg["threshold"]
        boxes = restore(boxes[keep], w, h, dims)
        scores = scores[keep]
        rect = boxes.copy()
        rect[:, 2:] -= boxes[:, :2]
        valid = (rect[:, 2:] > 1).all(1)
        inds = cv2.dnn.NMSBoxes(
            rect[valid].tolist(), scores[valid].tolist(), self.cfg["threshold"], self.cfg["nms"]
        )
        return [
            {"box": boxes[valid][i].tolist(), "score": float(scores[valid][i])}
            for i in np.asarray(inds).flatten()
        ]

    def __call__(self, image):
        result = {}
        rgb = np.asarray(image)
        for name in [*self.nets, "haar"]:
            start = perf_counter()
            size = 0 if name == "haar" else self.cfg["input"]
            hits = self.infer(name, rgb, size)
            initial = len(hits)
            if name != "haar" and not hits and self.cfg["retry"]:
                size = self.cfg["retry"]
                hits = self.infer(name, rgb, size)
            result[name] = {
                "hits": hits,
                "initial": initial,
                "size": size,
                "ms": round((perf_counter() - start) * 1000, 2),
            }
        return result
