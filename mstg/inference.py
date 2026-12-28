"""Inference only needs a trusted generator checkpoint."""

from pathlib import Path

import torch
from PIL import Image, ImageOps

from preprocessing.geometry import render
from preprocessing.production import production

from .data import ANGLES
from .loading import picture, tensor
from .models import MSTG
from .profiles import contract, texture_mode
from .runtime import read


def crop(im: Image.Image, size: int, box=None, prepared=False):
    if prepared:
        if box is not None or im.size != (size, size) or im.mode != "RGB":
            raise ValueError("Prepared input must be exact-size RGB without --box")
        return im.copy()
    if box is None:
        raise ValueError("Prepare with python -m preprocessing.single or supply --box")
    if size != 256:
        raise ValueError("Use prepared images for fixtures")
    return render(ImageOps.exif_transpose(im).convert("RGB"), box, production())


class Predictor:
    def __init__(self, path: Path, device="cpu"):
        checkpoint = read(path)
        self.cfg = cfg = checkpoint["config"]
        from .production import checkpoint as verify_checkpoint

        verify_checkpoint(checkpoint)
        print(
            "Inference",
            texture_mode(cfg, allow_legacy=cfg["fixture"]),
            "fixture" if cfg["fixture"] else "V5.1 C",
            checkpoint["manifest"],
        )
        self.phase = checkpoint["phase"]
        self.weights = checkpoint.get("weights")
        if checkpoint.get("kind", "production") != "production" or checkpoint.get(
            "contract", contract(cfg, self.phase)
        ) != contract(cfg, self.phase):
            raise ValueError("Expected compatible production checkpoint")
        self.manifest = checkpoint["manifest"]
        if self.phase == "estimator":
            raise ValueError("Select a generator checkpoint")
        self.device = device
        self.model = MSTG(cfg["model"], cfg["phases"][self.phase].get("condition", False))
        self.model.stg.load_state_dict(checkpoint["generator"])
        if self.model.estimator is not None:
            self.model.estimator.load_state_dict(checkpoint["estimator"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, im, angle, box=None, prepared=False):
        if angle not in ANGLES:
            raise ValueError("Choose a supported downward angle 0,15,...75")
        preview = crop(im, self.cfg["size"], box, prepared)
        x = tensor(preview)[None].to(self.device)
        outputs, d = self.model(x, angle // 15)
        stages = [picture(y[0]) for y in outputs]
        return (
            preview,
            stages,
            stages[-1] if stages else preview,
            None if d is None else d[0].tolist(),
        )
