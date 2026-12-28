"""Prepare a known-angle image in the detector environment."""

import argparse
from pathlib import Path

from PIL import Image

from .detection import Detectors
from .geometry import single_image
from .production import production


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--angle", type=int, choices=range(0, 76, 15), required=True)
    parser.add_argument("--box", type=int, nargs=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = production()
    print("V5.1 Configuration C", cfg["framing"], args.angle)
    with Image.open(args.image) as im:
        tile = single_image(im, args.angle, cfg, None if args.box else Detectors(cfg), args.box)
    with args.output.open("xb") as stream:
        tile.save(stream, "PNG")


if __name__ == "__main__":
    main()
