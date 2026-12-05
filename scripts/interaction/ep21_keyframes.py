"""Prepare the registered MASt3R keyframes on their original point-map pixel grid."""

import json
import sys
from pathlib import Path

from PIL import Image


def prepare(source, dest):
    cameras = json.loads((source / "cameras.json").read_text())
    # Main registered segment; adjacent views around each work surface aid multiview agreement.
    chosen = {105, 115, 122, 135, 145, 160, 185, 450, 465, 480, 495, 510}
    indices = [
        i for i, p in enumerate(cameras["filepaths"]) if int(Path(p).stem[1:]) in chosen
    ]
    for directory in ("images", "pointmaps"):
        (dest / directory).mkdir(parents=True, exist_ok=True)
    for i in indices:
        name = Path(cameras["filepaths"][i]).name
        pointmap = source / "pointmaps" / Path(name).with_suffix(".json")
        target = dest / "pointmaps" / pointmap.name
        if not target.exists():
            target.symlink_to(pointmap.resolve())
        with Image.open(source / "images" / name) as image:
            # MASt3R resized the long edge to 512, then centre-cropped to multiples of 16.
            image = image.resize(
                (512, round(image.height * 512 / image.width)), Image.Resampling.BICUBIC
            )
            h = image.height // 16 * 16
            y = image.height // 2 - h // 2
            image.crop((0, y, 512, y + h)).save(dest / "images" / name, quality=96)
    subset = {key: [values[i] for i in indices] for key, values in cameras.items()}
    (dest / "cameras.json").write_text(json.dumps(subset))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
