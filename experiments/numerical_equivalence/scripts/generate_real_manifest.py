"""Inventory the local real-image pilot without modifying its photographs."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))


def main():
    labels = PROTOCOL["labels"]
    total = PROTOCOL["real_images_planned"]
    if total % len(labels):
        raise ValueError("Protocol is not balanced")
    folder = ROOT / "fixtures" / "real"
    if {p.name for p in folder.iterdir()} != set(labels):
        raise ValueError("Unexpected entries in real fixture directory")
    records, hashes, ids = [], set(), set()
    for label in labels:
        paths = sorted((folder / label).iterdir())
        if len(paths) != total // len(labels):
            raise ValueError(f"Unexpected file count for {label}: {len(paths)}")
        for path in paths:
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Not a regular image: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate SHA-256: {path}")
            hashes.add(digest)
            image_id = f"real_{label}_{digest}"
            if image_id in ids:
                raise ValueError("Duplicate image ID")
            ids.add(image_id)
            with Image.open(path) as image:
                fmt, mode = image.format, image.mode
                width, height = image.size
                orientation = image.getexif().get(274, 1)
                if orientation not in range(1, 9):
                    raise ValueError(f"Invalid EXIF orientation: {path}")
                image.load()
            match = re.fullmatch(r"(\d+)_(\d+)", path.stem)
            records.append({
                "id": image_id, "path": path.relative_to(ROOT).as_posix(),
                "sha256": digest, "reference_label": label,
                "original_filename": path.name, "source": "dataset/test",
                "mode": mode, "width": width, "height": height,
                "exif_orientation": orientation, "format": fmt,
                "filename_observation_id": match.group(1) if match else None,
            })
    groups = Counter(r["filename_observation_id"] for r in records
                     if r["filename_observation_id"] is not None)
    manifest = {
        "pillow": pillow_version, "selection": "manual replacement pilot sample",
        "provenance": "User-reported dataset/test; labels from folders, not independently verified",
        "repeated_filename_observation_ids": {k: v for k, v in groups.items() if v > 1},
        "images": records,
    }
    target = ROOT / "manifests" / "real.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Generated {len(records)} real fixtures: {target}")
    print("Repeated filename observation IDs:", manifest["repeated_filename_observation_ids"])


if __name__ == "__main__":
    main()
