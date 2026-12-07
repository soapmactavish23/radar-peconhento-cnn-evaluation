"""Generate deterministic synthetic fixtures and their SHA-256 manifest."""
import hashlib
import json
import random
from pathlib import Path

from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))


def main():
    rng = random.Random(PROTOCOL["seed"])
    folder = ROOT / "fixtures" / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    cases = [
        ("rgb_gradient", "RGB", 257, 193, 1, "PNG"),
        ("rgb_portrait", "RGB", 193, 257, 1, "PNG"),
        ("rgb_square", "RGB", 224, 224, 1, "PNG"),
        ("rgb_checker", "RGB", 321, 319, 1, "PNG"),
        ("rgb_noise", "RGB", 97, 61, 1, "PNG"),
        ("rgb_small", "RGB", 3, 5, 1, "PNG"),
        ("rgb_wide", "RGB", 641, 113, 1, "PNG"),
        ("rgb_tall", "RGB", 113, 641, 1, "PNG"),
        ("gray", "L", 129, 97, 1, "PNG"),
        ("rgba", "RGBA", 131, 99, 1, "PNG"),
        ("rgba_small", "RGBA", 7, 9, 1, "PNG"),
        ("gray_alpha", "LA", 83, 117, 1, "PNG"),
    ] + [(f"exif_{o}", "RGB", 173, 119, o, "JPEG") for o in range(1, 9)]
    assert len(cases) == PROTOCOL["synthetic_images"]
    records = []
    for name, mode, w, h, orientation, fmt in cases:
        image = Image.new(mode, (w, h))
        pixels = []
        for y in range(h):
            for x in range(w):
                r, g, b = (x * 7 + y * 3) % 256, (y * 11) % 256, (x * 13 + y * 5) % 256
                if name == "rgb_checker":
                    r, g, b = ((255, 0, 17) if (x // 5 + y // 7) % 2 else (0, 255, 239))
                elif name == "rgb_noise":
                    r, g, b = (rng.randrange(256) for _ in range(3))
                alpha = (x * 19 + y * 23) % 256
                pixels.append({"RGB": (r, g, b), "RGBA": (r, g, b, alpha),
                               "L": r, "LA": (r, alpha)}[mode])
        image.putdata(pixels)
        path = folder / (name + (".jpg" if fmt == "JPEG" else ".png"))
        if fmt == "JPEG":
            exif = Image.Exif()
            exif[274] = orientation
            image.save(path, format=fmt, quality=95, subsampling=0, optimize=False,
                       progressive=False, exif=exif)
        else:
            image.save(path, format=fmt, compress_level=9)
        records.append({"id": name, "path": path.relative_to(ROOT).as_posix(),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "mode": mode, "width": w, "height": h,
                        "exif_orientation": orientation, "format": fmt})
    manifest = {"seed": PROTOCOL["seed"], "pillow": pillow_version, "images": records}
    target = ROOT / "manifests" / "synthetic.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(records)} fixtures: {target}")


if __name__ == "__main__":
    main()
