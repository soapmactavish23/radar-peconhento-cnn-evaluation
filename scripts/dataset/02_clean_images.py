from pathlib import Path
from PIL import Image

ROOT = Path("../../data_fused/raw")
CLASSES = ["cascavel", "jararaca", "surucucu", "coral"]
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

MIN_W, MIN_H = 200, 200

def is_valid(p: Path) -> bool:
    try:
        with Image.open(p) as img:
            img.verify()
        with Image.open(p) as img:
            w, h = img.size
        return w >= MIN_W and h >= MIN_H
    except Exception:
        return False

if __name__ == "__main__":
    total = 0
    removed = 0

    for c in CLASSES:
        d = ROOT / c
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in EXTS:
                total += 1
                if not is_valid(p):
                    p.unlink(missing_ok=True)
                    removed += 1

    print(f"Total verificado: {total}")
    print(f"Removidas (corrompidas/pequenas): {removed}")
