import hashlib
from pathlib import Path
from collections import defaultdict

SPLIT_DIR = Path("data/split")
CLASSES = ["coral", "jararaca", "cascavel", "surucucu"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

if __name__ == "__main__":
    hashes = defaultdict(list)

    for split in ["train", "val", "test"]:
        for c in CLASSES:
            for p in (SPLIT_DIR / split / c).iterdir():
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    hashes[file_hash(p)].append(str(p))

    leaks = {h:v for h,v in hashes.items() if len(v) > 1}

    print("Total hashes duplicados:", len(leaks))
    for k,v in list(leaks.items())[:5]:
        print(v)
