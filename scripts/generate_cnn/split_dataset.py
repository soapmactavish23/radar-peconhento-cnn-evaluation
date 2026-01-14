import random
import shutil
from pathlib import Path

SEED = 42
TRAIN = 0.70
VAL = 0.15

CLASSES = ["coral", "jararaca", "cascavel", "surucucu"]
RAW_DIR = Path("../../data/raw")
OUT_DIR = Path("../../data/split")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def main():
    random.seed(SEED)

    for split in ["train", "val", "test"]:
        for c in CLASSES:
            (OUT_DIR / split / c).mkdir(parents=True, exist_ok=True)

    for c in CLASSES:
        files = [p for p in (RAW_DIR / c).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        random.shuffle(files)

        n = len(files)
        n_train = int(n * TRAIN)
        n_val = int(n * VAL)

        train_files = files[:n_train]
        val_files   = files[n_train:n_train + n_val]
        test_files  = files[n_train + n_val:]

        for f in train_files:
            shutil.copy2(f, OUT_DIR / "train" / c / f.name)
        for f in val_files:
            shutil.copy2(f, OUT_DIR / "val" / c / f.name)
        for f in test_files:
            shutil.copy2(f, OUT_DIR / "test" / c / f.name)

        print(f"[{c}] total={n} train={len(train_files)} val={len(val_files)} test={len(test_files)}")

if __name__ == "__main__":
    main()
