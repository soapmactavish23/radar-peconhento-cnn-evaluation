import random
import shutil
from pathlib import Path

RANDOM_SEED = 42
TRAIN = 0.70
VAL = 0.15
TEST = 0.15

CLASSES = ["coral", "jararaca", "cascavel", "surucucu"]

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/split")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def ensure_dirs():
    for split in ["train", "val", "test"]:
        for c in CLASSES:
            (OUT_DIR / split / c).mkdir(parents=True, exist_ok=True)

def list_images(class_dir: Path):
    return [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]

def copy_files(files, dest_dir: Path):
    for f in files:
        shutil.copy2(f, dest_dir / f.name)

def main():
    random.seed(RANDOM_SEED)
    ensure_dirs()

    for c in CLASSES:
        class_dir = RAW_DIR / c
        if not class_dir.exists():
            raise FileNotFoundError(f"Pasta não encontrada: {class_dir}")

        files = list_images(class_dir)
        if not files:
            raise ValueError(f"Nenhuma imagem encontrada em: {class_dir}")

        random.shuffle(files)

        n = len(files)
        n_train = int(n * TRAIN)
        n_val = int(n * VAL)

        train_files = files[:n_train]
        val_files = files[n_train:n_train + n_val]
        test_files = files[n_train + n_val:]

        copy_files(train_files, OUT_DIR / "train" / c)
        copy_files(val_files, OUT_DIR / "val" / c)
        copy_files(test_files, OUT_DIR / "test" / c)

        print(f"[{c}] total={n} train={len(train_files)} val={len(val_files)} test={len(test_files)}")

    print("\n✅ Split concluído em:", OUT_DIR)

if __name__ == "__main__":
    main()
