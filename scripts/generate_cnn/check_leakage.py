from pathlib import Path

SPLIT_DIR = Path("../../data/split")
CLASSES = ["coral", "jararaca", "cascavel", "surucucu"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def files_in(split):
    s = set()
    for c in CLASSES:
        for p in (SPLIT_DIR / split / c).iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                s.add(p.name.lower())
    return s

def main():
    train = files_in("train")
    val   = files_in("val")
    test  = files_in("test")

    print("Leak train-val:", len(train & val))
    print("Leak train-test:", len(train & test))
    print("Leak val-test:", len(val & test))

if __name__ == "__main__":
    main()
