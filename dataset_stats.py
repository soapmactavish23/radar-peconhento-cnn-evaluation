from pathlib import Path

SPLIT_DIR = Path("data/split")
CLASSES = ["coral", "jararaca", "cascavel", "surucucu"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def count(split, c):
    d = SPLIT_DIR / split / c
    return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

if __name__ == "__main__":
    print("| Classe | Train | Val | Test | Total |")
    print("|---|---:|---:|---:|---:|")

    for c in CLASSES:
        tr = count("train", c)
        va = count("val", c)
        te = count("test", c)
        total = tr + va + te
        print(f"| {c} | {tr} | {va} | {te} | {total} |")
