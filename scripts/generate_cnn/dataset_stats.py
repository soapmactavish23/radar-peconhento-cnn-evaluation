from pathlib import Path

SPLIT_DIR = Path("../../data/split")
CLASSES = ["coral", "jararaca", "cascavel", "surucucu"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def count(split, c):
    return sum(1 for p in (SPLIT_DIR / split / c).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

def main():
    print("| Classe | Train | Val | Test | Total |")
    print("|---|---:|---:|---:|---:|")

    for c in CLASSES:
        tr = count("train", c)
        va = count("val", c)
        te = count("test", c)
        print(f"| {c} | {tr} | {va} | {te} | {tr+va+te} |")

if __name__ == "__main__":
    main()
