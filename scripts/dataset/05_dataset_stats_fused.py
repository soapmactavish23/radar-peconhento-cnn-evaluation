from pathlib import Path

SPLIT_DIR = Path("../data_fused/split")
CLASSES = ["cascavel", "coral", "jararaca", "surucucu"]
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def count(split, c):
    d = SPLIT_DIR / split / c
    return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXTS)

if __name__ == "__main__":
    print("| Classe | Train | Val | Test | Total |")
    print("|---|---:|---:|---:|---:|")

    total_all = 0
    for c in CLASSES:
        tr = count("train", c)
        va = count("val", c)
        te = count("test", c)
        total = tr + va + te
        total_all += total
        print(f"| {c} | {tr} | {va} | {te} | {total} |")

    print(f"\nTotal geral: {total_all}")
