from pathlib import Path

SPLIT_DIR = Path("data/split")
CLASSES = ["coral", "jararaca", "cascavel", "surucucu"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def files_in(split):
    s = set()
    for c in CLASSES:
        for p in (SPLIT_DIR / split / c).iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                s.add(p.name.lower())
    return s

if __name__ == "__main__":
    train = files_in("train")
    val = files_in("val")
    test = files_in("test")

    leak_tv = train.intersection(val)
    leak_tt = train.intersection(test)
    leak_vt = val.intersection(test)

    print("Leak train-val:", len(leak_tv))
    print("Leak train-test:", len(leak_tt))
    print("Leak val-test:", len(leak_vt))

    if leak_tv or leak_tt or leak_vt:
        print("\n⚠️ Vazamento detectado (nomes repetidos). Exemplo:")
        example = next(iter(leak_tv or leak_tt or leak_vt))
        print(" -", example)
    else:
        print("\n✅ Sem vazamento por nome de arquivo.")
