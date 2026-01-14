import random
import shutil
from pathlib import Path

BASE_DIR = Path("../../data_fused/raw")          # onde estão as pastas atuais
OUT_DIR  = Path("../../data_fused/raw_balanced") # saída balanceada

CLASSES = ["coral", "jararaca", "cascavel", "surucucu"]
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

SEED = 42
random.seed(SEED)

def list_images(folder: Path):
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]

def main():
    counts = {}
    images = {}

    for c in CLASSES:
        imgs = list_images(BASE_DIR / c)
        images[c] = imgs
        counts[c] = len(imgs)

    target = min(counts.values())
    print("Contagens:", counts)
    print("🎯 Alvo por classe (mínimo):", target)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for c in CLASSES:
        dst = OUT_DIR / c
        dst.mkdir(parents=True, exist_ok=True)

        imgs = images[c]
        chosen = imgs if len(imgs) == target else random.sample(imgs, target)

        for p in chosen:
            shutil.copy2(p, dst / p.name)

        print(f"✅ {c}: {len(chosen)} imagens")

    total = sum(1 for _ in OUT_DIR.rglob("*") if _.is_file())
    print(f"\n✅ Dataset balanceado em: {OUT_DIR}")
    print(f"Total: {total} (≈ {target} x {len(CLASSES)})")

if __name__ == "__main__":
    main()
