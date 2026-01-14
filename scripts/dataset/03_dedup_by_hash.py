from pathlib import Path
import hashlib

ROOT = Path("../../data_fused/raw")
CLASSES = ["cascavel", "jararaca", "surucucu", "coral"]
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

if __name__ == "__main__":
    seen = set()
    removed = 0
    total = 0

    for c in CLASSES:
        d = ROOT / c
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in EXTS:
                total += 1
                hx = sha256(p)
                if hx in seen:
                    p.unlink(missing_ok=True)
                    removed += 1
                else:
                    seen.add(hx)

    print(f"Total analisado: {total}")
    print(f"Duplicatas removidas: {removed}")
    print(f"Hashes únicos finais: {len(seen)}")
