import time
import requests
from pathlib import Path

BASE_URL = "https://api.inaturalist.org/v1/observations"
OUT_DIR = Path("../../data_fused/raw")

TAXA = {
    "cascavel": 30693,   # Crotalus durissus
    "jararaca": 539050,  # Bothrops jararaca
    "surucucu": 73840,   # Lachesis muta
    "coral": 30493,      # Micrurus (genus)
}

PER_PAGE = 200  # máximo do endpoint :contentReference[oaicite:5]{index=5}

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "radar-peconhento-cnn-evaluation/1.0 (academic; contact: you@example.com)"
})

def fetch_page(taxon_id: int, page: int):
    params = {
        "taxon_id": taxon_id,
        "per_page": PER_PAGE,
        "page": page,
        "photos": "true",
        # menos restritivo: em vez de só research
        "quality_grade": "research,needs_id",
        # se quiser filtrar licenças depois, deixe em branco por enquanto
        # "license": "cc-by,cc-by-nc,cc0"
    }
    r = SESSION.get(BASE_URL, params=params, timeout=30)

    # Trata rate-limit e erros temporários
    if r.status_code in (429, 500, 502, 503, 504):
        return None, r.status_code, r.text

    if r.status_code != 200:
        return None, r.status_code, r.text

    data = r.json()
    return data.get("results", []), 200, None

def download_species(name: str, taxon_id: int, max_images: int = 500):
    out = OUT_DIR / name
    out.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    page = 1
    empty_pages = 0

    print(f"\n🔽 Baixando {name} (taxon_id={taxon_id})...")

    while downloaded < max_images:
        results, status, err = fetch_page(taxon_id, page)

        if results is None:
            # backoff
            print(f"⚠️ API status {status}. Aguardando 10s e tentando novamente...")
            time.sleep(10)
            continue

        if not results:
            empty_pages += 1
            if empty_pages >= 3:
                break
            page += 1
            continue

        empty_pages = 0

        for obs in results:
            photos = obs.get("photos") or []
            if not photos:
                continue

            for p in photos:
                if downloaded >= max_images:
                    break

                # url geralmente vem como ".../square.jpg"
                url = p.get("url")
                if not url:
                    continue
                url = url.replace("square", "large")

                fname = f"{obs.get('id')}_{p.get('id')}.jpg"
                path = out / fname
                if path.exists():
                    continue

                try:
                    img = SESSION.get(url, timeout=30)
                    if img.status_code != 200:
                        continue
                    path.write_bytes(img.content)
                    downloaded += 1
                    print(f"{name}: {downloaded}/{max_images}", end="\r")
                except Exception:
                    pass

        page += 1
        time.sleep(1)

    print(f"\n✅ {name} concluído: {downloaded} imagens em {out}")

if __name__ == "__main__":
    for name, taxon_id in TAXA.items():
        download_species(name, taxon_id, max_images=1200)
