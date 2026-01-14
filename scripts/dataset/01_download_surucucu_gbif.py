import time
import requests
from pathlib import Path
from urllib.parse import urlparse

OUT_DIR = Path("../../data_fused/raw/surucucu_gbif")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "radar-peconhento-cnn-evaluation/1.0 (academic; contact: you@example.com)",
    "Connection": "close",
})

GBIF_SPECIES_MATCH = "https://api.gbif.org/v1/species/match"
GBIF_OCC_SEARCH = "https://api.gbif.org/v1/occurrence/search"

def get_species_key(scientific_name="Lachesis muta"):
    r = SESSION.get(GBIF_SPECIES_MATCH, params={"name": scientific_name}, timeout=(10, 60))
    r.raise_for_status()
    data = r.json()
    key = data.get("usageKey")
    if not key:
        raise RuntimeError(f"Não encontrei usageKey para {scientific_name}. Resposta: {data}")
    return key

def ext_from_url(url: str) -> str:
    path = urlparse(url).path.lower()
    for e in [".jpg", ".jpeg", ".png", ".webp"]:
        if path.endswith(e):
            return e
    return ".jpg"

def download_url(url: str, path: Path) -> bool:
    try:
        r = SESSION.get(url, timeout=(10, 90), allow_redirects=True)
        if r.status_code == 200 and r.content:
            path.write_bytes(r.content)
            return True
    except Exception:
        pass
    return False

def download_gbif(max_images=2000, limit=300):
    species_key = get_species_key("Lachesis muta")
    print(f"✅ GBIF speciesKey (Lachesis muta): {species_key}")

    downloaded = 0
    offset = 0
    empty_pages = 0

    while downloaded < max_images:
        params = {
            "taxonKey": species_key,
            "mediaType": "StillImage",
            "limit": limit,
            "offset": offset,
        }

        r = SESSION.get(GBIF_OCC_SEARCH, params=params, timeout=(10, 60))
        if r.status_code != 200:
            print(f"⚠️ GBIF status {r.status_code}. Esperando 10s...")
            time.sleep(10)
            continue

        data = r.json()
        results = data.get("results", [])
        if not results:
            empty_pages += 1
            if empty_pages >= 3:
                break
            offset += limit
            continue

        empty_pages = 0

        for occ in results:
            if downloaded >= max_images:
                break

            occ_id = occ.get("key") or occ.get("gbifID") or f"occ_{offset}"

            # ✅ AQUI está a correção:
            media = occ.get("media") or []
            if not media:
                continue

            for m in media:
                if downloaded >= max_images:
                    break

                url = m.get("identifier")
                if not url or not url.startswith("http"):
                    continue

                ext = ext_from_url(url)
                fname = f"{occ_id}_{downloaded}{ext}"
                path = OUT_DIR / fname
                if path.exists():
                    continue

                if download_url(url, path):
                    downloaded += 1
                    print(f"gbif: {downloaded}/{max_images}", end="\r")

        offset += limit
        time.sleep(0.4)

    print(f"\n✅ GBIF concluído: {downloaded} imagens em {OUT_DIR}")

if __name__ == "__main__":
    download_gbif(max_images=2000, limit=300)
