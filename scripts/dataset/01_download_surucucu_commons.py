import time
import requests
from pathlib import Path

OUT_DIR = Path("../../data_fused/raw/surucucu_commons")
OUT_DIR.mkdir(parents=True, exist_ok=True)

API = "https://commons.wikimedia.org/w/api.php"

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "radar-peconhento-cnn-evaluation/1.0 (academic; contact: you@example.com)",
    "Connection": "close",
})

QUERIES = [
    'Lachesis muta',
    'Bushmaster snake',
    'Lachesis muta snake',
]

def search_files(query: str, sroffset: int = 0):
    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": query,
        "srnamespace": 6,      # namespace de arquivos (File)
        "srlimit": 50,
        "sroffset": sroffset,
    }
    r = SESSION.get(API, params=params, timeout=(10, 60))
    r.raise_for_status()
    data = r.json()
    results = data.get("query", {}).get("search", [])
    next_offset = data.get("continue", {}).get("sroffset")
    return results, next_offset

def get_file_url(title: str):
    params = {
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "titles": title,
        "iiprop": "url",
    }
    r = SESSION.get(API, params=params, timeout=(10, 60))
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    for _, page in pages.items():
        info = page.get("imageinfo")
        if info:
            return info[0].get("url")
    return None

def download_commons(max_images=1200):
    downloaded = 0
    seen = set()

    for q in QUERIES:
        sroffset = 0
        print(f"\n🔎 Commons search: {q}")

        while downloaded < max_images:
            results, next_offset = search_files(q, sroffset)
            if not results:
                break

            for item in results:
                if downloaded >= max_images:
                    break

                title = item.get("title")  # ex: "File:xxx.jpg"
                if not title or title in seen:
                    continue
                seen.add(title)

                url = get_file_url(title)
                if not url:
                    continue

                safe_name = title.replace("File:", "").replace("/", "_")
                path = OUT_DIR / safe_name
                if path.exists():
                    continue

                try:
                    img = SESSION.get(url, timeout=(10, 90), allow_redirects=True)
                    if img.status_code != 200 or not img.content:
                        continue
                    path.write_bytes(img.content)
                    downloaded += 1
                    print(f"commons: {downloaded}/{max_images}", end="\r")
                    time.sleep(0.2)
                except Exception:
                    pass

            if not next_offset:
                break
            sroffset = next_offset

    print(f"\n✅ Commons concluído: {downloaded} imagens em {OUT_DIR}")

if __name__ == "__main__":
    download_commons(max_images=1200)
