"""Download Ukrainian Wikipedia agronomic articles and build SoilScout dossiers.

Produces data/raw/raw_documents.jsonl containing raw documents (with HTML markup
for Wikipedia articles and structured agronomic dossiers for SoilScout).
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd
import requests
from tqdm import tqdm

from src.config_loader import load_config, resolve_path

WIKI_API_URL = "https://uk.wikipedia.org/w/api.php"
USER_AGENT = "SoilScoutRAG-AcademicProject/1.0 (maksym.shcherbatiuk@nure.ua; NURE)"

CROP_SLUGS: Dict[str, str] = {
    "пшениця": "wheat",
    "кукурудза": "corn",
    "соняшник": "sunflower",
    "ріпак": "rapeseed",
    "ячмінь": "barley",
    "соя": "soybean",
    "льон": "flax",
    "картопля": "potato",
    "морква": "carrot",
    "буряк": "beet",
    "цукровий буряк": "sugar_beet",
    "цибуля": "onion",
    "томат": "tomato",
    "полуниця": "strawberry",
    "лохина": "blueberry",
    "виноград": "grape",
    "яблуня": "apple",
    "тютюн": "tobacco",
}

SOIL_SLUGS: Dict[str, str] = {
    "Чорнозем": "chernozem",
    "Суглинок": "loam",
    "Піщаний": "sandy",
    "Глинистий": "clay",
    "Супіщаний": "sandy_loam",
    "Торфовий": "peat",
}

# Subcategories to skip (biographies, organizations, history, lists)
SKIP_SUBCAT_KEYWORDS = (
    "персоналії",
    "вчені",
    "науковці",
    "агрономи",
    "ґрунтознавці",
    "організації",
    "підприємства",
    "інститути",
    "журнали",
    "нагороди",
    "міністри",
    "фільми",
    "книги",
    "музеї",
    "історія",
    "незавершені",
    "шаблони",
    "списки",
)


def slugify_ascii(text: str) -> str:
    """Fallback deterministic ASCII slug generator."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "item"


def collect_wiki_page_ids(
    seed_categories: List[str],
    target_docs: int,
    max_depth: int = 1,
) -> List[Tuple[int, str, str]]:
    """Breadth-first traversal over Ukrainian Wikipedia categories.

    Returns list of (pageid, title, source_category).
    """
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    visited_cats: Set[str] = set()
    seen_pages: Dict[int, Tuple[int, str, str]] = {}
    queue: deque[Tuple[str, int]] = deque((cat, 0) for cat in seed_categories)

    # Fetch ~12% buffer above target_docs so filtering <100 chars still hits target cleanly
    collect_limit = int(target_docs * 1.12)

    while queue and len(seen_pages) < collect_limit:
        cat_title, depth = queue.popleft()
        if cat_title in visited_cats:
            continue
        visited_cats.add(cat_title)

        cmcontinue = None
        while len(seen_pages) < collect_limit:
            params: Dict[str, Any] = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat_title,
                "cmtype": "page|subcat",
                "cmlimit": 200,
                "format": "json",
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue

            try:
                resp = session.get(WIKI_API_URL, params=params, timeout=20)
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                print(f"[WARN] Category fetch error for {cat_title}: {exc}")
                break

            members = data.get("query", {}).get("categorymembers", [])
            for item in members:
                ns = item.get("ns")
                title = item.get("title", "")
                if ns == 0:
                    pid = int(item["pageid"])
                    if pid not in seen_pages:
                        seen_pages[pid] = (pid, title, cat_title)
                        if len(seen_pages) >= collect_limit:
                            break
                elif ns == 14 and depth < max_depth:
                    low = title.lower()
                    if not any(kw in low for kw in SKIP_SUBCAT_KEYWORDS):
                        if title not in visited_cats:
                            queue.append((title, depth + 1))

            cmcontinue = data.get("continue", {}).get("cmcontinue")
            if not cmcontinue:
                break

    return list(seen_pages.values())[:collect_limit]


def _fetch_single_wiki_html(
    page_info: Tuple[int, str, str],
) -> Dict[str, Any] | None:
    """Download full HTML extract and canonical URL for a single Wikipedia page."""
    pid, title, category = page_info
    params = {
        "action": "query",
        "prop": "extracts|info",
        "inprop": "url",
        "pageids": str(pid),
        "format": "json",
    }
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(3):
        try:
            resp = requests.get(WIKI_API_URL, params=params, headers=headers, timeout=20)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            page = pages.get(str(pid))
            if not page or "missing" in page:
                return None
            raw_html = page.get("extract", "") or ""
            return {
                "doc_id": f"ukwiki_{pid}",
                "title": page.get("title", title),
                "source": "uk.wikipedia.org",
                "url": page.get("fullurl", f"https://uk.wikipedia.org/?curid={pid}"),
                "license": "CC BY-SA 4.0",
                "category": category.replace("Категорія:", ""),
                "raw_html": raw_html,
                "crop": None,
                "soil": None,
            }
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return None


def download_wikipedia_corpus(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect category members and download HTML articles concurrently."""
    categories = cfg["corpus"]["wikipedia_categories"]
    target_docs = int(cfg["corpus"]["wikipedia_target_docs"])
    max_depth = int(cfg["corpus"].get("wikipedia_max_subcat_depth", 1))

    print(f"[1/2] Collecting Ukrainian Wikipedia page IDs across {len(categories)} categories...")
    page_infos = collect_wiki_page_ids(categories, target_docs=target_docs, max_depth=max_depth)
    print(f"      Found {len(page_infos)} unique candidate articles.")

    docs: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_fetch_single_wiki_html, info) for info in page_infos]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading UK Wikipedia HTML"):
            rec = fut.result()
            if rec is not None:
                docs.append(rec)

    # Deterministic ordering by doc_id
    docs.sort(key=lambda d: d["doc_id"])
    return docs


def build_soilscout_dossiers(csv_path: Path) -> List[Dict[str, Any]]:
    """Aggregate SoilScout CSV rows into 108 structured agronomic dossiers (crop x soil).

    Deduplicates repeated crop/soil norm headers within each group while preserving
    every diagnostic scenario (temperature, moisture, pH -> insight + recommendation).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"SoilScout CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    dossiers: List[Dict[str, Any]] = []

    for (crop, soil), group in df.groupby(["crop_type", "soil_type"], sort=True):
        crop_str = str(crop).strip()
        soil_str = str(soil).strip()
        crop_slug = CROP_SLUGS.get(crop_str.lower(), slugify_ascii(crop_str))
        soil_slug = SOIL_SLUGS.get(soil_str, slugify_ascii(soil_str))
        doc_id = f"ss_{crop_slug}_{soil_slug}"

        # Extract common norms + soil description from the first row
        first_insight = str(group.iloc[0]["insight"])
        # Split before specific condition marker ("pH ", "Температура ", "Вологість ", "Всі три")
        cond_split = re.split(
            r"(?=(?:pH\s+(?:критично|нижче|вище)|Температура\s+(?:критично|нижче|вище)|Вологість\s+(?:критично|нижче|вище)|Всі три показники))",
            first_insight,
            maxsplit=1,
        )
        common_header = cond_split[0].strip()

        sections: List[str] = [
            f"<h1>Агрономічне досьє SoilScout: {crop_str.capitalize()} на типі ґрунту «{soil_str}»</h1>",
            f"<p><strong>Базові норми та характеристика ґрунту:</strong> {common_header}</p>",
            "<h2>Діагностичні сценарії та рекомендації</h2>",
        ]

        for idx, (_, row) in enumerate(group.iterrows(), start=1):
            temp = row["temperature"]
            moist = row["soil_moisture"]
            ph = row["acidity"]
            insight = str(row["insight"]).strip()
            rec = str(row["recommendation"]).strip()

            # Strip repeated common header prefix from each scenario insight
            if common_header and insight.startswith(common_header):
                specific_insight = insight[len(common_header):].strip()
            else:
                specific_insight = insight

            sections.append(
                f"<p><strong>Сценарій {idx} (температура ґрунту {temp}°C, вологість {moist}%, кислотність pH {ph}):</strong> "
                f"Оцінка стану: {specific_insight} {rec}</p>"
            )

        raw_html = "\n".join(sections)
        dossiers.append(
            {
                "doc_id": doc_id,
                "title": f"Агрономічне досьє: {crop_str.capitalize()} ({soil_str})",
                "source": "SoilScout Agronomic Dossiers (Kaggle/Mendeley open datasets)",
                "url": "https://data.mendeley.com/datasets/8v757rr4st/1",
                "license": "CC BY 4.0",
                "category": "Агрономічні досьє SoilScout",
                "raw_html": raw_html,
                "crop": crop_str,
                "soil": soil_str,
            }
        )

    dossiers.sort(key=lambda d: d["doc_id"])
    return dossiers


def run_download(cfg: Dict[str, Any] | None = None) -> Path:
    """Download both corpus components and write data/raw/raw_documents.jsonl."""
    cfg = cfg or load_config()
    raw_out = resolve_path(cfg["corpus"]["raw_documents_path"])
    raw_out.parent.mkdir(parents=True, exist_ok=True)

    wiki_docs = download_wikipedia_corpus(cfg)
    print(f"      Downloaded {len(wiki_docs)} Wikipedia HTML documents.")

    csv_path = resolve_path(cfg["corpus"]["soilscout_csv_path"])
    print(f"[2/2] Building SoilScout structured agronomic dossiers from {csv_path}...")
    ss_docs = build_soilscout_dossiers(csv_path)
    print(f"      Built {len(ss_docs)} SoilScout agronomic dossiers.")

    all_docs = wiki_docs + ss_docs
    with raw_out.open("w", encoding="utf-8") as fh:
        for doc in all_docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"[OK] Saved {len(all_docs)} raw documents to {raw_out}")
    return raw_out


if __name__ == "__main__":
    run_download()
