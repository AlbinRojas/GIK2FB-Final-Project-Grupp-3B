"""Select funny GIFs from our TGIF subset (gif_urls.csv) by filtering on the descriptions.

Step 1  candidates:     keyword match OR cosine similarity > 0.6 with a "funny" query (nomic-embed-text)
Step 2  classification: gemma3 reads ONLY the description and answers {"funny": ..., "category": ...}
Step 3  final set:      40 funny GIFs (80%, highest similarity first) + 10 random GIFs (20%) from the rest,
                        all checked with load_gif

Input:  gif_urls.csv (url, description, n_frames): 500 GIFs from the TGIF dataset
Output: gif_urls_funny.csv (gif_url, description, group, category)
Only URLs from gif_urls.csv are used. examples.csv is not used.
"""
import csv
import hashlib
import io
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageSequence

INFERNO_URL = "http://192.168.104.10:8080"
API_KEY = Path("API_INFERNO_KEY").read_text().strip()
HEADERS = {"Authorization": f"Bearer {API_KEY}"}
MODEL = "gemma3:4b"
EMBED_MODEL = "nomic-embed-text"
SEED = 42

INPUT_FILE = "gif_urls.csv"                               # our 500 GIFs from TGIF
SIMILARITY_CACHE = Path("data/funny_similarity.npz")      # max similarity per GIF (recomputed if the input changes)
CLASSIFICATION_CACHE = Path("data/funny_classified.json") # gemma3 answers per URL, so reruns are fast
OUTPUT_FILE = "gif_urls_funny.csv"

KEYWORDS = ["falls", "trips", "slips", "fails", "crashes", "spills", "drops", "bumps into", "misses", "stumbles",
            "knocks over", "surprised", "confused", "awkward", "chaos", "animals", "dancing"]
QUERIES = ["someone fails or has an embarrassing accident", "an awkward or cringe moment", "a funny unexpected reaction"]
SIMILARITY_THRESHOLD = 0.6
MAX_CLASSIFY = 500
CATEGORIES = ["fail", "awkward", "panic", "shock", "confusion", "chaos", "other"]
N_FUNNY, N_RANDOM = 40, 10


# ---------- input ----------
def load_gif_list(path=INPUT_FILE):
    """Return {url: description} from gif_urls.csv."""
    with open(path, encoding="utf-8") as f:
        return {row["url"]: row["description"].strip() for row in csv.DictReader(f)}


# ---------- Step 1: candidates ----------
KEYWORD_PATTERN = re.compile(r"\b(" + "|".join(re.escape(k) for k in KEYWORDS) + r")\b", re.IGNORECASE)


def embed_texts(texts):
    """Embeddings from the server, retried a few times because the cluster sometimes answers 400/5xx."""
    for attempt in range(5):
        resp = requests.post(f"{INFERNO_URL}/api/embed", headers=HEADERS,
                             json={"model": EMBED_MODEL, "input": list(texts)}, timeout=300)
        if resp.ok:
            return np.array(resp.json()["embeddings"], dtype=np.float32)
        time.sleep(2 * (attempt + 1))
    resp.raise_for_status()


def normalize_rows(matrix):
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def max_query_similarity(descriptions, batch_size=250):
    """Highest cosine similarity of each description with any of the QUERIES (cached)."""
    key = hashlib.sha256(("\n".join(descriptions) + "|" + "|".join(QUERIES) + "|" + EMBED_MODEL).encode()).hexdigest()
    if SIMILARITY_CACHE.exists():
        cache = np.load(SIMILARITY_CACHE)
        if str(cache["key"]) == key:
            print(f"Loaded cached similarities from {SIMILARITY_CACHE}")
            return cache["similarity"]
    queries = normalize_rows(embed_texts([f"search_query: {q}" for q in QUERIES]))
    best = np.empty(len(descriptions), dtype=np.float32)
    start = time.time()
    for i in range(0, len(descriptions), batch_size):
        docs = normalize_rows(embed_texts([f"search_document: {d}" for d in descriptions[i:i + batch_size]]))
        best[i:i + batch_size] = (docs @ queries.T).max(axis=1)      # cosine similarity (vectors are normalized)
        if (i // batch_size) % 40 == 0:
            print(f"  embedded {i + len(docs)}/{len(descriptions)} ({time.time() - start:.0f}s)")
    SIMILARITY_CACHE.parent.mkdir(exist_ok=True)
    np.savez(SIMILARITY_CACHE, similarity=best, key=key)
    return best


# ---------- Step 2: classification ----------
# Built by joining strings (not an f-string), because the JSON examples contain literal { }.
CLASSIFY_INSTRUCTIONS = (
    "Is this GIF funny? It is funny if it shows a fail, accident or near-miss (someone falls, trips, crashes, "
    "drops or breaks something), an embarrassing or awkward moment, something surprising or unexpected, "
    "an exaggerated reaction (shock, panic, confusion), an animal doing something silly, or wild or silly dancing. "
    "It is NOT funny if it only shows an ordinary action, such as talking, singing, smiling, walking or posing.\n"
    "Answer in JSON with the keys funny (true or false) and category (one of: " + ", ".join(CATEGORIES) + "). "
    "Use category other when funny is false.\n"
    'Examples: {"funny": true, "category": "fail"} for "a man slips on ice and falls on his back", '
    '{"funny": false, "category": "other"} for "a woman is talking into a microphone".'
)


def classify(description):
    """gemma3 reads only the description. Returns (funny, category) or (None, None) if the answer is not valid JSON."""
    prompt = "Here is a description of a GIF:\n" + description + "\n\n" + CLASSIFY_INSTRUCTIONS
    resp = requests.post(f"{INFERNO_URL}/api/chat", headers=HEADERS, timeout=300, json={
        "model": MODEL, "messages": [{"role": "user", "content": prompt}], "format": "json",
        "stream": False, "options": {"seed": SEED, "temperature": 0}})
    resp.raise_for_status()
    try:
        data = json.loads(resp.json()["message"]["content"])
        funny = data["funny"] if isinstance(data["funny"], bool) else str(data["funny"]).lower() == "true"
        category = str(data.get("category", "other")).lower().strip()
        return funny, category if category in CATEGORIES else "other"
    except (json.JSONDecodeError, KeyError, TypeError):
        return None, None


def classify_all(candidates, gifs):
    """Classify each candidate (cached; the cache is reset when the prompt or model changes)."""
    key = hashlib.sha256((CLASSIFY_INSTRUCTIONS + MODEL).encode()).hexdigest()
    CLASSIFICATION_CACHE.parent.mkdir(exist_ok=True)
    cache = json.loads(CLASSIFICATION_CACHE.read_text(encoding="utf-8")) if CLASSIFICATION_CACHE.exists() else {}
    if cache.get("_key") != key:
        cache = {"_key": key}
    for n, url in enumerate(candidates, 1):
        if url not in cache:
            funny, category = classify(gifs[url])
            cache[url] = {"funny": funny, "category": category}
            if n % 50 == 0:
                print(f"  classified {n}/{len(candidates)}")
                CLASSIFICATION_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    CLASSIFICATION_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return {url: cache[url] for url in candidates}


# ---------- Step 3: final set ----------
def load_gif(url):
    """Same as in caption_generator.ipynb: download a GIF and return its frames (raises if dead or not a GIF)."""
    resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content))
    if img.format != "GIF":
        raise ValueError(f"The URL is not a GIF (got {img.format}). Use a direct link to the .gif file.")
    return [frame.convert("RGB") for frame in ImageSequence.Iterator(img)]


def pick_working(urls, n, rng=None):
    """Keep the first n URLs that load_gif can open, in the given order or shuffled with rng (fixed seed).
    Returns (picked, dead_count)."""
    urls = list(urls)
    if rng is not None:
        rng.shuffle(urls)
    picked, dead = [], 0
    for url in urls:
        if len(picked) == n:
            break
        try:
            load_gif(url)
            picked.append(url)
        except Exception:
            dead += 1
    return picked, dead


def main():
    rng = random.Random(SEED)
    gifs = load_gif_list()
    urls = list(gifs)
    print(f"{INPUT_FILE}: {len(urls)} GIFs")

    # Step 1
    keyword_hit = np.array([bool(KEYWORD_PATTERN.search(gifs[u])) for u in urls])
    similarity = max_query_similarity([gifs[u] for u in urls])
    similar = similarity > SIMILARITY_THRESHOLD
    is_candidate = keyword_hit | similar
    candidates = [u for u, c in zip(urls, is_candidate) if c]
    print(f"\nCandidates: {len(candidates)} (keyword: {keyword_hit.sum()}, similarity > {SIMILARITY_THRESHOLD}: "
          f"{similar.sum()}, both: {(keyword_hit & similar).sum()})")

    # Step 2: the MAX_CLASSIFY candidates with the highest similarity
    sim_of = dict(zip(urls, similarity))
    to_classify = sorted(candidates, key=lambda u: -sim_of[u])[:MAX_CLASSIFY]
    print(f"Classifying {len(to_classify)} candidates with {MODEL} ...")
    labels = classify_all(to_classify, gifs)
    funny = [u for u in to_classify if labels[u]["funny"] is True]
    invalid = sum(1 for u in to_classify if labels[u]["funny"] is None)
    print(f"Classified as funny: {len(funny)} of {len(to_classify)} (invalid answers: {invalid})")

    # Step 3
    excluded = set(candidates) | set(funny)
    rest = [u for u in urls if u not in excluded]
    # Funny group: the funny GIFs most similar to the funny queries first, so clear fails come before e.g. plain dancing
    funny_ranked = sorted(funny, key=lambda u: -sim_of[u])
    funny_picked, funny_dead = pick_working(funny_ranked, N_FUNNY)
    # Random group: random order with the fixed seed
    random_picked, random_dead = pick_working(rest, N_RANDOM, rng)
    if len(funny_picked) < N_FUNNY:
        print(f"WARNING: only {len(funny_picked)} working funny GIFs")

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gif_url", "description", "group", "category"])
        for u in funny_picked:
            writer.writerow([u, gifs[u], "funny", labels[u]["category"]])
        for u in random_picked:
            writer.writerow([u, gifs[u], "random", ""])

    print(f"\nSaved {len(funny_picked)} funny + {len(random_picked)} random GIFs to {OUTPUT_FILE}")
    print(f"Dead links / not GIF: funny group {funny_dead}, random group {random_dead}")
    for name, picked in (("funny", funny_picked), ("random", random_picked)):
        print(f"\n10 example descriptions ({name}):")
        for u in picked[:10]:
            category = f"[{labels[u]['category']}] " if name == "funny" else ""
            print(f"  {category}{gifs[u]}")


if __name__ == "__main__":
    main()
