#!/usr/bin/env python3
"""
comfy_civitai.py - how people who use a model file really prompt it.

A model file is found on Civitai by its SHA-256 fingerprint (so a same-named model of another kind can never be
mistaken for it), and the prompts of its most-liked images are read through Civitai's public API. Those prompts,
written by people who use exactly this model, show its prompt format far more reliably than a summary of blog posts:
tags or sentences, the quality tags nearly every prompt starts with, the usual negative prompt, and typical settings.

Only the file's fingerprint and its Civitai version number are sent; nothing about your prompts. Results are kept in
civitai_cache.json (fingerprints are only recomputed when a file changes). Safe-for-work images only.
Standard library only.
"""
import hashlib, json, os, re, time, urllib.error, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "civitai_cache.json")
API = "https://civitai.com/api/v1"
MAX_PROMPTS = 60
STALE_DAYS = 60
LORA_TAG = re.compile(r"<(lora|lyco|hypernet):[^>]+>", re.I)


def _load(path=None):
    try:
        with open(path or CACHE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save(data, path=None):
    path = path or CACHE
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Conjure/1.0 (model prompt format)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def file_hash(path, log=print, cache=None):
    """SHA-256 of a model file, remembered by path, size and date (a large file takes some seconds the first time)."""
    st = os.stat(path)
    key = "%s|%d|%d" % (os.path.abspath(path).lower(), st.st_size, int(st.st_mtime))
    cache = cache if cache is not None else _load()
    h = cache.setdefault("hashes", {}).get(key)
    if h:
        return h
    log("  fingerprinting %s for Civitai (once)..." % os.path.basename(path))
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            d.update(chunk)
    h = d.hexdigest()
    cache["hashes"][key] = h
    return h


def clean_prompt(p):
    """A community prompt without LoRA tags and stray whitespace (their LoRAs are not installed here)."""
    p = LORA_TAG.sub("", str(p or ""))
    p = re.sub(r"[ \t]+", " ", p)
    p = re.sub(r"\s*,\s*(,\s*)+", ", ", p)
    return p.strip(" ,\n")


def lookup(path, log=print, refresh=False):
    """{"version_id", "model", "version", "base_model", "trained_words", "prompts": [{"prompt", "negative", "sampler",
    "cfg", "steps"}...], "fetched"} for a model file, or None when Civitai does not know the file (or is unreachable)."""
    cache = _load()
    try:
        h = file_hash(path, log, cache)
    except OSError as e:
        log("  cannot read %s: %s" % (path, e))
        return None
    entry = cache.setdefault("versions", {}).get(h)
    fresh = entry is not None and time.time() - entry.get("fetched", 0) < STALE_DAYS * 86400
    if fresh and not refresh:
        return entry if entry.get("version_id") else None
    try:
        try:
            v = _get("%s/model-versions/by-hash/%s" % (API, h))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                cache["versions"][h] = {"version_id": None, "fetched": time.time()}
                _save(cache)
                log("  %s is not on Civitai" % os.path.basename(path))
                return None
            raise
        entry = {"version_id": v.get("id"), "model": (v.get("model") or {}).get("name"), "version": v.get("name"),
                 "base_model": v.get("baseModel"), "trained_words": v.get("trainedWords") or [], "prompts": [],
                 "fetched": time.time()}
        url = "%s/images?%s" % (API, urllib.parse.urlencode({"modelVersionId": entry["version_id"], "sort": "Most Reactions",
                                                            "period": "AllTime", "browsingLevel": 1, "withMeta": "true", "limit": 100}))
        seen = set()
        for _ in range(3):                                   # up to 300 images, until enough prompts are found
            data = _get(url)
            for it in data.get("items") or []:
                m = it.get("meta") or {}
                p = clean_prompt(m.get("prompt"))
                if len(p) < 8 or p.lower() in seen:
                    continue
                seen.add(p.lower())
                entry["prompts"].append({"prompt": p[:1500], "negative": clean_prompt(m.get("negativePrompt"))[:800],
                                         "sampler": m.get("sampler"), "cfg": m.get("cfgScale"), "steps": m.get("steps")})
            url = (data.get("metadata") or {}).get("nextPage")
            if len(entry["prompts"]) >= MAX_PROMPTS or not url:
                break
            time.sleep(0.5)
        entry["prompts"] = entry["prompts"][:MAX_PROMPTS]
        cache["versions"][h] = entry
        _save(cache)
        log("  Civitai: %s (%s, %s) - %d prompts from its most-liked images" % (
            entry["model"], entry["version"], entry["base_model"], len(entry["prompts"])))
        return entry
    except Exception as e:
        _save(cache)                                          # keep the fingerprint even when the lookup failed
        log("  Civitai lookup failed for %s: %s" % (os.path.basename(path), e))
        return entry if entry and entry.get("version_id") else None


def examples(entry, n=4, max_len=500, keep=None):
    """A few community prompts that show the format well: of typical length, and (keep) in the format most of them
    share, so an odd one out is not copied."""
    ps = [x["prompt"] for x in (entry or {}).get("prompts", []) if 20 <= len(x["prompt"]) <= max_len]
    if keep:
        ps = [p for p in ps if keep(p)] or ps
    if not ps:
        return []
    ps.sort(key=len)
    mid = ps[len(ps) // 4: len(ps) * 3 // 4] or ps
    step = max(1, len(mid) // n)
    return mid[::step][:n]
