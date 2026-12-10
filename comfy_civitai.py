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


# words a poster adds to ask the site's viewers for Buzz (Civitai's tipping points) or tips: about the post, not the
# picture. A prompt made for such a "Buzz beggars" post is about that, not about how the model is prompted.
SITE_BEG = re.compile(r"(?:\b|_)(?:i_?\s?)?need[_\s]+buzz\w*|\bbuzz[_\s]+(?:me|please|beggars?|pls)\b|"
                      r"\bbuzz[_\s]+beggars?\b|\btips?\s*[-\u2014:]+\s*buzz\b|\b(?:yellow|blue)[_\s]+buzz\b|"
                      r"\bholding[_\s]+buzz\b", re.I)
BARE_BUZZ = re.compile(r"^\s*buzz\s*$", re.I)       # a lone "buzz" tag in a community prompt
QUOTED_BUZZ = re.compile(r"[\"\u201c][^\"\u201d]{0,60}\bbuzz\b[^\"\u201d]{0,60}[\"\u201d]", re.I)  # a sign or screen reading "BUZZ..."


def begs(p):
    """True when a prompt asks the site's viewers for Buzz or tips (any of its tags or phrases)."""
    p = str(p or "")
    return bool(QUOTED_BUZZ.search(p)) or any(SITE_BEG.search(t.strip(" ()")) or BARE_BUZZ.search(t.strip(" ()"))
                                               for t in re.split(r"[,\n]", p))


def without_begging(p):
    """A prompt without the tags that ask for Buzz or tips."""
    parts = [t for t in re.split(r"(,)", str(p or ""))]
    out = [t for t in parts if t == "," or not SITE_BEG.search(t.strip(" ()\n"))]
    return re.sub(r"\s*,\s*(,\s*)+", ", ", "".join(out)).strip(" ,\n")


def usable(entry):
    """The entry without the prompts made for Buzz-begging posts (they would teach the prompt writer to beg too)."""
    if entry and entry.get("prompts"):
        entry = dict(entry, prompts=[x for x in entry["prompts"] if not begs(x.get("prompt"))])
    return entry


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
        return usable(entry) if entry.get("version_id") else None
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
                                                            "period": "AllTime", "browsingLevel": 31, "withMeta": "true", "limit": 100}))
        # every rating ("X" = up to and including X): Civitai shows only safe-rated pictures unless asked, which would
        # leave many models with few or no prompts to learn from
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
        return usable(entry)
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


def _plain(html, n):
    s = re.sub(r"<[^>]+>", " ", str(html or ""))
    s = re.sub(r"&nbsp;|&#160;", " ", s)
    s = re.sub(r"&amp;", "&", s)
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n - 3].rsplit(" ", 1)[0] + "..."


def lora_info(path, log=print, refresh=False):
    """What a LoRA file was made for, from its Civitai page: {"name", "base_model", "trigger_words", "tags", "about",
    "strength"} or None when Civitai does not know the file. Only the file's fingerprint and its Civitai model number
    are sent. Kept in civitai_cache.json."""
    cache = _load()
    try:
        h = file_hash(path, log, cache)
    except OSError:
        return None
    entry = cache.setdefault("loras", {}).get(h)
    if entry is not None and not refresh and time.time() - entry.get("fetched", 0) < STALE_DAYS * 86400:
        return entry if entry.get("name") else None
    entry = {"fetched": time.time()}
    try:
        try:
            v = _get("%s/model-versions/by-hash/%s" % (API, h))
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            v = None
        if v:
            entry.update(name=(v.get("model") or {}).get("name") or v.get("name"), version=v.get("name"),
                         base_model=v.get("baseModel"), trigger_words=[w for w in (v.get("trainedWords") or []) if w][:8],
                         about=_plain(v.get("description"), 300))
            mid = v.get("modelId")
            if mid:
                try:
                    m = _get("%s/models/%s" % (API, mid))
                    entry["tags"] = [t if isinstance(t, str) else t.get("name", "") for t in (m.get("tags") or [])][:10]
                    desc = _plain(m.get("description"), 500)
                    if desc:
                        entry["about"] = desc
                    hit = re.search(r"(?:strength|weight)\D{0,20}(\d(?:\.\d+)?)(?:\s*(?:-|to|~)\s*(\d(?:\.\d+)?))?",
                                    _plain(m.get("description"), 4000), re.I)
                    if hit:
                        entry["strength"] = hit.group(0)[:60]
                except Exception:
                    pass
        cache["loras"][h] = entry
        _save(cache)
        return entry if entry.get("name") else None
    except Exception as e:
        _save(cache)
        log("  Civitai lookup failed for %s: %s" % (os.path.basename(path), e))
        return None


# Civitai files the same model family under more than one name (the Qwen Image 2.1 file itself says "Qwen 2", most
# LoRAs for it say "Qwen 2.1"); a search for one also asks for the others.
SAME_FAMILY = [("Qwen 2", "Qwen 2.1")]


def family(base_model):
    for group in SAME_FAMILY:
        if base_model in group:
            return list(group)
    return [base_model] if base_model else []


def popular_families(log=print, max_age_h=24):
    """The model families people use now, from Civitai's most downloaded checkpoints (this month and of all time):
    {family name: "a few of its most downloaded models, with a few words on each"}, most used first. Read again
    once a day, so new families appear without any change here. {} when Civitai cannot be reached."""
    data = _load()
    got = data.get("families") or {}
    if got.get("items") and time.time() - got.get("t", 0) < max_age_h * 3600:
        return dict(got["items"])
    count, about = {}, {}
    try:
        for period in ("Month", "AllTime"):
            res = _get("%s/models?%s" % (API, urllib.parse.urlencode(
                {"types": "Checkpoint", "sort": "Most Downloaded", "period": period, "limit": 100})))
            for m in res.get("items") or []:
                v = (m.get("modelVersions") or [{}])[0]
                fam = str(v.get("baseModel") or "").strip()
                if not fam or fam.lower() == "other":
                    continue
                count[fam] = count.get(fam, 0) + 1
                if len(about.setdefault(fam, [])) < 3:
                    words = _plain(m.get("description") or "", 140)
                    about[fam].append("%s%s" % (m.get("name") or "", (": " + words) if words else ""))
    except Exception as e:
        log("  could not read Civitai's popular model families: %s" % e)
        return dict(got.get("items") or {})
    items = {f: " | ".join(about[f]) for f in sorted(count, key=lambda f: -count[f])}
    data = _load()
    data["families"] = {"t": time.time(), "items": items}
    try:
        _save(data)
    except OSError:
        pass
    return dict(items)


def search(query, kind="LORA", base_model="", limit=8, log=print):
    """Models on Civitai matching a few words, for one base model ("Pony", "Qwen 2.1"...): [{"name", "kind",
    "base_model", "file", "size_mb", "url" (its page), "download" (direct file link), "downloads", "tags", "about",
    "trigger_words"}], most downloaded first. Sends only the search words, the kind and the base model name."""
    names = family(base_model)
    params = [("query", query), ("types", kind), ("sort", "Most Downloaded"), ("limit", limit)] + \
        [("baseModels", n) for n in names]
    try:
        data = _get("%s/models?%s" % (API, urllib.parse.urlencode(params)))
    except Exception as e:
        log("  Civitai search failed (%s): %s" % (query, e))
        return []
    out = []
    for m in data.get("items") or []:
        versions = [v for v in m.get("modelVersions") or [] if not names or v.get("baseModel") in names]
        if not versions:
            continue
        v = versions[0]
        files = v.get("files") or []
        f = next((x for x in files if x.get("primary")), files[0] if files else {})
        if not f.get("name") or (f.get("pickleScanResult"), f.get("virusScanResult")) != ("Success", "Success"):
            continue                                  # never offer a file Civitai's own scans have not cleared
        out.append({"name": m.get("name"), "kind": m.get("type"), "base_model": v.get("baseModel"),
                    "file": f["name"], "size_mb": round((f.get("sizeKB") or 0) / 1024),
                    "url": "https://civitai.com/models/%s?modelVersionId=%s" % (m.get("id"), v.get("id")),
                    "download": v.get("downloadUrl") or f.get("downloadUrl"),
                    "downloads": (m.get("stats") or {}).get("downloadCount") or 0,
                    "tags": [t if isinstance(t, str) else t.get("name", "") for t in (m.get("tags") or [])][:8],
                    "about": _plain(m.get("description"), 300),
                    "trigger_words": [w for w in (v.get("trainedWords") or []) if w][:6],
                    "sha256": ((f.get("hashes") or {}).get("SHA256") or "").lower() or None})
    return out
