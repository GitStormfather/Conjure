#!/usr/bin/env python3
"""
comfy_civitai.py - how people who use a model file really prompt it.

A model file is found on Civitai by its SHA-256 fingerprint (so a same-named model of another kind can never be
mistaken for it), and the prompts of its most-liked images are read through Civitai's public API. Those prompts,
written by people who use exactly this model, show its prompt format far more reliably than a summary of blog posts:
tags or sentences, the quality tags nearly every prompt starts with, the usual negative prompt, and typical settings.

Only the file's fingerprint and its Civitai version number are sent; nothing about your prompts. Results are kept in
civitai_cache.json (fingerprints are only recomputed when a file changes). Images of every content rating.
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
        entry["prompts"] = version_prompts(entry["version_id"], MAX_PROMPTS)
        cache["versions"][h] = entry
        _save(cache)
        log("  Civitai: %s (%s, %s) - %d prompts from its most-liked images" % (
            entry["model"], entry["version"], entry["base_model"], len(entry["prompts"])))
        return entry
    except Exception as e:
        _save(cache)                                          # keep the fingerprint even when the lookup failed
        log("  Civitai lookup failed for %s: %s" % (os.path.basename(path), e))
        return entry if entry and entry.get("version_id") else None


def version_prompts(version_id, want=MAX_PROMPTS, pages=3):
    """The prompts of the most-liked pictures made with one Civitai model version: [{"prompt", "negative", "sampler",
    "cfg", "steps"}]. Pictures of every content rating (browsingLevel 31 = all of Civitai's levels): Civitai shows only
    its lowest rating unless asked, which would leave many models with few or no prompts to learn from."""
    url = "%s/images?%s" % (API, urllib.parse.urlencode({"modelVersionId": version_id, "sort": "Most Reactions",
                                                        "period": "AllTime", "browsingLevel": 31, "withMeta": "true", "limit": 100}))
    out, seen = [], set()
    for _ in range(pages):                                   # up to 100 images a page, until enough prompts are found
        data = _get(url)
        for it in data.get("items") or []:
            m = it.get("meta") or {}
            p = clean_prompt(m.get("prompt"))
            if len(p) < 8 or p.lower() in seen:
                continue
            seen.add(p.lower())
            out.append({"prompt": p[:1500], "negative": clean_prompt(m.get("negativePrompt"))[:800],
                        "sampler": m.get("sampler"), "cfg": m.get("cfgScale"), "steps": m.get("steps")})
        url = (data.get("metadata") or {}).get("nextPage")
        if len(out) >= want or not url:
            break
        time.sleep(0.5)
    return out[:want]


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


def _text(html, n=20000):
    """A Civitai description as plain text that keeps its paragraphs and list items (its pictures are left out)."""
    import html as _html
    s = re.sub(r"(?i)<br\s*/?>|</(p|div|h\d|li|ul|ol|blockquote|pre)>", "\n", str(html or ""))
    s = re.sub(r"(?i)<li[^>]*>", "\u2022 ", s)
    s = _html.unescape(re.sub(r"<[^>]+>", "", s))
    lines = [" ".join(l.split()) for l in s.replace("\r", "").split("\n")]
    s = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "..."


def model_of(path, log=print):
    """(Civitai model number, version number, base model) of a model file you have, or None when Civitai does not
    know it. Read once per file (older remembered answers did not keep the model number: those are read again)."""
    e = lora_info(path, log)
    if e and (not e.get("model_id") or "published" not in e):
        e = lora_info(path, log, refresh=True)
    return (e["model_id"], e.get("version_id"), e.get("base_model")) if e and e.get("model_id") else None


def version_info(version_id):
    """{"name", "notes", "published", "base_model", "model_id"} of one version on a Civitai model page (its own name
    and notes, which say how it differs from the page's other versions), or None. Kept in civitai_cache.json."""
    if not version_id:
        return None
    cache = _load()
    got = cache.setdefault("versions", {}).get(str(version_id))
    if got is not None and time.time() - got.get("fetched", 0) < STALE_DAYS * 86400:
        return got
    try:
        v = _get("%s/model-versions/%s" % (API, version_id))
    except Exception:
        return got
    got = {"fetched": time.time(), "name": v.get("name"), "notes": _plain(v.get("description"), 400),
           "published": (v.get("publishedAt") or "")[:10], "base_model": v.get("baseModel"), "model_id": v.get("modelId")}
    cache["versions"][str(version_id)] = got
    _save(cache)
    return got


def hashed(path):
    """True when this file's fingerprint is already known (finding it for a large file takes a while)."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    return "%s|%d|%d" % (os.path.abspath(path).lower(), st.st_size, int(st.st_mtime)) in (_load().get("hashes") or {})


def lora_info(path, log=print, refresh=False):
    """What a LoRA file was made for, from its Civitai page: {"name", "base_model", "trigger_words", "tags", "about",
    "page"} or None when Civitai does not know the file. Only the file's fingerprint and its Civitai model number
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
                         model_id=v.get("modelId"), version_id=v.get("id"), published=(v.get("publishedAt") or "")[:10],
                         version_notes=_plain(v.get("description"), 400),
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
                        entry["page"] = _plain(m.get("description"), 2500)   # read for its recommended strength
                except Exception:
                    pass
        cache["loras"][h] = entry
        _save(cache)
        return entry if entry.get("name") else None
    except Exception as e:
        _save(cache)
        log("  Civitai lookup failed for %s: %s" % (os.path.basename(path), e))
        return None


_FORMAT_WORDS = re.compile(r"(?i)\b(gguf|ggml|safetensors|fp8|fp16|bf16|nvfp4|fp4|int8|int4|w4a8|q\d(_[a-z0-9]+)*|"
                           r"quants?|quantized|quantised|pruned|version|convert(ed)?|ema)\b")


def original_page(entry, log=print):
    """For a model whose own Civitai page says little (a GGUF or other converted copy that points to the original),
    the page of the model it was made from: the same maker's model with the same name once format words are taken
    out. Returns its text ("" when there is none). Kept in the entry."""
    if not entry or entry.get("original_page") is not None:
        return (entry or {}).get("original_page") or ""
    entry["original_page"] = ""
    if len(str(entry.get("page") or entry.get("about") or "")) >= 400 or not entry.get("model_id"):
        return ""
    def bare(name):
        return " ".join(re.sub(r"[^a-z0-9]+", " ", _FORMAT_WORDS.sub(" ", str(name or "")).lower()).split())
    try:
        m = _get("%s/models/%s" % (API, entry["model_id"]))
        maker = ((m.get("creator") or {}).get("username") or "").strip()
        words = " ".join(_FORMAT_WORDS.sub(" ", str(m.get("name") or "")).split())
        if len(bare(words)) < 3:
            return ""
        # the same maker's model of that name, else one of exactly that name for the same base model (a copy is
        # often posted by someone else)
        asks = ([{"username": maker, "query": words, "limit": 5, "nsfw": "true"}] if maker else []) + [
            dict({"query": words, "limit": 20, "types": m.get("type") or "Checkpoint", "nsfw": "true"},
                 **({"baseModels": entry["base_model"]} if entry.get("base_model") else {}))]
        found = {"items": []}
        for q in asks:
            got = [x for x in (_get("%s/models?%s" % (API, urllib.parse.urlencode(q))).get("items") or [])
                   if x.get("id") != entry["model_id"] and bare(x.get("name")) == bare(words)]
            if got:
                found = {"items": sorted(got, key=lambda x: -((x.get("stats") or {}).get("downloadCount") or 0))}
                break
        for other in found.get("items") or []:
            if other.get("id") != entry["model_id"]:
                text = _plain(other.get("description"), 2500)
                if len(text) > len(str(entry.get("page") or "")):
                    entry["original_page"] = text
                    entry["original_name"] = other.get("name")
                    break
    except Exception as e:
        log("  could not read the original model's Civitai page: %s" % e)
    return entry["original_page"]


def known_base_model(path):
    """The Civitai family of an installed model file, only if it was looked up before (no fingerprinting, no web)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    cache = _load()
    h = (cache.get("hashes") or {}).get("%s|%d|%d" % (os.path.abspath(path).lower(), st.st_size, int(st.st_mtime)))
    return ((cache.get("versions") or {}).get(h) or {}).get("base_model") if h else None


def family(base_model):
    """A Civitai base-model name and the other names Civitai uses for the same family, learned from installed LoRAs
    that fit a model filed under another name (comfy_facts.learn_same)."""
    import comfy_facts
    return [base_model] + comfy_facts.same_family(base_model) if base_model else []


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


_DOWNLOADABLE = {}


def _early_access(version):
    """Whether Civitai still keeps this version's file in early access. Its version page does not always say, so with
    a Civitai key (CIVITAI_TOKEN) the file itself is asked for its first byte: early access answers 403 "Early
    Access". Without a key that cannot be told (False)."""
    if version.get("earlyAccessEndsAt") or version.get("earlyAccessConfig"):
        return True
    key = os.environ.get("CIVITAI_TOKEN") or os.environ.get("CIVITAI_API_KEY")
    files = version.get("files") or []
    f = next((x for x in files if x.get("primary")), files[0] if files else {})
    url = f.get("downloadUrl") or version.get("downloadUrl")
    if not key or not url or not urllib.parse.urlparse(url).netloc.endswith("civitai.com"):
        return False
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyJudge/1.0", "Authorization": "Bearer " + key,
                                               "Range": "bytes=0-0"})
    import comfy_fit                                  # its opener never lets the key follow a redirect off the site
    try:
        with comfy_fit.open_url(req, timeout=30):
            return False
    except urllib.error.HTTPError as e:
        try:
            said = e.read(400).decode("utf-8", "replace")
        except Exception:
            said = ""
        return e.code == 403 and "early access" in said.lower()
    except Exception:
        return False


def downloadable(version_id):
    """(True, "") when Civitai lets this model version's file be downloaded; (False, why) when its creator allows it
    only in Civitai's own online generator, or it is still early access (paid or limited). The search listing does
    not say: its own version page does. True when that cannot be checked (the download then says what is wrong)."""
    if not version_id:
        return True, ""
    if version_id not in _DOWNLOADABLE:
        try:
            v = _get("%s/model-versions/%s" % (API, version_id))
            usage, avail = v.get("usageControl"), v.get("availability")
            if usage and usage != "Download":
                _DOWNLOADABLE[version_id] = (False, "its creator allows it only in Civitai's online generator "
                                                    "(downloads are switched off)")
            elif avail in ("EarlyAccess", "Private") or _early_access(v):
                _DOWNLOADABLE[version_id] = (False, "it is %s on Civitai" % (
                    "private" if avail == "Private" else "still early access (unlocked with Civitai's Buzz)"))
            else:
                _DOWNLOADABLE[version_id] = (True, "")
        except Exception:
            return True, ""
    return _DOWNLOADABLE[version_id]


def search(query, kind="LORA", base_model="", limit=8, log=print):
    """Models on Civitai matching a few words, for one base model ("Pony", "Qwen 2.1"...): [{"name", "kind",
    "base_model", "file", "size_mb", "url" (its page), "download" (direct file link), "downloads", "tags", "about",
    "description" (its full description as text), "trigger_words"}], most downloaded first. Sends only the search words, the kind and the base model name.
    LoRAs: also those Civitai files under another name whose layers fit the same models (family). Checkpoints: only
    that family - models that merely share an architecture can still be made for quite different pictures."""
    names = family(base_model) if kind == "LORA" else ([base_model] if base_model else [])
    # Civitai's own flag for searching every content rating: without it, its higher ratings are left out
    params = [("query", query), ("types", kind), ("sort", "Most Downloaded"), ("limit", limit), ("nsfw", "true")] + \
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
        out.append({"name": m.get("name"), "kind": m.get("type"), "base_model": v.get("baseModel"), "version_id": v.get("id"),
                    "model_id": m.get("id"), "version_name": v.get("name"), "published": (v.get("publishedAt") or "")[:10],
                    "version_notes": _plain(v.get("description"), 400),
                    "file": f["name"], "size_mb": round((f.get("sizeKB") or 0) / 1024),
                    "url": "https://civitai.com/models/%s?modelVersionId=%s" % (m.get("id"), v.get("id")),
                    "download": v.get("downloadUrl") or f.get("downloadUrl"),
                    "downloads": (m.get("stats") or {}).get("downloadCount") or 0,
                    "tags": [t if isinstance(t, str) else t.get("name", "") for t in (m.get("tags") or [])][:8],
                    "about": _plain(m.get("description"), 300),
                    "description": "\n\n".join(x for x in (
                        _text(m.get("description")),
                        ("About this version (%s):\n%s" % (v.get("name") or "", _text(v.get("description"))))
                        if _text(v.get("description")) else "") if x),
                    "trigger_words": [w for w in (v.get("trainedWords") or []) if w][:6],
                    "sha256": ((f.get("hashes") or {}).get("SHA256") or "").lower() or None})
    return out
