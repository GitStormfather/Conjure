#!/usr/bin/env python3
"""
comfy_tags.py - Danbooru's tag dictionary, so prompts for tag-trained models (Pony, Illustrious, NoobAI, Animagine...)
use tags that really exist.

Those models learned from pictures labelled with Danbooru tags. A tag like "bent over" moves the picture; the same
idea written as "bending at the waist" barely does. This module keeps Danbooru's public list of general tags (the
~30,000 most used) and its aliases ("bending over" -> "bent over") in tags_danbooru.json, downloaded once from
Danbooru's public API. Only the tag list is downloaded; nothing about your prompts is sent. Standard library only.
"""
import json, os, re, time, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "tags_danbooru.json")
API = "https://danbooru.donmai.us"
TAG_PAGES = 30          # x1000 general tags, most used first (the last page still has tags used ~60 times)
ALIAS_PAGES = 15
_BOOK = {}

# Pony's own control tags: kept as written, never looked up
CONTROL = re.compile(r"^(score_\d+(_up)?|source_\w+|rating_\w+)$", re.I)
WEIGHT = re.compile(r"^\((.+?)(?::\s*([\d.]+))?\)$")


def norm(term):
    """'Bent Over' / 'bent_over' / ' bent  over ' -> 'bent_over' (Danbooru's spelling)."""
    t = str(term).strip().lower().replace("\\(", "(").replace("\\)", ")")
    return re.sub(r"[\s_]+", "_", t).strip("_")


def show(tag):
    """How a tag is written in a prompt: spaces, and brackets escaped so they are not read as weights."""
    return tag.replace("_", " ").replace("(", "\\(").replace(")", "\\)") if len(tag) > 3 else tag


def _get(path, params):
    url = "%s/%s?%s" % (API, path, urllib.parse.urlencode(params))
    req = urllib.request.Request(url, headers={"User-Agent": "Conjure/1.0 (tag list)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def download(log=print, path=None):
    """Fetch the tag list and aliases from Danbooru's public API (about 45 small requests). Returns the book."""
    path = path or FILE
    tags, aliases = {}, {}
    log("  downloading Danbooru's tag list once (so prompts use real tags; nothing about your prompt is sent)...")
    for page in range(1, TAG_PAGES + 1):
        rows = _get("tags.json", {"search[category]": 0, "search[order]": "count", "limit": 1000, "page": page,
                                  "only": "name,post_count"})
        if not rows:
            break
        for r in rows:
            tags[r["name"]] = int(r.get("post_count") or 0)
        time.sleep(0.4)
    for page in range(1, ALIAS_PAGES + 1):
        rows = _get("tag_aliases.json", {"search[status]": "active", "search[consequent_tag][category]": 0,
                                         "limit": 1000, "page": page, "only": "antecedent_name,consequent_name"})
        if not rows:
            break
        for r in rows:
            if r.get("consequent_name") in tags:
                aliases[r["antecedent_name"]] = r["consequent_name"]
        time.sleep(0.4)
    if len(tags) < 1000:
        raise RuntimeError("Danbooru returned only %d tags" % len(tags))
    book = {"source": API, "fetched": time.strftime("%Y-%m-%d"), "tags": tags, "aliases": aliases}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False)
    os.replace(tmp, path)
    log("  %d tags and %d aliases saved in %s" % (len(tags), len(aliases), os.path.basename(path)))
    return book


def book(log=print, allow_download=True, path=None):
    """The tag book ({"tags": {name: posts}, "aliases": {name: name}}), or None when it is missing and cannot be got."""
    path = path or FILE
    if _BOOK.get("path") == path:
        return _BOOK["book"]
    b = None
    try:
        with open(path, encoding="utf-8") as f:
            b = json.load(f)
    except (OSError, ValueError):
        if allow_download:
            try:
                b = download(log, path)
            except Exception as e:
                log("  could not download the tag list (%s): prompts are written without checking tags" % e)
    if b:
        b["_words"] = _word_index(b["tags"])
        _BOOK.update(path=path, book=b)
    return b


def _word_index(tags):
    idx = {}
    for t in tags:
        for w in set(re.findall(r"[a-z0-9]+", t)):
            if len(w) >= 3:
                idx.setdefault(w, []).append(t)
    return idx


def canonical(b, term):
    """The real tag for a term (its alias resolved), or None if Danbooru has no such tag."""
    n = norm(term)
    if not n:
        return None
    if n in b["tags"]:
        return n
    a = b["aliases"].get(n)
    if a:
        return a
    if n.endswith("s") and n[:-1] in b["tags"]:          # "fields" -> "field"
        return n[:-1]
    return None


_SKIP = {"the", "and", "with", "her", "his", "its", "their", "who", "very", "some", "into", "onto", "from", "that", "this"}


def candidates(b, phrase, n=12):
    """Existing tags that may say what a phrase means, most likely first. A tag scores for every word (or word stem:
    'bending' finds 'bent_over' through its alias 'bending_over') it shares with the phrase, rare words counting more
    than common ones ('viewer' says more than 'girl'); tags made mostly of the phrase's words, and much-used tags,
    come first."""
    import math
    words = [w for w in re.findall(r"[a-z0-9]+", phrase.lower()) if len(w) >= 3 and w not in _SKIP]
    if not words:
        return []
    scores = {}
    for w in words:
        s = w[:max(4, len(w) - 3)]
        pool = set(b["_words"].get(w, []))
        pool |= {t for k, v in b["_words"].items() if k != w and k.startswith(s) for t in v}
        for a, c in b["aliases"].items():          # alias names carry other wordings of a tag
            if any(p == w or p.startswith(s) for p in a.split("_")):
                pool.add(c)
        weight = 1.0 / math.log(len(pool) + 2)
        for t in pool:
            scores[t] = scores.get(t, 0) + weight
    def rank(t):
        parts = len(re.findall(r"[a-z0-9]+", t)) or 1
        return -(scores[t] * (0.6 + 0.4 / parts) + 0.02 * math.log(b["tags"].get(t, 1) + 1))
    ranked = sorted(scores, key=rank)
    return [t for t in ranked if b["tags"].get(t, 0) >= 50][:n]


def split_prompt(prompt):
    """Comma-separated terms, with any (term:weight) kept as ("term", weight or None)."""
    out = []
    for raw in re.split(r",(?![^()]*\))", prompt or ""):
        t = raw.strip()
        if not t:
            continue
        m = WEIGHT.match(t)
        if m and not re.search(r"\\\)$", t):
            out.append((m.group(1).strip(), float(m.group(2)) if m.group(2) else 1.1))
        else:
            out.append((t, None))
    return out


def join_prompt(terms):
    parts = []
    for t, w in terms:
        parts.append("(%s:%s)" % (t, ("%.2f" % w).rstrip("0").rstrip(".")) if w and abs(w - 1.0) > 0.01 else t)
    return ", ".join(dict.fromkeys(parts))


def allowed_control(tag, goal):
    """Pony's source_/rating_ tags change WHAT is drawn (source_pony means My Little Pony art; rating_ sets how
    explicit it is): only kept when the request asks for that. Score tags are always fine."""
    t = norm(tag)
    if t.startswith("score_"):
        return True
    g = (goal or "").lower()
    if t.startswith("source_"):
        kind = t[len("source_"):]
        return bool(re.search(r"\b%s\w*" % re.escape(kind[:5]), g))
    if t.startswith("rating_"):
        kind = t[len("rating_"):]
        words = {"safe": r"\b(safe|sfw|wholesome|family)\b", "questionable": r"\b(questionable)\b",
                 "explicit": r"\b(explicit)\b"}.get(kind, re.escape(kind))
        return bool(re.search(words, g))
    return True
