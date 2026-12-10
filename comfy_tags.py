#!/usr/bin/env python3
"""
comfy_tags.py - Danbooru's tag dictionary, so prompts for models trained on Danbooru tags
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

WEIGHT = re.compile(r"^\((.+?)(?::\s*([\d.]+))?\)$")
def _stems(text):
    return {w[:max(4, len(w) - 3)] for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) >= 3 and w not in _SKIP}


def relevant(tag, *texts):
    """True when every word of the tag (by its stem) is said in one of the texts: 'finger in own mouth' fits
    'entire finger in her mouth'; 'fingerless gloves' does not (nobody said gloves)."""
    have = set()
    for t in texts:
        have |= _stems(t)
    need = _stems(norm(tag).replace("_", " ")) - _stems("own")
    return bool(need) and need <= have


def negates(tag, phrase):
    """True when the tag says the opposite of a word the phrase uses: 'faceless' or 'no hands' for 'clock face' /
    'hands on the clock' (unless the phrase itself says without / no / -less)."""
    p = norm(phrase).replace("_", " ")
    if re.search(r"\b(no|without|lacking|missing)\b|less\b", p):
        return False
    words = set(p.split())
    t = norm(tag).replace("_", " ").split()
    for i, w in enumerate(t):
        if w.endswith("less") and len(w) > 6 and (w[:-4] in words or w[:-4] + "s" in words):
            return True
        if w in ("no", "without") and i + 1 < len(t) and (t[i + 1] in words or t[i + 1].rstrip("s") in words):
            return True
    return False


def fits_phrase(b, tag, phrase):
    """A tag chosen for a phrase says (at least half of) the phrase's own words, through the tag or one of its aliases:
    'bending at the waist' -> 'bent over' (alias 'bending over') fits; 'detailed hands' -> 'absurdly detailed
    composition' does not."""
    t = norm(tag)
    have = _stems(phrase)
    for name in [t] + [a for a, c in b["aliases"].items() if c == t]:
        need = _stems(name.replace("_", " "))
        if need and len(need & have) * 2 >= len(need):
            return True
    return False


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


LEAD = []          # terms the model's own prompts always start with (learned from them; set by the loop)


def split_prompt(prompt):
    """Comma-separated terms, with any (term:weight) kept as ("term", weight or None)."""
    out = []
    lead = re.compile(r"(?<![\w])(%s)(?![\w])" % "|".join(re.escape(x) for x in LEAD), re.I) if LEAD else None
    for raw in re.split(r",(?![^()]*\))", prompt or ""):
        t = raw.strip()
        if not t:
            continue
        # "<lead> <lead> 1girl sitting" (no commas): the model's lead terms are terms of their own, the rest a phrase
        if lead and not t.startswith("(") and lead.search(t) and lead.sub(" ", t).strip(" ,"):
            out += [(c, None) for c in lead.findall(t)]
            t = re.sub(r"\s+", " ", lead.sub(" ", t)).strip(" ,")
        m = WEIGHT.match(t)
        if m and not re.search(r"\\\)$", t):
            out.append((m.group(1).strip(), float(m.group(2)) if m.group(2) else 1.1))
        else:
            out.append((t, None))
    return out


def join_prompt(terms):
    """The terms back as one prompt. A tag that appears twice (often with two weights, after several rounds of
    re-weighting) is kept once, where it first appeared, with its strongest weight."""
    merged, order = {}, []
    for t, w in terms:
        k = re.sub(r"[\s_]+", " ", str(t).strip().lower())
        if k not in merged:
            merged[k] = [t, w]
            order.append(k)
        elif w and (not merged[k][1] or w > merged[k][1]):
            merged[k][1] = w
    terms = [tuple(merged[k]) for k in order]
    parts = []
    for t, w in terms:
        parts.append("(%s:%s)" % (t, ("%.2f" % w).rstrip("0").rstrip(".")) if w and abs(w - 1.0) > 0.01 else t)
    return ", ".join(dict.fromkeys(parts))


MAX_NEGATIVE = 40          # terms; past this a negative prompt dilutes itself


def tidy_negative(negative, goal=""):
    """(negative, dropped): each term once, and a list that ran on cut back (which terms fight the request is checked
    by the LM Studio model: comfy_style.review_prompt)."""
    keep, drop, seen = [], [], set()
    for t, w in split_prompt(negative):
        n = norm(t).replace("_", " ")
        if len(n.strip()) < 2 or not re.search(r"\w", n):
            drop.append(t or "(empty)")                # a stray character (a model's output glitch) is not a term
            continue
        if n in seen:
            continue                                   # the same term twice adds nothing
        seen.add(n)
        keep.append((t, w))
    if len(keep) > MAX_NEGATIVE:
        # a list this long is a model that did not stop: its first terms are the ones chosen with care, and the last
        # ones are what the judge added for problems it saw - the middle goes
        cut = keep[MAX_NEGATIVE - 10:len(keep) - 10]
        drop += [t for t, _w in cut[:3]] + (["... %d more" % (len(cut) - 3)] if len(cut) > 3 else [])
        keep = keep[:MAX_NEGATIVE - 10] + keep[len(keep) - 10:]
    return join_prompt(keep), drop
