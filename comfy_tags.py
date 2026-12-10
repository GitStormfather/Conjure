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
CONTROL_IN = re.compile(r"(?<![\w])(score_\d+(?:_up)?|source_[a-z]+|rating_[a-z]+)(?![\w])", re.I)

# Tags that cannot all be true of one picture. A prompt holding two of them gets a muddle (the model averages them),
# so only the one the request means is kept.
CONFLICTS = [
    {"open_mouth", "closed_mouth", "parted_lips"},
    {"finger_in_own_mouth", "finger_to_mouth", "finger_to_own_chin", "shushing"},
    {"closed_eyes", "half-closed_eyes", "one_eye_closed", "wide-eyed"},
    {"sitting", "standing", "lying", "kneeling", "squatting", "on_back", "on_stomach", "on_side", "all_fours"},
    {"smile", "frown", "crying", "angry", "expressionless"},
    {"looking_at_viewer", "looking_away", "looking_back", "looking_down", "looking_up", "looking_to_the_side"},
    {"from_above", "from_below", "from_side", "from_behind"},
    {"day", "night", "blue_sky", "daylight", "sunlight", "sunset", "sunrise", "dusk", "dawn", "evening", "morning"},
    {"indoors", "outdoors"},
    {"long_hair", "short_hair", "medium_hair", "very_long_hair"},
    {"1girl", "2girls", "3girls", "multiple_girls"}, {"1boy", "2boys", "3boys", "multiple_boys"},
    {"solo", "multiple_girls", "multiple_boys", "2girls", "2boys"},
    # one weapon asked for: each kind named makes another one appear in the picture
    {"longsword", "greatsword", "broadsword", "katana", "rapier", "claymore", "zweihander", "saber", "scimitar",
     "short_sword", "dual_wielding"},
    {"monochrome", "greyscale", "sepia", "colorful", "spot_color"},
]
# body positions: a phrase that says one ("sitting in a chair") must keep that tag, not only the object ("chair")
POSES = ("sitting", "standing", "kneeling", "lying", "squatting", "crouching", "walking", "running", "jumping",
         "leaning", "bent over", "all fours", "arms up", "hands up", "crossed arms", "crossed legs")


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


COUNT_TAGS = {"1girl", "1boy", "solo", "2girls", "2boys", "3girls", "3boys", "multiple_girls", "multiple_boys", "1other", "no_humans"}


def fits_phrase(b, tag, phrase):
    """A tag chosen for a phrase says (at least half of) the phrase's own words, through the tag or one of its aliases:
    'bending at the waist' -> 'bent over' (alias 'bending over') fits; 'detailed hands' -> 'absurdly detailed
    composition' does not."""
    t = norm(tag)
    if t in COUNT_TAGS:
        return True
    have = _stems(phrase)
    for name in [t] + [a for a, c in b["aliases"].items() if c == t]:
        need = _stems(name.replace("_", " "))
        if need and len(need & have) * 2 >= len(need):
            return True
    return False


def resolve_conflicts(terms, goal):
    """terms: [(tag, weight)]. Where tags contradict each other (open mouth + closed mouth), keep the one the request
    says most plainly (else the first) and drop the rest. Returns (terms, dropped)."""
    names = [norm(t) for t, w in terms]
    drop = set()
    for group in CONFLICTS:
        hit = [i for i, n in enumerate(names) if n in group and i not in drop]
        if len({names[i] for i in hit}) < 2:
            continue                                     # the same tag twice is not a contradiction
        said = [i for i in hit if relevant(names[i], goal)]
        keep = names[(said or hit)[0]]
        drop |= {i for i in hit if names[i] != keep}
    return [x for i, x in enumerate(terms) if i not in drop], [terms[i][0] for i in sorted(drop)]


def pose_tags(b, phrase, tags):
    """The body-position tag a phrase says that its tags left out ('sitting in chair' -> ['chair'] needs 'sitting')."""
    low = " " + re.sub(r"[^a-z ]+", " ", str(phrase).lower()) + " "
    have = " ".join(norm(t).replace("_", " ") for t in tags)
    out = []
    for p in POSES:
        if (" %s " % p) in low and p not in have:
            c = canonical(b, p)
            if c:
                out.append(c)
    return out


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
        # "score_9 score_8_up 1girl sitting" (no commas): the control tags are terms of their own, the rest is a phrase
        if not t.startswith("(") and CONTROL_IN.search(t) and CONTROL_IN.sub(" ", t).strip(" ,"):
            out += [(c, None) for c in CONTROL_IN.findall(t)]
            t = re.sub(r"\s+", " ", CONTROL_IN.sub(" ", t)).strip(" ,")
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


_FEMALE = re.compile(r"\b(girls?|wom[ae]n|females?|lady|ladies|she|her|hers|herself|queens?|princess(es)?|mother|sisters?|"
                     r"daughters?|wife|wives|brides?|witch(es)?|maids?|nuns?|actress|goddess|heroine|waitress|mom|grandma)\b", re.I)
_MALE = re.compile(r"\b(boys?|m[ae]n|males?|he|him|his|himself|guys?|kings?|princes?|father|brothers?|sons?|husbands?|"
                   r"gentlem[ae]n|actor|god|hero|waiter|dad|grandpa|monk|priest)\b", re.I)


def unasked_gender(terms, goal):
    """terms: [(tag, weight)]. Drop girl/boy tags (1girl, 2boys, multiple_girls, female_focus ...) when the request
    does not say the person is female / male ('a knight' is neither). 'solo' stays. Returns (terms, dropped)."""
    female, male = bool(_FEMALE.search(goal or "")), bool(_MALE.search(goal or ""))
    keep, drop = [], []
    for t, w in terms:
        n = norm(t)
        if re.fullmatch(r"\d+girls?|multiple_girls|female_focus", n) and not female:
            drop.append(t)
        elif re.fullmatch(r"\d+boys?|multiple_boys|male_focus", n) and not male:
            drop.append(t)
        else:
            keep.append((t, w))
    return keep, drop


_COLOUR_WORDS = re.compile(r"^(colou?r(ed|ful|s)?|full[ _]colou?r|vivid colou?rs?|saturated)$", re.I)
_MONO_ASK = re.compile(r"monochrome|greyscale|grayscale|black and white|black-and-white|b&w|sepia|lineart|line art|"
                       r"sketch|pencil|ink drawing|manga panel", re.I)


MAX_NEGATIVE = 40          # terms; past this a negative prompt dilutes itself


def tidy_negative(negative, goal):
    """(negative, dropped): negative terms that would fight the request - a colour word when the request does not ask
    for a black-and-white picture (it turns everything grey), or anything the request itself names."""
    import comfy_style
    want = comfy_style.request_style(goal)
    keep, drop, seen = [], [], set()
    for t, w in split_prompt(negative):
        n = norm(t).replace("_", " ")
        if n in seen:
            continue                                   # the same term twice adds nothing
        seen.add(n)
        if comfy_style.wanted(n, want):
            drop.append(t)                             # the style the request asks for
        elif _COLOUR_WORDS.match(n) and not _MONO_ASK.search(goal or ""):
            drop.append(t)
        elif len(n) > 2 and not re.search(r"\b(bad|low|worst|extra|missing|deformed|ugly|blurry|lowres|watermark|"
                                          r"signature|text|jpeg|artifact|mutated|poorly|cropped)\b", n) and relevant(n, goal):
            drop.append(t)
        else:
            keep.append((t, w))
    if len(keep) > MAX_NEGATIVE:
        # a list this long is a model that did not stop: its first terms are the ones chosen with care, and the last
        # ones are what the judge added for problems it saw - the middle goes
        cut = keep[MAX_NEGATIVE - 10:len(keep) - 10]
        drop += [t for t, _w in cut[:3]] + (["... %d more" % (len(cut) - 3)] if len(cut) > 3 else [])
        keep = keep[:MAX_NEGATIVE - 10] + keep[len(keep) - 10:]
    return join_prompt(keep), drop
