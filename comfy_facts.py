"""What Conjure has learned about model files and model families, so no list of model names has to say it.

Facts come from the files themselves (their headers), from ComfyUI's own example workflows (which files a video
template uses, which LoRAs a few-step template needs), from earlier runs, and - for what none of those tell - from
the loaded LM Studio model reading web search results and its own knowledge. Everything is kept in model_facts.json,
so each file or family is looked into once.

ASK and SEARCH are set by the loop: ASK(text, schema) -> dict or None, SEARCH(query) -> [(url, title, snippet)].
"""
import json
import os
import re
import time

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_facts.json")
ASK = None
SEARCH = None
_DATA = {}


def _load():
    if not _DATA:
        try:
            with open(FILE, encoding="utf-8") as f:
                _DATA.update(json.load(f))
        except (OSError, ValueError):
            pass
        for k in ("files", "families"):
            _DATA.setdefault(k, {})
    return _DATA


def _save():
    try:
        tmp = FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_DATA, f, indent=1, ensure_ascii=False)
        os.replace(tmp, FILE)
    except OSError:
        pass


def _key(name):
    return os.path.basename(str(name or "").replace("\\", "/"))


def get(name):
    """Everything known about one file (by its file name): {"arch", "media", "speed", "family", ...}."""
    return dict(_load()["files"].get(_key(name)) or {})


def put(name, **facts):
    k = _key(name)
    if not k:
        return
    d = _load()["files"].setdefault(k, {})
    new = {a: b for a, b in facts.items() if b not in (None, "") and d.get(a) != b}
    if new:
        d.update(new, at=time.time())
        _save()


def arch(name):
    """The architecture last read from this file's header (also for a file seen before under the same name), or ""."""
    return get(name).get("arch", "")


def _search(query, n=5):
    if not SEARCH:
        return []
    try:
        return [(t, s) for _u, t, s in SEARCH(query)[:n]]
    except Exception:
        return []


def _evidence(name, extra=""):
    found = _search("%s model" % re.sub(r"[_\-.]+", " ", re.sub(r"\.\w+$", "", _key(name))))
    return (extra + ("\nWEB SEARCH RESULTS ABOUT IT:\n" + "\n".join("- %s: %s" % x for x in found) if found else "")
            ) or "(nothing found)"


MEDIA_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["makes"], "properties": {
    "makes": {"type": "string", "enum": ["videos", "still pictures", "sound or music", "3D objects", "not a picture or video generator", "unknown"]}}}


def media(name, evidence="", ask=True):
    """"video" or "image" (None for sound, 3D or anything else): what a generator model file makes - from ComfyUI's templates that use it or earlier runs,
    else asked of the loaded model (its own knowledge and a web search). None when nothing tells."""
    rec = get(name)
    m = rec.get("media")
    if not m or rec.get("media_from") == "the LM Studio model":
        # a guess gives way to evidence: a file with exactly the same weight layout whose media a ComfyUI template shows
        same = layout_media(name)
        if same and same != m:
            put(name, media=same, media_from="a file with the same weight layout in ComfyUI's example workflows")
            m = same
    if m in ("image", "video"):
        return m
    if m or not ask or not ASK:
        return None
    r = ASK("A model file for ComfyUI: %s\n%s\n\nWhat does this model make: videos, still pictures, sound or music, 3D objects, or something else? Use the evidence and "
            "what you know about this model or the model it is a copy or fine-tune of. JSON {\"makes\": ...}"
            % (_key(name), _evidence(name, evidence)), MEDIA_SCHEMA)
    got = {"videos": "video", "still pictures": "image", "sound or music": "audio", "3D objects": "3d",
           "not a picture or video generator": "other"}.get(
        (r or {}).get("makes"))
    if got:
        put(name, media=got, media_from="the LM Studio model")
    return got if got in ("video", "image") else None


def layout_media(name):
    """What files with exactly this file's weight layout make, when ComfyUI's example workflows show it and they agree;
    None otherwise. Only exact layouts count (a 'layout-...' fingerprint of every tensor): a broad architecture name is
    shared by models that do different jobs (a pose detector built on a picture model, say)."""
    arch = get(name).get("arch") or ""
    if not arch.startswith("layout-"):
        return None
    key = _key(name)
    seen = {f.get("media") for k, f in _load()["files"].items()
            if k != key and f.get("arch") == arch and f.get("media")
            and str(f.get("media_from", "")).startswith("ComfyUI")}
    return seen.pop() if len(seen) == 1 else None


def is_video(name, evidence="", ask=True):
    return media(name, evidence, ask) == "video"


SPEED_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["speed"], "properties": {
    "speed": {"type": "boolean"}}}


def is_speed_lora(name, evidence="", ask=True):
    """True for a LoRA made to let a model sample in a few steps (a distilled / turbo / lightning-type adapter) rather
    than to change what is drawn: from ComfyUI's few-step templates that need it, earlier answers, else the loaded
    model's reading of the file name, its metadata and a web search."""
    known = get(name).get("speed")
    if known is not None or not ask or not ASK:
        return bool(known)
    r = ASK("A LoRA file for ComfyUI: %s\n%s\n\nIs it a SPEED adapter: made so the model needs only a few sampling "
            "steps (a step-distillation LoRA), rather than to change what the pictures show or their style? Use the "
            "evidence and what you know. JSON {\"speed\": true or false}" % (_key(name), _evidence(name, evidence)),
            SPEED_SCHEMA)
    if r and isinstance(r.get("speed"), bool):
        speed = r["speed"]
        if speed and not SPEED_WORDS.search("%s %s" % (_key(name), _evidence(name, evidence))):
            speed = False            # a guess: a speed LoRA's name or page says so (steps, turbo, distilled...)
        put(name, speed=speed)
        return speed
    return False


# what the name or page of a few-step adapter says about it
SPEED_WORDS = re.compile(r"(?i)(\d+\s*-?\s*steps?|\bsteps?\b|distill|turbo|lightning|lightx2v|\blcm\b|hyper|\bfast\b|"
                         r"rapid|accelerat|causvid|few[- ]step|\bspeed)")


FAMILY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["family"], "properties": {
    "family": {"type": "string", "maxLength": 80}}}


def family(name, header_arch="", choices=(), ask=True):
    """The model family of a file, as the model sites name it (one of choices when given, e.g. Civitai's base-model
    names): earlier answers, else the loaded model's reading of the file name, its header and a web search. ""."""
    known = get(name).get("family")
    if known or not ask or not ASK:
        return known or ""
    pick = ("\nAnswer with one of these names exactly, or \"unknown\": %s" % ", ".join(choices)) if choices else \
        "\nAnswer with the family's usual name (e.g. as model sites list it), or \"unknown\"."
    r = ASK("A model file for ComfyUI: %s%s\n%s\n\nWhich model family is it (the original model it is a copy, "
            "quantization or fine-tune of)?%s JSON {\"family\": ...}" % (
                _key(name), (" (its weights are laid out like a %r model)" % header_arch) if header_arch else "",
                _evidence(name), pick), FAMILY_SCHEMA)
    f = str((r or {}).get("family") or "").strip()
    if f and f.lower() != "unknown" and (not choices or f in choices):
        put(name, family=f)
        return f
    return ""


def same_family(civitai_name):
    """Other names the model sites use for the same family (learned from files that fit each other)."""
    for group in _load()["families"].get("same", []):
        if civitai_name in group:
            return [g for g in group if g != civitai_name]
    return []


def learn_same(a, b):
    """Two family names seen on files that fit each other (a LoRA whose layers match the base model)."""
    if not a or not b or a == b:
        return
    groups = _load()["families"].setdefault("same", [])
    hit = [g for g in groups if a in g or b in g]
    merged = sorted(set([a, b]).union(*hit)) if hit else sorted([a, b])
    rest = [g for g in groups if g not in hit]
    if hit and merged == sorted(hit[0]) and len(hit) == 1:
        return
    _load()["families"]["same"] = rest + [merged]
    _save()


BASES_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["repos"], "properties": {
    "repos": {"type": "array", "items": {"type": "string", "maxLength": 100}, "maxItems": 6}}}


def hf_bases(family_name, candidates):
    """Hugging Face repositories of a family's original release(s), which LoRAs and fine-tunes there name as their base
    model. candidates: [(repo, about)] found by a Hugging Face search; the loaded model picks. Remembered."""
    known = _load()["families"].setdefault("hf_bases", {})
    if family_name in known:
        return list(known[family_name])
    if not ASK or not candidates:
        return []
    r = ASK("The model family %r (as Civitai names it). Hugging Face repositories found for it:\n%s\n\nWhich of them are "
            "the family's ORIGINAL official releases (the base models other repositories fine-tune, quantize or train "
            "LoRAs for), not copies, quantizations, fine-tunes or LoRAs? JSON {\"repos\": [...]}, [] if none."
            % (family_name, "\n".join("- %s%s" % (r_, (": " + a)[:160] if a else "") for r_, a in candidates)),
            BASES_SCHEMA)
    have = {c for c, _a in candidates}
    repos = [x for x in (r or {}).get("repos") or [] if x in have]
    if r is not None:
        known[family_name] = repos
        _save()
    return repos


def families():
    """The family names whose Hugging Face base repositories are known."""
    return list(_load()["families"].get("hf_bases", {}))


SPEED_FOR_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["speed", "for_this_model", "steps"],
                    "properties": {"speed": {"type": "boolean"}, "for_this_model": {"type": "boolean"},
                                   "steps": {"type": "integer", "minimum": 0, "maximum": 100}}}


def speed_for(lora, base, evidence=""):
    """{"speed": bool, "for_this_model": bool, "steps": n or 0} for a LoRA whose layers fit the base model: is it a
    speed adapter, and one made for THIS model (a step-distillation LoRA is made for one exact model; another model of
    the same layout, such as its editing sibling, is not the same)? Answered once by the loaded model from the file
    names, the LoRA's metadata and Civitai page, and a web search; remembered. None when it cannot be answered."""
    d = get(lora).get("speed_for") or {}
    b = _key(base)
    if b in d:
        return d[b]
    if get(lora).get("speed") is False:
        return {"speed": False, "for_this_model": False, "steps": 0}
    if not ASK:
        return None
    r = ASK("LoRA file: %s\nBase model file it would be used with: %s\n%s\n\nJSON: speed = is this LoRA a SPEED adapter "
            "(made so a model needs only a few sampling steps), not one that changes what is drawn; for_this_model = "
            "was it made for this exact base model (the same model, any precision or quantization) - a speed adapter "
            "for another release or variant of the model (an edit version, another version number) is not; steps = "
            "the number of sampling steps it is made for, or 0 if not known." % (
                _key(lora), b, _evidence(lora, evidence)), SPEED_FOR_SCHEMA)
    if not r or not isinstance(r.get("speed"), bool):
        return None
    speed = r["speed"] and bool(SPEED_WORDS.search("%s %s" % (_key(lora), _evidence(lora, evidence))))
    out = {"speed": speed, "for_this_model": r.get("for_this_model") is True, "steps": int(r.get("steps") or 0)}
    d[b] = out
    put(lora, speed_for=dict(d), **({"speed": True} if out["speed"] else {}))
    return out


STRENGTH_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["stated", "low", "high"], "properties": {
    "stated": {"type": "boolean"}, "low": {"type": "number"}, "high": {"type": "number"}}}


def lora_strength(name, text, ask=True):
    """The strength a LoRA's own page recommends FOR THIS LoRA, as "0.8" or "0.6-0.85", or "" when it states none.
    Read once by the loaded model (a page often gives numbers for other files it was used with, which a pattern would
    pick up) and kept in model_facts.json."""
    have = get(name)
    if "strength" in have or not ask or not ASK or not text:
        return have.get("strength", "")
    r = ASK("A LoRA file: %s\nITS PAGE SAYS:\n%s\n\nDoes the page recommend a strength (weight) for THIS LoRA itself? "
            "Numbers given for other files it was used with (another LoRA, a speed adapter, a model) do not count. "
            "JSON: stated = true only if a strength for this LoRA is stated; low and high = the recommended range (the same "
            "number twice for a single value; 0 when not stated)." % (_key(name), str(text)[:2500]), STRENGTH_SCHEMA)
    if not r:
        return ""
    lo, hi = r.get("low") or 0, r.get("high") or 0
    ok = r.get("stated") and 0 < lo <= hi <= 5
    value = ("%g" % lo if lo == hi else "%g-%g" % (lo, hi)) if ok else ""
    put(name, strength=value)
    return value


ABOUT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["about"], "properties": {
    "about": {"type": "string", "maxLength": 240}}}


def describe(name, evidence="", ask=True):
    """One or two plain sentences on what a model file is and does (what it makes, from what input, which model
    family), for a download question. Asked once of the loaded model with a web search, kept in model_facts.json."""
    have = get(name).get("about")
    if have or not ask or not ASK:
        return have or ""
    r = ASK("A model file for ComfyUI: %s\n%s\n\nIn one or two plain sentences for someone deciding whether to "
            "download it: what is it and what does it do (what it makes, from what input, which model it belongs to)? "
            "Say only what the evidence or your knowledge supports, in your own words; leave out anything that is not "
            "about the model itself (where or how it was trained, websites or services to run it on, thanks, "
            "promotions). JSON {\"about\": ...}" % (_key(name), _evidence(name, evidence)),
            ABOUT_SCHEMA)
    about = str((r or {}).get("about") or "").strip()
    if about:
        put(name, about=about)
    return about

