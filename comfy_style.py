#!/usr/bin/env python3
"""
comfy_style.py - which drawing style a model makes (photographic, anime/illustration, or both), and which one a
request asks for, so a model that only makes the other style is not used for it.

A model's style is read from the evidence Conjure already has: the prompts of its most-liked pictures on Civitai
(comfy_civitai.lookup) and its name there. No model is named here: the words below describe styles, not models.
Standard library only.
"""
import re

PHOTO = re.compile(r"\b(photo\w*|raw photo|realistic|realism|real life|dslr|35 ?mm|50 ?mm|85 ?mm|film grain|bokeh|"
                   r"skin (texture|pores|details?)|natural skin|cinematic still|candid|selfie|analog film|kodak|"
                   r"canon|nikon|sony a\d|f/\d)\b", re.I)
DRAWN = re.compile(r"\b(anime|manga|cartoon|toon|illustration|illustrated|2d|cel[ -]?shad\w*|comic|chibi|"
                   r"source_(anime|cartoon|furry)|lineart|line art|flat colou?rs?|digital painting|painting|drawing|"
                   r"sketch|watercolou?r|pixel art|vector art|ghibli|disney)\b", re.I)
# a request that says what it wants
WANT_DRAWN = re.compile(r"\b(anime|manga|cartoon|toon|illustration|illustrated|drawn|drawing|2d|cel[ -]?shad\w*|"
                        r"comic|chibi|painting|painted|watercolou?r|sketch|pixel art|lineart|line art|ghibli|"
                        r"disney|stylized|stylised)\b", re.I)
WANT_PHOTO = re.compile(r"\b(photo\w*|realistic|realism|real life|real-life|live[ -]action|dslr|documentary|"
                        r"film still|candid|selfie|raw)\b", re.I)


def request_style(goal):
    """"drawn", "photo" or "" (the request does not say, or says both)."""
    g = str(goal or "")
    d, p = bool(WANT_DRAWN.search(g)), bool(WANT_PHOTO.search(g))
    return "drawn" if d and not p else "photo" if p and not d else ""


def model_style(entry=None, name=""):
    """("photo" | "drawn" | "both" | "", why) for a base model, from its Civitai entry (name and the prompts of its
    most-liked pictures) and its file name. "" = nothing to tell from."""
    prompts = [str(x.get("prompt") or "") for x in (entry or {}).get("prompts") or []]
    title = " ".join(str(x) for x in ((entry or {}).get("model"), (entry or {}).get("version"), name) if x)
    title = re.sub(r"[_\-.]+", " ", title)
    t_photo, t_drawn = bool(PHOTO.search(title)), bool(DRAWN.search(title))
    if len(prompts) >= 10:
        p = sum(1 for x in prompts if PHOTO.search(x) and not DRAWN.search(x))
        d = sum(1 for x in prompts if DRAWN.search(x) and not PHOTO.search(x))
        n = float(len(prompts))
        # the name counts as a few more pictures of its kind
        p += 5 * t_photo
        d += 5 * t_drawn
        why = "%d of the %d prompts of its most-liked pictures ask for a photographic look, %d for a drawn one" % (
            p - 5 * t_photo, len(prompts), d - 5 * t_drawn)
        if p >= 3 * max(d, 1) and p / n >= 0.25:
            return "photo", why
        if d >= 3 * max(p, 1) and d / n >= 0.25:
            return "drawn", why
        return "both", why
    if t_photo != t_drawn:
        return ("photo" if t_photo else "drawn"), "its name says so (%s)" % title.strip()[:80]
    return "", ""


def clashes(want, style):
    """True when a model of this style cannot make what the request wants."""
    return bool(want) and style in ("photo", "drawn") and style != want


def against(term, want):
    """True when a short prompt term asks for the style the request does NOT want (e.g. "photorealistic" for an
    anime request); such a term fights the request in a positive prompt."""
    t = re.sub(r"[()_:\d.]+", " ", str(term or "")).strip()
    if not want or len(t.split()) > 3:
        return False
    return bool((PHOTO if want == "drawn" else DRAWN).search(t))


def wanted(term, want):
    """True when a short negative-prompt term names the style the request asks for (negating it fights the request)."""
    t = re.sub(r"[()_:\d.]+", " ", str(term or "")).strip()
    if not want or len(t.split()) > 3:
        return False
    return bool((DRAWN if want == "drawn" else PHOTO).search(t))
