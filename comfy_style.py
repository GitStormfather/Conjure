#!/usr/bin/env python3
"""
comfy_style.py - what each model makes, which models cannot make what a request asks for, and which prompt terms
work against the request. Every judgement here is made by the loaded LM Studio model from evidence (a model's own
community prompts, web search results, the request itself): no word lists, so it works for any model, any style and
any request. `ask(text, schema)` is the caller's LM Studio question function (it returns a dict or None).
Standard library only.
"""
import re

DESCRIBE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["makes", "made_for", "edits", "not_picture"],
                   "properties": {
    "makes": {"type": "string", "maxLength": 200},
    "made_for": {"type": "string", "maxLength": 200},
    "edits": {"type": "boolean"},
    "not_picture": {"type": "array", "items": {"type": "integer"}, "maxItems": 40}}}

UNFIT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["request_look", "cannot"],
                "properties": {
    "request_look": {"type": "string", "maxLength": 160},
    "cannot": {"type": "array", "maxItems": 40, "items": {
        "type": "object", "additionalProperties": False, "required": ["model", "why"],
        "properties": {"model": {"type": "string", "maxLength": 200}, "why": {"type": "string", "maxLength": 160}}}}}}

LOOK_DEF = ("the look, art style or medium the request's own words name or clearly imply (for example a photo, an "
            "anime picture, an oil painting, a 3D render), in a few words, or \"not stated\" - a subject or a "
            "scene alone never implies a look")
_TERMS = {"type": "array", "items": {"type": "string", "maxLength": 120}, "maxItems": 30}
REVIEW_SCHEMA = {"type": "object", "additionalProperties": False,
                 "required": ["request_look", "look_terms_against", "negative_terms_against", "subject_terms_against",
                              "not_picture_terms", "contradictions", "unrequested_parts", "lost_from_request"],
                 "properties": {
                     "request_look": {"type": "string", "maxLength": 160},
                     "look_terms_against": _TERMS,
                     "negative_terms_against": _TERMS,
                     "subject_terms_against": _TERMS,
                     "not_picture_terms": _TERMS,
                     "contradictions": {"type": "array", "maxItems": 6, "items": {
                         "type": "object", "additionalProperties": False, "required": ["terms", "keep"],
                         "properties": {"terms": _TERMS, "keep": {"type": "string", "maxLength": 80}}}},
                     "unrequested_parts": {"type": "array", "maxItems": 6, "items": {
                         "type": "object", "additionalProperties": False,
                         "required": ["part", "prompt_terms", "guide_syntax"],
                         "properties": {"part": {"type": "string", "maxLength": 120}, "prompt_terms": _TERMS,
                                        "guide_syntax": {"type": "string", "maxLength": 300}}}},
                     "lost_from_request": _TERMS}}


def describe_model(ask, name, prompts=(), found=()):
    """{"makes": one line on what the model's pictures look like, "made_for": what it is said to be made for ("" when
    nothing says), "not_picture": indexes of prompts that carry text which is not a description of a picture}, from
    the model's own community prompts, else what is written about it [(title, text)]. None when there is nothing to
    tell from or the model did not answer."""
    prompts = [str(p)[:400] for p in prompts][:40]
    if prompts:
        evidence = "PROMPTS OF ITS MOST-LIKED PICTURES ON CIVITAI (numbered):\n" + "\n".join(
            "%d. %s" % (i, p.replace("\n", " ")) for i, p in enumerate(prompts))
    elif found:
        evidence = "WHAT IS WRITTEN ABOUT IT:\n" + "\n".join("- %s: %s" % (t, s) for t, s in list(found)[:8])
    else:
        return None
    r = ask("A picture or video model file: %s.\n%s\n\nAnswer from this evidence only, with JSON:\n"
            "makes = one short line on what this model's pictures (or, for a video model, its videos) look like: "
            "FIRST the main look or art style that "
            "most of them share (say \"mostly ...\"), then other looks only if many of them have those, then what they "
            "usually show; or \"unknown\" if the evidence does not say;\n"
            "made_for = one short line on what this model file itself was made for or does differently from the "
            "model it comes from, as its own page or maker says (a fine-tune for some subject, action or kind of "
            "motion, a faster or smaller copy); \"\" if the evidence does not say it of this file;\n"
            "edits = true only if the evidence shows it is made to CHANGE a given picture from an instruction (an "
            "editing model), else false;\n"
            "not_picture = the numbers of the prompts that contain words which do not describe a picture at all (for "
            "example messages to the site's viewers, or contest or site tags), or [] (always [] for written results)."
            % (name, evidence), DESCRIBE_SCHEMA)
    if not r:
        return None
    makes = str(r.get("makes") or "").strip()
    return {"makes": "" if makes.lower().startswith("unknown") else makes, "edits": r.get("edits") is True,
            "made_for": " ".join(str(r.get("made_for") or "").split()),
            "not_picture": sorted({i for i in r.get("not_picture") or [] if isinstance(i, int) and 0 <= i < len(prompts)})}


STYLES_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["looks", "models"], "properties": {
    "looks": {"type": "array", "maxItems": 10, "items": {"type": "string", "maxLength": 40}},
    "models": {"type": "array", "maxItems": 60, "items": {
        "type": "object", "additionalProperties": False, "required": ["model", "styles"],
        "properties": {"model": {"type": "string", "maxLength": 200},
                       "styles": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 40}}}}}}}


def name_styles(ask, makes, known=()):
    """{model: [style, ...]}: the looks each model's pictures have (from makes = {model: what its pictures look
    like}), short names shared across the models so the same look has one name. known: names already in use, reused
    where they fit."""
    makes = {m: d for m, d in makes.items() if d}
    if not makes:
        return {}
    r = ask(("MODELS AND WHAT THEIR PICTURES OR VIDEOS LOOK LIKE:\n%s\n%s\nThese names go in a Style menu where a "
             "user picks the look of what they make.\n"
             "looks = the art styles or media these lines name, as a short shared list (at most 10): each 1 to 3 "
             "lowercase words that a person would pick a look by (for example: photo, anime, oil painting, 3d render, "
             "pixel art, comic, watercolor). Merge looks that are the same thing under another name or a narrower "
             "kind of it (candid photos, cinematic photos and photorealistic are all one photo look). Never a subject "
             "(creatures, characters, women, horror, fantasy), a quality word (high quality, detailed, cutting-edge), "
             "or a fact about the model (its base, its sound, abliterated);\n"
             "models = for each model, the looks from that list its line says it makes, main one first; [] when its "
             "line names no look. JSON {\"looks\": [...], \"models\": [{\"model\": exactly as listed, "
             "\"styles\": [...]}]}")
            % ("\n".join("- %s: %s" % kv for kv in makes.items()),
               ("NAMES ALREADY IN USE (reuse them where they fit): %s\n" % ", ".join(known)) if known else ""),
            STYLES_SCHEMA)
    norm = lambda s: " ".join(str(s).lower().split())
    shared = {norm(s) for s in (r or {}).get("looks") or [] if norm(s)}
    out = {}
    for x in (r or {}).get("models") or []:
        if isinstance(x, dict) and x.get("model") in makes:
            names = []
            for s in x.get("styles") or []:
                s = norm(s)
                if s in shared and s not in names:          # only names from the one shared list
                    names.append(s)
            out[x["model"]] = names
    return out


def style_choices(entries, media=None):
    """The looks the described models make, the most common first, for the Style selector ("Any" is added by the
    window). entries: the model_styles.json contents; media: "image" or "video" for only that kind of model."""
    count = {}
    for e in (entries or {}).values():
        if not isinstance(e, dict) or (media and e.get("media") != media):
            continue
        for s in e.get("styles") or []:
            count[s] = count.get(s, 0) + 1
    return [s for s, _ in sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))]


def unfit_models(ask, goal, makes):
    """{model: why} for the models (of makes = {model: what it makes}) whose pictures rarely or never have the look
    the request asks for. Only a request that names a look (or clearly implies one) filters: when it names none, no
    model is left out for its style. Models with no description are never named, and nothing is named when no
    described model would be left."""
    known = {m: d for m, d in makes.items() if d}
    if not known:
        return {}
    r = ask(("REQUEST: %s\nMODELS AND WHAT THEIR PICTURES LOOK LIKE:\n%s\n\nJSON:\n"
            "request_look = " + LOOK_DEF + ";\n"
            "cannot = the models whose pictures rarely or never have request_look (judge from its description: a model "
            "whose description includes that look among the looks it makes CAN make it), each {model: exactly as "
            "listed, why: one short reason}. [] when request_look is \"not stated\".")
            % (goal, "\n".join("- %s: %s" % (m, d) for m, d in known.items())), UNFIT_SCHEMA)
    if not r:
        return {}
    out = {}
    if str(r.get("request_look", "")).strip().lower().startswith("not stated"):
        return {}            # no look asked for: style decides nothing
    for x in r.get("cannot") or []:
        if isinstance(x, dict) and x.get("model") in known:
            out[x["model"]] = str(x.get("why") or "")
    if len(out) >= len(known):
        return {}            # no described model fits: the answer cannot be used to choose between them
    return out


def review_prompt(ask, goal, positive, negative="", guide="", has_negative=True, facts="", not_picture=None):
    """(positive terms to remove, negative terms to remove, pieces to add to the positive), checked against the request
    and the model's own prompting guide: terms asking for another look than the request, negative terms suppressing
    what it asks for, terms about the subjects that the request contradicts, terms that contradict each other, whole
    parts of the output the request did not ask for (removed, and switched off with the
    guide's own syntax when the guide documents one), and what the request asks for that the prompt lost."""
    if not str(positive or "").strip():
        return [], [], []
    r = ask(("REQUEST: %s\nMODEL'S PROMPTING GUIDE (its documentation): %s\nPOSITIVE PROMPT:\n%s\nNEGATIVE PROMPT: %s\n\n"
            "Check the prompt against the request, step by step. JSON:\n"
            "request_look = " + LOOK_DEF + ";\n"
            "look_terms_against = terms of the positive prompt, copied exactly, that NAME a different look, art style "
            "or medium than request_look ([] if not stated). Quality and detail terms (resolution, sharpness, "
            "detail, masterpiece and the like) are not looks: never list them;\n"
            "negative_terms_against = terms of the negative prompt, copied exactly, that name request_look itself or "
            "something the request explicitly asks for. The negative prompt keeps things OUT of the picture: a "
            "negative term naming a DIFFERENT look than request_look (for example a photo or 3D look when a drawn "
            "look is asked for) keeps the wrong look away and HELPS - never list it. Terms for flaws (low quality, "
            "bad anatomy, blur, watermark and the like) suppress flaws, not the request: never list them. Also list a negative term that would take "
            "away something every picture of this request needs (for example colour, when the request does not ask "
            "for black and white);\n"
            "subject_terms_against = terms of the positive prompt, copied exactly, that say something about the "
            "request's subjects that its words contradict (a different number of people, gender, pose or action)" +
            (", or that what is KNOWN ABOUT THE NAMED SUBJECTS below contradicts or does not support (clothing, gear or features a named "
             "subject does not have)" if facts else "") + ";\n"
            "not_picture_terms = terms of the positive prompt, copied exactly, that do not describe the picture at "
            "all: messages or requests to a website's viewers (asking for likes, tips or the site's points), and "
            "site, account or contest tags. Never list a term the request itself asks for;\n"
            "contradictions = groups of positive prompt terms that cannot all be true of one picture (for example two "
            "different poses or times of day), each {terms: copied exactly, keep: the one of them the request means, "
            "or the first};\n"
            "unrequested_parts = whole parts of the output the prompt asks for that the request did not ask for and "
            "that are separate elements, not details of or things that naturally come with what it asks for (for "
            "example a music score, speech, on-screen text, extra subjects, extra shots; NOT lighting, camera, setting "
            "or pose details), each {part, prompt_terms: the prompt's words for it copied exactly, guide_syntax: the "
            "exact text to WRITE INTO THE PROMPT that the guide documents for leaving that part out (for example "
            "\"field_name: value\"), never a sentence of instructions; \"\" if the guide documents none};\n"
            "lost_from_request = things the request asks for that the prompt does not say, written as the prompt would "
            "say them, as concrete things a picture shows (never a placeholder such as 'the specific design of X'); leave out "
            "what the prompt already says in other words" + (", and the parts of their known look a picture needs that "
                                                             "the prompt does not say" if facts else "") + ".%s")
            % (goal, str(guide or "(none found)")[:3000], str(positive)[:3500],
               str(negative)[:2500] if has_negative else "(this model has no negative prompt)",
               ("\nKNOWN ABOUT THE NAMED SUBJECTS: " + str(facts).strip()) if facts else ""), REVIEW_SCHEMA)
    if not r:
        return [], [], []
    inside = lambda t, text: str(t).strip() and str(t).strip() in str(text)
    pos = [str(t).strip() for t in r.get("look_terms_against") or [] if inside(t, positive)]
    neg = [str(t).strip() for t in r.get("negative_terms_against") or [] if inside(t, negative)]
    pos += [str(t).strip() for t in r.get("subject_terms_against") or [] if inside(t, positive)]
    said = re.sub(r"[\s_]+", " ", str(goal).lower())
    off = [str(t).strip() for t in r.get("not_picture_terms") or [] if inside(t, positive)
           and re.sub(r"[\s_]+", " ", str(t).strip(" ()").lower()) not in said]
    pos += off
    if not_picture is not None:                       # the caller learns them (for the model's example prompts)
        not_picture.extend(off)
    for group in r.get("contradictions") or []:
        if isinstance(group, dict):
            terms = [str(t).strip() for t in group.get("terms") or [] if inside(t, positive)]
            if len(set(terms)) >= 2:
                keep = str(group.get("keep") or "").strip()
                keep = keep if keep in terms else terms[0]
                pos += [t for t in terms if t != keep and t not in keep]
    add = []
    for part in r.get("unrequested_parts") or []:
        if not isinstance(part, dict):
            continue
        pos += [str(t).strip() for t in part.get("prompt_terms") or [] if inside(t, positive)]
        syntax = str(part.get("guide_syntax") or "").strip()
        words = re.findall(r"[^\s:=,]+", syntax)
        if words and syntax not in str(positive) and all(w.lower() in str(guide or "").lower() for w in words):
            add.append(syntax)                       # only syntax the guide really documents
    add += [str(t).strip() for t in r.get("lost_from_request") or [] if str(t).strip() and not inside(t, positive)]
    pos, neg, add = list(dict.fromkeys(pos)), list(dict.fromkeys(neg)), list(dict.fromkeys(add))
    # an answer that would remove most of a prompt is a misreading, not a fix
    if sum(len(t) for t in pos) > 0.5 * len(str(positive)):
        pos = []
    if negative and sum(len(t) for t in neg) > 0.5 * len(str(negative)):
        neg = []
    return pos, neg, add
