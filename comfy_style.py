#!/usr/bin/env python3
"""
comfy_style.py - what each model makes, which models cannot make what a request asks for, and which prompt terms
work against the request. Every judgement here is made by the loaded LM Studio model from evidence (a model's own
community prompts, web search results, the request itself): no word lists, so it works for any model, any style and
any request. `ask(text, schema)` is the caller's LM Studio question function (it returns a dict or None).
Standard library only.
"""

DESCRIBE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["makes", "not_picture"], "properties": {
    "makes": {"type": "string", "maxLength": 200},
    "not_picture": {"type": "array", "items": {"type": "integer"}, "maxItems": 40}}}

UNFIT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["cannot"], "properties": {
    "cannot": {"type": "array", "maxItems": 40, "items": {
        "type": "object", "additionalProperties": False, "required": ["model", "why"],
        "properties": {"model": {"type": "string", "maxLength": 200}, "why": {"type": "string", "maxLength": 160}}}}}}

REVIEW_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["positive_remove", "negative_remove"],
                 "properties": {"positive_remove": {"type": "array", "items": {"type": "string", "maxLength": 80},
                                                    "maxItems": 30},
                                "negative_remove": {"type": "array", "items": {"type": "string", "maxLength": 80},
                                                    "maxItems": 60}}}


def describe_model(ask, name, prompts=(), found=()):
    """{"makes": one line on what the model's pictures look like, "not_picture": indexes of prompts that carry text
    which is not a description of a picture}, from the model's own community prompts, else web search results
    [(title, snippet)]. None when there is nothing to tell from or the model did not answer."""
    prompts = [str(p)[:400] for p in prompts][:40]
    if prompts:
        evidence = "PROMPTS OF ITS MOST-LIKED PICTURES ON CIVITAI (numbered):\n" + "\n".join(
            "%d. %s" % (i, p.replace("\n", " ")) for i, p in enumerate(prompts))
    elif found:
        evidence = "WEB SEARCH RESULTS ABOUT IT:\n" + "\n".join("- %s: %s" % (t, s) for t, s in list(found)[:8])
    else:
        return None
    r = ask("A picture or video model file: %s.\n%s\n\nAnswer from this evidence only, with JSON:\n"
            "makes = one short line on what this model's pictures look like (their look or art style, and what they "
            "usually show), or \"unknown\" if the evidence does not say;\n"
            "not_picture = the numbers of the prompts that contain words which do not describe a picture at all (for "
            "example messages to the site's viewers, or contest or site tags), or [] (always [] for web results)."
            % (name, evidence), DESCRIBE_SCHEMA)
    if not r:
        return None
    makes = str(r.get("makes") or "").strip()
    return {"makes": "" if makes.lower().startswith("unknown") else makes,
            "not_picture": sorted({i for i in r.get("not_picture") or [] if isinstance(i, int) and 0 <= i < len(prompts)})}


def unfit_models(ask, goal, makes):
    """{model: why} for the models (of makes = {model: what it makes}) that cannot make what the request asks for:
    the look or art style it names, or what it must show. Models with no description are never named."""
    known = {m: d for m, d in makes.items() if d}
    if not known:
        return {}
    r = ask("REQUEST: %s\nMODELS AND WHAT THEIR PICTURES LOOK LIKE:\n%s\n\nWhich of these models clearly CANNOT make "
            "what this request asks for (for example a look or art style it asks for that the model does not make)? "
            "Name a model only when the request and the description really clash; when unsure, leave it out. JSON: "
            "cannot = [{model: the model exactly as listed, why: one short reason}], or []."
            % (goal, "\n".join("- %s: %s" % (m, d) for m, d in known.items())), UNFIT_SCHEMA)
    out = {}
    for x in (r or {}).get("cannot") or []:
        if isinstance(x, dict) and x.get("model") in known:
            out[x["model"]] = str(x.get("why") or "")
    return out


def review_prompt(ask, goal, positive, negative=""):
    """(positive terms to remove, negative terms to remove): positive terms that ask for something the request
    contradicts or that do not describe the picture; negative terms that would suppress something the request asks
    for. Terms are returned as they are written in the prompt."""
    if not str(positive or "").strip() and not str(negative or "").strip():
        return [], []
    r = ask("REQUEST: %s\nPOSITIVE PROMPT: %s\nNEGATIVE PROMPT: %s\n\nCheck these prompts against the request. JSON:\n"
            "positive_remove = terms of the positive prompt (copied exactly as written there) that ask for something "
            "the request contradicts (for example a different look or art style than the request asks for), or words "
            "that do not describe a picture at all (messages to viewers, site or contest tags);\n"
            "negative_remove = terms of the negative prompt (copied exactly as written there) that would suppress "
            "something the request asks for, including the look or art style it asks for.\n"
            "Leave everything else alone: quality terms and details that fit the request stay. Use [] when nothing "
            "has to go." % (goal, str(positive)[:2500], str(negative)[:2500]), REVIEW_SCHEMA)
    if not r:
        return [], []
    pos = [str(t).strip() for t in r.get("positive_remove") or [] if str(t).strip() and str(t).strip() in str(positive)]
    neg = [str(t).strip() for t in r.get("negative_remove") or [] if str(t).strip() and str(t).strip() in str(negative)]
    return pos, neg
