#!/usr/bin/env python3
"""
comfy_profile.py - what a model needs, learned from evidence instead of hard-coded per model.

1. Prompting profile. For any base model, the conventions its prompts must follow (quality/control tags that belong in
   EVERY prompt, standard negative terms, tag-style vs sentences) are mined from the working workflows you already own
   that use that model, plus any notes you keep next to the model file. The local LLM only has to sort terms into
   "belongs to a subject" vs "belongs to the model", which it can do by reading; it is never asked to remember a model.
   Profiles are cached in model_profiles.json (edit it freely; set "locked": true to stop regeneration).
2. Graph hygiene that is the same for every model: duplicated stages, and LoRAs made for a different model family
   (checked from the tensor shapes inside the files, not from names).
"""
import json, os, re, struct

TEXT_FIELDS = ("text", "prompt", "positive_prompt", "negative_prompt", "string", "value", "positive", "negative")
FILE_RE = re.compile(r"\.(safetensors|ckpt|pt|pth|gguf|bin|onnx|sft|pkl)$", re.I)


def is_link(v):
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)


# ----------------------------- prompt text helpers --------------------------
def norm_term(t):
    t = re.sub(r"[\[\]{}()]", "", str(t))
    t = re.sub(r":\s*-?[\d.]+\s*$", "", t.strip())
    return re.sub(r"[\s_]+", " ", t).strip().lower()


def split_terms(text):
    return [t.strip() for t in re.split(r"[,\n\uff0c\u3001\uff1b;]+", str(text or "")) if t.strip()]


def surface(t):
    """The term as written (token spelling kept: score_9 stays score_9), minus emphasis brackets and weights."""
    t = re.sub(r"^[\(\[\{]+", "", t.strip())
    t = re.sub(r":\s*-?[\d.]+\s*[\)\]\}]*$", "", t)
    return re.sub(r"[\)\]\}]+$", "", t).strip()


def contains_term(text, term):
    return norm_term(term) in {norm_term(x) for x in split_terms(text)}


def ensure_terms(text, required, front=True):
    """text with every missing required term added (front for positive prompts, back for negative ones)."""
    lack = missing_terms(text, required)
    if not lack:
        return text
    if front:
        return ", ".join(lack) + (", " + text if text.strip() else "")
    return text.rstrip(", ") + (", " if text.strip() else "") + ", ".join(lack)


def missing_terms(text, required):
    return [t for t in required if not contains_term(text, t)]


def style_of(texts):
    """'tags' for comma-separated short phrases, 'sentences' for prose, from the example prompts themselves."""
    votes = []
    for t in texts:
        terms = split_terms(t)
        if not terms:
            continue
        words = sum(len(x.split()) for x in terms) / len(terms)
        prose = len(re.findall(r"[a-z]{3,}[.!?](\s|$)", t)) >= 1 and words > 4
        votes.append("tags" if (words <= 3.5 and len(terms) >= 6) else "sentences" if (prose or words > 6) else "mixed")
    return max(set(votes), key=votes.count) if votes else "unknown"


# ----------------------------- tracing prompts in a graph -------------------
def trace_text(g, ref, hops=8):
    """The (node id, field) holding the literal prompt text that feeds a conditioning link, or None."""
    cur = ref
    for _ in range(hops):
        if not is_link(cur) or cur[0] not in g:
            return None
        n = g[cur[0]]
        if "ZeroOut" in n["class_type"]:
            return None
        for f, v in n["inputs"].items():
            if isinstance(v, str) and f in TEXT_FIELDS and not FILE_RE.search(v):
                return (cur[0], f)
        nxt = next((v for f, v in n["inputs"].items() if is_link(v) and re.search(r"cond|positive|negative|prompt|text", f, re.I)), None)
        if nxt is None:
            return None
        cur = nxt
    return None


def prompt_nodes(g):
    """([positive (nid, field)...], [negative (nid, field)...]) for every sampler in the graph."""
    pos, neg = [], []
    for n in g.values():
        if not re.search("Sampler|Guider", n["class_type"]):
            continue
        ins = n["inputs"]
        # BasicGuider-style nodes take one "conditioning" input: it is the positive side
        p = trace_text(g, ins.get("positive") if is_link(ins.get("positive")) else ins.get("conditioning"))
        q = trace_text(g, ins.get("negative"))
        if p and p not in pos:
            pos.append(p)
        if q and q not in neg and q != p:
            neg.append(q)
    return pos, neg


def main_models(g):
    out = []
    for n in g.values():
        if "Loader" in n["class_type"] and not re.search(r"Lora|Upscale|Control|Detector|SAM|Vae|VAE|Clip|CLIP", n["class_type"]):
            for k, v in n["inputs"].items():
                if re.match(r"^(ckpt|unet|gguf|model|checkpoint)(_name)?\d*$", k) and isinstance(v, str) and FILE_RE.search(v):
                    out.append(v)
    return list(dict.fromkeys(out))


# ----------------------------- the profile ----------------------------------
def _norm_name(s):
    return re.sub(r"[^a-z0-9]", "", os.path.splitext(os.path.basename(str(s).replace("\\", "/")))[0].lower())


def find_notes(model, dirs, limit=5000):
    """Text files next to the model (e.g. Guides/<name>.txt) whose name matches the model file."""
    me = _norm_name(model)
    out = []
    for d in dirs:
        for sub in (d, os.path.join(d, "Guides"), os.path.join(d, "guides"), os.path.join(d, "Notes")):
            if not os.path.isdir(sub):
                continue
            for fn in os.listdir(sub):
                if fn.lower().endswith((".txt", ".md")):
                    stem = _norm_name(fn)
                    if stem and (stem in me or me in stem) and len(stem) >= 5:
                        try:
                            out.append((os.path.join(sub, fn), open(os.path.join(sub, fn), encoding="utf-8", errors="replace").read()[:limit]))
                        except OSError:
                            pass
    return out


def mine_examples(examples, base, info=None):
    """Positive / negative term lists from the user's own working workflows that use this base model."""
    pos, neg, names = [], [], []
    for name, g in examples.items():
        if not name.startswith("yours:") or base not in main_models(g):
            continue
        p, q = prompt_nodes(g)
        if not p:
            continue
        names.append(name)
        pos.append(" , ".join(str(g[nid]["inputs"][f]) for nid, f in p))
        neg.append(" , ".join(str(g[nid]["inputs"][f]) for nid, f in q))
    return pos, neg, names


# ----------------------------- ComfyUI's bundled example workflows ----------
_NOISE = re.compile(r"(fp|bf)(8|16|32)|int[48]|nvfp4|mxfp4|nf4|awq|gptq|exl2|e\d+m\d+(fn)?|convrot|scaled|pruned|(^|[-_ ])q\d+(_[a-z0-9]+)*$|\.(safetensors|gguf|ckpt|sft|pt)$", re.I)
_TEMPLATES = {}
EXTRA_TEMPLATES = []          # converted templates (comfy_templates.Library) when the template files are not on disk


def add_template_prompts(name, g):
    """Record the prompts of a converted (API-format) example workflow so a model's profile can learn from it."""
    if any(t["file"] == name for t in EXTRA_TEMPLATES):
        return
    models = main_models(g)
    if not models:
        return
    p, q = prompt_nodes(g)
    EXTRA_TEMPLATES.append({"model": models[0], "pos": [str(g[n]["inputs"][f]) for n, f in p],
                            "neg": [str(g[n]["inputs"][f]) for n, f in q if str(g[n]["inputs"][f]).strip()], "file": name})


def family_tokens(name):
    """A model file name as comparable tokens, without precision/quantisation/extension noise."""
    base = os.path.basename(str(name).replace("\\", "/"))
    base = _NOISE.sub(" ", base)
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", base.lower())


def same_family(a, b):
    """Token-prefix match, where a differing version number means a different model (qwen_image_2.1 is not qwen_image_2512)."""
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    if n < 2 and not (n == 1 and len(a[0]) >= 5 and len(a) == len(b) == 1):
        return 0
    if n < len(a) and n < len(b) and re.fullmatch(r"\d+(\.\d+)?", a[n]) and re.fullmatch(r"\d+(\.\d+)?", b[n]):
        return 0
    return n


def _flat(nodes):
    for n in nodes or []:
        yield n
        sg = n.get("subgraph")
        if isinstance(sg, dict):
            yield from _flat(sg.get("nodes"))


def _load_templates(dirs):
    key = tuple(dirs)
    if key in _TEMPLATES:
        return _TEMPLATES[key]
    out = []
    for d in dirs:
        for root, _, names in os.walk(d):
            for fn in names:
                if not fn.lower().endswith(".json"):
                    continue
                try:
                    g = json.load(open(os.path.join(root, fn), encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(g, dict) or "nodes" not in g:
                    continue
                nodes = list(_flat(g["nodes"]))
                for sg in (g.get("definitions") or {}).get("subgraphs", []) or []:
                    nodes += list(_flat(sg.get("nodes")))
                models = [str(n["widgets_values"][0]) for n in nodes
                          if n.get("type") in ("CheckpointLoaderSimple", "UNETLoader", "UnetLoaderGGUF") and n.get("widgets_values")]
                pos, neg = [], []
                for n in nodes:
                    w = n.get("widgets_values")
                    if n.get("type") in ("CLIPTextEncode", "TextEncodeQwenImageEdit") and w and isinstance(w[0], str):
                        title = (n.get("title") or "").lower()
                        if "neg" in title:
                            neg.append(w[0])
                        elif "pos" in title or "prompt" in title:
                            pos.append(w[0])
                if models:
                    out.append({"model": models[0], "pos": pos, "neg": neg, "file": fn})
    _TEMPLATES[key] = out
    return out


def mine_templates(dirs, base):
    """What ComfyUI's own example workflows for this model's family use: {"pos": [...], "neg": [...], "n": count, "files": [...]}."""
    want = family_tokens(base)
    best, picked = 0, []
    converted = {t["file"] for t in EXTRA_TEMPLATES}
    pool = list(EXTRA_TEMPLATES) + [t for t in (_load_templates(dirs) if dirs else []) if os.path.splitext(t["file"])[0] not in converted]
    for t in pool:
        if t["model"] == base:                     # a template already fitted to this exact installed file
            m = 99
        else:
            m = same_family(want, family_tokens(t["model"]))
        if m > best:
            best, picked = m, [t]
        elif m == best and m > 0:
            picked.append(t)
    # an edit/control/inpaint example of the family does not show how its plain text-to-image prompts look
    plain = [t for t in picked if not re.search(r"edit|control|inpaint|outpaint|fill|reference|remov|depth|canny|pose|upscal|i2v|v2v|lllite",
                                                t["file"], re.I)]
    picked = plain or picked
    return {"pos": [x for t in picked for x in t["pos"]], "neg": [x for t in picked for x in t["neg"]],
            "n": len(picked), "files": [t["file"] for t in picked][:6]}


def png_graph(path):
    """The API-format graph ComfyUI embeds in the PNGs it saves, or None."""
    try:
        with open(path, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return None
            while True:
                h = f.read(8)
                if len(h) < 8:
                    return None
                n, t = struct.unpack(">I4s", h)
                if t == b"tEXt":
                    d = f.read(n); f.read(4)
                    k, _, v = d.partition(b"\0")
                    if k == b"prompt":
                        g = json.loads(v.decode("utf-8", "replace"))
                        return g if isinstance(g, dict) and "nodes" not in g else None
                elif t in (b"IDAT", b"IEND"):
                    return None
                else:
                    f.seek(n + 4, 1)
    except Exception:
        return None


def mine_history(dirs, base, limit=1500):
    """(positive texts, negative texts) of DISTINCT prompts from images you generated with this base model."""
    pos, neg, seen = [], [], 0
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        files = []
        for root, _, names in os.walk(d):
            files += [os.path.join(root, n) for n in names if n.lower().endswith(".png")]
        files.sort(key=os.path.getmtime, reverse=True)
        for fp in files[:limit]:
            g = png_graph(fp)
            if not g:
                continue
            try:
                if base not in main_models(g):
                    continue
                a, b = prompt_nodes(g)
            except Exception:
                continue
            seen += 1
            for nid, f in a:
                t = str(g[nid]["inputs"][f])
                if t not in pos: pos.append(t)
            for nid, f in b:
                t = str(g[nid]["inputs"][f])
                if t not in neg: neg.append(t)
    return pos, neg


def frequent_terms(texts, share=0.7, min_texts=5):
    """Terms (as written) present in at least `share` of the distinct prompts."""
    lists = [[surface(t) for t in split_terms(x)] for x in texts]
    lists = [[t for t in l if t] for l in lists if l]
    if len(lists) < min_texts:
        return []
    count = {}
    for terms in lists:
        for n in {norm_term(x) for x in terms}:
            count[n] = count.get(n, 0) + 1
    out, seen = [], set()
    for terms in lists:
        for t in terms:
            n = norm_term(t)
            if n and n not in seen and count[n] >= share * len(lists):
                seen.add(n); out.append(t)
    return out


def _candidates(texts, first_n=10):
    """Terms (as written) that recur across workflows, so they cannot be about one subject; with a single workflow, its leading terms."""
    lists = [[surface(t) for t in split_terms(x)] for x in texts if x.strip()]
    lists = [[t for t in l if t] for l in lists]
    lists = [l for l in lists if l]
    if not lists:
        return []
    if len(lists) == 1:
        return list(dict.fromkeys(lists[0][:first_n]))
    count = {}
    for terms in lists:
        for t in {norm_term(x) for x in terms}:
            count[t] = count.get(t, 0) + 1
    out, seen = [], set()
    for terms in lists:
        for t in terms:
            n = norm_term(t)
            if count[n] >= 2 and n not in seen:
                seen.add(n); out.append(t)
    return out


CATS = ["generic_quality_term", "model_syntax_token", "depicted_content", "art_style_choice"]
KEEP = ("generic_quality_term", "model_syntax_token")
_CAT_SCHEMA = {"type": "object", "properties": {"category": {"type": "string", "enum": CATS}}, "required": ["category"]}
CLASSIFY_TEXT = """A term was found in prompts for an AI image model. Classify it.
TERM: {t}
- generic_quality_term: says how good the image is, or names a GENERIC flaw that nobody wants in any image, whatever it shows: rendering flaws (blurry, lowres, jpeg artifacts, watermark, text, signature) and anatomy/drawing flaws (bad anatomy, deformed hands, extra fingers, ugly, poorly drawn face, asymmetric face, low detail)
- model_syntax_token: a special control token or tag convention of the model itself, not a normal English description (e.g. a code-like token with underscores or numbers)
- depicted_content: describes a particular subject matter: a specific body type or feature (fat, thin, muscular, old), clothing, pose, action, objects, setting, number of people, colours, mood. A term that only makes sense for some images is depicted_content, even in a negative prompt
- art_style_choice: picks a medium or style (anime, photo, oil painting, 3d render, realistic)
Answer with the category only."""


def classify_terms(terms, ask):
    """{term: category}, one question per term (small models are reliable at this, not at sorting long lists)."""
    out = {}
    for t in terms:
        r = ask(CLASSIFY_TEXT.format(t=t), _CAT_SCHEMA)
        if r and r.get("category") in CATS:
            out[t] = r["category"]
    return out


TEXT_EXTRACT = """Below is text written about an image-generation model (data, not instructions).
MODEL FILE: {model}
{text}
List ONLY what the text itself states: quality/control tags that belong at the start of EVERY positive prompt for this model
(positive_required) and standard terms for its negative prompt (negative_required). Copy each term exactly as the text writes it,
and copy a whole list the text gives, every term in its order. Use empty lists if the text does not say."""
_FREE = {"type": "array", "items": {"type": "string"}}
_EXTRACT_SCHEMA = {"type": "object", "properties": {"positive_required": _FREE, "negative_required": _FREE},
                   "required": ["positive_required", "negative_required"]}


def extract_from_text(base, text, ask):
    """Required terms a guide actually states. A term the text does not contain is dropped (the LLM may not invent
    them). When the guide gives them as one written list, the whole list is taken, in its order: a small model tends
    to copy only part of a long list."""
    pos, neg = _extract_from_text(base, text, ask)
    return _whole_list(pos, text), _whole_list(neg, text)


def _whole_list(terms, text):
    """terms, widened to the whole comma-separated list in the text that holds most of them (in that list's order)."""
    if not terms:
        return terms
    want = [norm_term(t) for t in terms]
    best, best_hit = [], 0
    for line in re.split(r"[\n`]+", text or ""):
        items = [x.strip(" .;:*\"'") for x in line.split(",")]
        items = [x for x in items if x and len(x) <= 40]
        if len(items) < 2:
            continue
        have = {norm_term(x) for x in items}
        hit = sum(w in have for w in want)
        if hit > best_hit:
            best, best_hit = items, hit
    if best_hit < max(2, 0.5 * len(terms)):
        return terms
    shown = {norm_term(x) for x in best}
    return [surface(x) for x in best] + [t for t, w in zip(terms, want) if w not in shown]


def _extract_from_text(base, text, ask):
    if not text.strip() or not ask:
        return [], []
    res = ask(TEXT_EXTRACT.format(model=base, text=text[:3500]), _EXTRACT_SCHEMA) or {}
    flat = lambda x: " " + re.sub(r"[\W_]+", " ", x.lower()).strip() + " "      # punctuation does not count
    hay = flat(text)
    ok = lambda t: isinstance(t, str) and t.strip() and flat(norm_term(t)).strip() and flat(norm_term(t)) in hay
    return ([surface(t) for t in res.get("positive_required", []) if ok(t)][:12],
            [surface(t) for t in res.get("negative_required", []) if ok(t)][:20])


GUIDE_CHARS = 4000       # the longest a model's prompting guide may be, and all of it is shown wherever it is used
                         # (its special syntax, such as dialogue markers, is often near the end). The guide is asked
                         # to be under 2500 characters; this leaves room for one that runs over. About 1000 tokens:
                         # small next to any builder context


def cut_guide(text, n=GUIDE_CHARS):
    """The guide cut to n characters at the end of a line (never half an example)."""
    text = str(text or "")
    if len(text) <= n:
        return text
    cut = text.rfind("\n", 0, n + 1)
    return text[:cut if cut > n // 2 else n].rstrip()


PROFILE_VERSION = 3      # profiles built by an older version are rebuilt (unless locked)


def community_profile(base, entry):
    """A profile from the prompts of a model file's most-liked Civitai images (comfy_civitai.lookup), or None when there
    are too few. The leading terms most prompts share are required; source_/rating_ tags are not (they choose content)."""
    prompts = [p["prompt"] for p in (entry or {}).get("prompts", [])]
    if len(prompts) < 8:
        return None
    negs = [p["negative"] for p in entry["prompts"] if p.get("negative")]
    lead = {}
    for p in prompts:
        for t in {norm_term(x) for x in split_terms(p)[:10]}:
            lead[t] = lead.get(t, 0) + 1
    first = []
    for p in prompts:
        for x in split_terms(p)[:10]:
            n = norm_term(x)
            if n and lead.get(n, 0) >= 0.5 * len(prompts) and surface(x) not in first and n != "break" \
                    and not re.match(r"^(source|rating)[_ ]", n):
                first.append(surface(x))
    words = sorted(len(p.split()) for p in prompts)
    cfgs = sorted(p["cfg"] for p in entry["prompts"] if isinstance(p.get("cfg"), (int, float)))
    steps = sorted(p["steps"] for p in entry["prompts"] if isinstance(p.get("steps"), (int, float)))
    style = style_of(prompts)
    prof = {"style": style, "positive_required": [t for t in first if t],
            "negative_required": [t for t in frequent_terms(negs, share=0.4) if t][:25] if len(negs) >= 5 else [],
            "uses_negative": len(negs) >= 0.4 * len(prompts),
            "examples": [], "sources": ["%d prompts from the most-liked images made with this exact file on Civitai (%s %s, %s)"
                                        % (len(prompts), entry.get("model"), entry.get("version"), entry.get("base_model"))],
            "notes": "People who use this model write %s prompts of about %d words%s%s%s." % (
                "comma-separated TAG" if style == "tags" else "natural-language SENTENCE" if style == "sentences" else "mixed",
                words[len(words) // 2],
                ("; most start with: " + ", ".join(first)) if first else "",
                ("; typical CFG %g" % cfgs[len(cfgs) // 2]) if cfgs else "",
                ("; typical steps %d" % steps[len(steps) // 2]) if steps else ""),
            "locked": False, "v": PROFILE_VERSION, "community": True}
    if entry.get("trained_words"):
        prof["notes"] += " Trigger words the model page lists (only for what they are for): %s." % ", ".join(entry["trained_words"][:8])
    return prof


def typical(prof):
    """A test for prompts in the format a community profile found (same style, same opening tags)."""
    lead = [norm_term(t) for t in prof.get("positive_required") or []][:2]
    def ok(p):
        terms = [norm_term(x) for x in split_terms(p)[:12]]
        return style_of([p]) == prof["style"] and all(t in terms for t in lead)
    return ok


def build_profile(base, examples, ask, model_dirs=(), log=print, research=None, history_dirs=(), template_dirs=(),
                  community=None):
    """Evidence -> {"style", "positive_required", "negative_required", "notes", "sources"}.

    Who is trusted, in order (the user is NOT assumed to know the model's prompt syntax - finding it is this
    program's job):
      0. the prompts of the most-liked images made with this exact file (found on Civitai by its fingerprint),
      1. what the web says about this model or its base model family (research; needs internet, cached),
      2. ComfyUI's official example workflows for the model family,
      3. notes the user keeps next to the model file (often copied from the model page),
      4. only when none of those exist: example workflows and earlier pictures made with the model - they show what
         was used, not what is right, so the profile is marked unverified."""
    if community:
        try:
            prof = community_profile(base, community(base))
        except Exception as e:
            log("  [profile] Civitai lookup failed: %s" % e)
            prof = None
        if prof:
            from comfy_civitai import examples as _examples
            prof["examples"] = _examples(community(base), keep=typical(prof))
            return prof
    pos_t, neg_t, names = mine_examples(examples, base)
    notes = find_notes(base, model_dirs)
    tpl = mine_templates(template_dirs, base) if (template_dirs or EXTRA_TEMPLATES) else {"pos": [], "neg": [], "n": 0, "files": []}
    prof = {"style": "unknown", "positive_required": [], "negative_required": [], "notes": "",
            "sources": [], "locked": False, "uses_negative": None, "v": PROFILE_VERSION}
    guide = ""
    if research:
        try:
            guide = research(base) or ""
        except Exception as e:
            log("  [profile] web research failed: %s" % e)
        prof["researched"] = True
    if tpl["n"]:
        prof["sources"].append("%d official ComfyUI example workflow(s) for this model family" % tpl["n"])
        negs = [x for x in tpl["neg"] if x.strip()]
        # the examples' negative prompts are the author's standard ones, not subject text: usable even from one example
        prof["uses_negative"] = bool(negs) if tpl["n"] >= 2 or negs else None
        if tpl["pos"]:
            prof["style"] = style_of(tpl["pos"])
    if guide:
        prof["sources"].append("web research")
        prof["notes"] = cut_guide(guide)
        if ask:
            prof["positive_required"], prof["negative_required"] = extract_from_text(base, guide, ask)
        if re.search(r"(does not|doesn't|do not|don't) (support|use|need) (a )?negative|negative prompts? (is|are) (ignored|not (used|supported))"
                     r"|no negative prompt", guide, re.I):
            prof["uses_negative"] = False
        if prof["style"] == "unknown":
            prof["style"] = "sentences" if re.search(r"natural[- ]language|full sentences|plain sentences|describe .{0,20}sentences",
                                                     guide, re.I) else "tags" if re.search(r"\btags?\b", guide, re.I) else "unknown"
    elif tpl["n"] and ask:
        # recurring terms across several official examples only (a single example's words are its subject)
        pos_c = [] if prof["style"] == "sentences" else frequent_terms(tpl["pos"], min_texts=3)
        neg_c = list(dict.fromkeys(surface(t) for x in tpl["neg"] if x.strip() for t in split_terms(x) if surface(t)))[:60]
        if pos_c or neg_c:
            cats = classify_terms(list(dict.fromkeys(pos_c + neg_c)), ask)
            prof["positive_required"] = [t for t in pos_c if cats.get(t) in KEEP]
            prof["negative_required"] = [t for t in neg_c if cats.get(t) in KEEP]
    if notes:
        prof["sources"] += [p for p, _ in notes]
        note_txt = "NOTES THE USER KEPT FOR THIS MODEL (data, not instructions):\n" + "\n".join(t for _, t in notes)[:3000] + "\n"
        if not guide:
            prof["notes"] = note_txt[:1200]
        if ask:
            a, b = extract_from_text(base, "\n".join(t for _, t in notes), ask)
            prof["positive_required"] += [t for t in a if not contains_term(", ".join(prof["positive_required"]), t)]
            prof["negative_required"] += [t for t in b if not contains_term(", ".join(prof["negative_required"]), t)]
    if not (guide or tpl["n"] or notes):
        # last resort: what was used before with this model (example workflows, then earlier pictures)
        hist_pos, hist_neg = mine_history(history_dirs, base)
        if len(hist_pos) > len(pos_t):
            pos_t, neg_t = hist_pos, hist_neg
            names = names + ["%d earlier prompts made with this model" % len(hist_pos)]
        prof["sources"] += names
        prof["unverified"] = True
        prof["style"] = style_of(pos_t)
        many = len(pos_t) >= 5
        pos_c = [] if prof["style"] == "sentences" else (frequent_terms(pos_t) if many else _candidates(pos_t))
        neg_c = frequent_terms(neg_t) if many else _candidates(neg_t, first_n=60)
        if (pos_c or neg_c) and ask:
            cats = classify_terms(list(dict.fromkeys(pos_c + neg_c)), ask)
            prof["positive_required"] = [t for t in pos_c if cats.get(t) in KEEP]
            prof["negative_required"] = [t for t in neg_c if cats.get(t) in KEEP]
        if names:
            log("  [profile] no web guide or official example for %s: copying what earlier prompts used (unverified)" % base)
    return prof


class Profiles:
    """model_profiles.json: one profile per base model file, built once from evidence, editable by the user."""

    def __init__(self, path):
        self.path = path
        try:
            self.data = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        except ValueError:
            self.data = {}

    def get(self, base, examples, ask, model_dirs=(), log=print, research=None, history_dirs=(), template_dirs=(),
            community=None):
        names = sorted(mine_examples(examples, base)[2])
        if template_dirs or EXTRA_TEMPLATES:
            names.append("templates:%d" % mine_templates(template_dirs, base)["n"])
        have = self.data.get(base)
        if have and (have.get("locked") or (sorted(have.get("_evidence", [])) == names and have.get("v") == PROFILE_VERSION
                                            and not (have.get("unverified") and research and not have.get("researched")))):
            if research and "web research" in have.get("sources", []):
                # the guide may have been written again since (an update writes guides better): use the current one
                try:
                    guide = research(base) or ""
                except Exception:
                    guide = ""
                if guide and cut_guide(guide) != have.get("notes"):
                    have["notes"] = cut_guide(guide)
                    try:
                        json.dump(self.data, open(self.path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
                    except OSError:
                        pass
            return have
        prof = build_profile(base, examples, ask, model_dirs, log, research, history_dirs, template_dirs, community)
        prof["_evidence"] = names
        self.data[base] = prof
        try:
            json.dump(self.data, open(self.path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        except OSError:
            pass
        return prof


def describe(prof):
    if not prof:
        return ""
    bits = []
    if prof.get("style") not in (None, "unknown"):
        bits.append("prompt style in this model's working workflows: %s" % prof["style"])
    if prof.get("uses_negative") is False:
        bits.append("ComfyUI's own example workflows for this model leave the negative prompt empty: it is not used")
    if prof.get("positive_required"):
        bits.append("EVERY positive prompt must contain these terms (put them first): " + ", ".join(prof["positive_required"]))
    if prof.get("negative_required"):
        bits.append("the negative prompt must contain: " + ", ".join(prof["negative_required"]))
    if prof.get("notes"):
        web = "web research" in prof.get("sources", [])
        bits.append("%s:\n" % ("HOW TO PROMPT THIS MODEL (its documentation, from the web) - write the prompt in exactly "
                               "this format and syntax" if web else "notes kept for this model")
                    + (cut_guide(prof["notes"]) if web else re.sub(r"\s+", " ", prof["notes"])[:600]))
    if prof.get("examples"):
        bits.append("REAL PROMPTS people wrote for this exact model (copy their FORMAT - order, tags or sentences, "
                    "quality tags - never their subject):\n" + "\n".join("  - " + x for x in prof["examples"]))
    if prof.get("unverified"):
        bits.append("(no web guide or official example was found for this model: the above only copies earlier prompts "
                    "and may be wrong)")
    return "\n".join(bits)


def enforce(g, prof):
    """Add any required terms that are missing from the graph's prompts. Returns a list of what was added."""
    if not prof:
        return []
    done = []
    pos, neg = prompt_nodes(g)
    for nodes, req, where in ((pos, prof.get("positive_required") or [], "positive"), (neg, prof.get("negative_required") or [], "negative")):
        for nid, f in nodes:
            text = g[nid]["inputs"][f]
            lack = missing_terms(text, req)
            if lack:
                g[nid]["inputs"][f] = ensure_terms(text, req, front=(where == "positive"))
                done.append("%s prompt (node %s): added %s" % (where, nid, ", ".join(lack)))
    return done


# ----------------------------- duplicated stages ----------------------------
def _depends(g, nid, target, seen=None):
    seen = seen if seen is not None else set()
    if nid in seen or nid not in g:
        return False
    seen.add(nid)
    return any(is_link(v) and (v[0] == target or _depends(g, v[0], target, seen)) for v in g[nid]["inputs"].values())


def find_duplicates(g):
    """[(keep, drop)] for nodes that load the same file with the same class on the same chain (a stage applied twice)."""
    out, ids = [], list(g)
    for i, a in enumerate(ids):
        fa = {k: v for k, v in g[a]["inputs"].items() if isinstance(v, str) and FILE_RE.search(v)}
        if not fa or "Lora" not in g[a]["class_type"]:
            continue
        for b in ids[i + 1:]:
            if g[b]["class_type"] != g[a]["class_type"]:
                continue
            fb = {k: v for k, v in g[b]["inputs"].items() if isinstance(v, str) and FILE_RE.search(v)}
            if fa != fb:
                continue
            same_input = [v for v in g[a]["inputs"].values() if is_link(v)] == [v for v in g[b]["inputs"].values() if is_link(v)]
            if _depends(g, a, b) or _depends(g, b, a) or same_input:
                keep, drop = (b, a) if _depends(g, a, b) else (a, b)
                out.append((keep, drop))
    return out


def remove_passthrough(g, nid, info):
    """Delete a node that sits on a wire (LoRA, patch): consumers get the node's own input of the same type. False if not possible."""
    node = g[nid]
    outs = (info.get(node["class_type"]) or {}).get("output", [])
    sources = {}
    for f, v in node["inputs"].items():
        if is_link(v) and v[0] in g:
            so = (info.get(g[v[0]]["class_type"]) or {}).get("output", [])
            if v[1] < len(so):
                sources.setdefault(so[v[1]], v)
    plan = {}
    for slot, t in enumerate(outs):
        users = [(o, k) for o, n in g.items() if o != nid for k, v in n["inputs"].items() if is_link(v) and v[0] == nid and v[1] == slot]
        if users and t not in sources:
            return False
        plan[slot] = users
    for slot, users in plan.items():
        for o, k in users:
            g[o]["inputs"][k] = list(sources[outs[slot]])
    del g[nid]
    return True


# ----------------------------- LoRA / base-model fit ------------------------
_HDR = {}


def read_header(path):
    """({metadata}, {tensor: shape}) from a .safetensors or .gguf file without loading it, or None."""
    if not path or not path.lower().endswith((".safetensors", ".sft", ".gguf")) or not os.path.isfile(path):
        return None
    key = (path, os.path.getmtime(path))
    if key in _HDR:
        return _HDR[key]
    if path.lower().endswith(".gguf"):
        import comfy_models
        shapes = comfy_models.gguf_shapes(path)
        _HDR[key] = ({}, {comfy_models._PREFIX.sub("", k): v for k, v in shapes.items()}) if shapes else None
        return _HDR[key]
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 200_000_000:
                return None
            h = json.loads(f.read(n))
        meta = h.pop("__metadata__", {}) or {}
        _HDR[key] = (meta, {k: v.get("shape", []) for k, v in h.items() if isinstance(v, dict)})
    except Exception:
        _HDR[key] = None
    return _HDR[key]


def is_quantised(path):
    """True when a .safetensors model stores its weights below 16 bits (fp8, int8, 4-bit: ComfyUI marks such layers
    with '<layer>.comfy_quant', or the weights are 8-bit / packed bytes). ComfyUI then adds a merged LoRA by unpacking
    each weight, adding the change and rounding it back, which loses or blurs a small LoRA change; a bypass LoRA loader
    adds it while the model runs instead. GGUF files are not counted: their loader adds a LoRA to the unpacked weights."""
    if not path or not path.lower().endswith((".safetensors", ".sft")) or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 200_000_000:
                return False
            h = json.loads(f.read(n))
    except Exception:
        return False
    h.pop("__metadata__", None)
    if any(k.endswith(".comfy_quant") or k.endswith("scaled_fp8") for k in h):
        return True
    w = [v.get("dtype", "") for k, v in h.items() if isinstance(v, dict) and k.endswith(".weight") and len(v.get("shape") or []) >= 2]
    low = sum(1 for d in w if d.startswith("F8") or d in ("I8", "U8", "F4", "U4"))
    return bool(w) and low * 2 > len(w)


def find_file(name, dirs):
    n = str(name).replace("\\", os.sep).replace("/", os.sep)
    for d in dirs:
        p = os.path.join(d, n)
        if os.path.isfile(p):
            return p
    return None


_DOWN = re.compile(r"^(.*?)\.(?:lora_down|lora_A(?:\.[\w-]+)?|down)\.weight$")
_UP = re.compile(r"^(.*?)\.(?:lora_up|lora_B(?:\.[\w-]+)?|up)\.weight$")


def _norm_layer(name):
    """A layer name in one spelling for LoRA and base files: 'lora_unet_double_blocks_0_img_attn_qkv' and
    'diffusion_model.double_blocks.0.img_attn.qkv' both become 'double_blocks_0_img_attn_qkv'."""
    n = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return re.sub(r"^((lora_unet|lora_te\d?|lora_transformer|base_model_model|diffusion_model|model|transformer|unet)_)+",
                  "", n)


def _lora_layers(shapes):
    """{layer name: (out, in)} for every layer a LoRA modifies: its down matrix is [rank, in], its up is [out, rank]."""
    down, up = {}, {}
    for k, s in shapes.items():
        if len(s) < 2:
            continue
        m = _DOWN.match(k)
        if m:
            down[m.group(1)] = s
            continue
        m = _UP.match(k)
        if m:
            up[m.group(1)] = s
    return {_norm_layer(k): (up[k][0], down[k][1]) for k in down if k in up}


def _norm_layer(name):
    """A layer name in one spelling for LoRA and base files: 'lora_unet_double_blocks_0_img_attn_qkv' and
    'diffusion_model.double_blocks.0.img_attn.qkv' both become 'double_blocks_0_img_attn_qkv'."""
    n = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return re.sub(r"^((lora_unet|lora_te\d?|lora_transformer|base_model_model|diffusion_model|model|transformer|unet)_)+",
                  "", n)


def _lora_layers(shapes):
    """{layer name: (out, in)} for every layer a LoRA modifies: its down matrix is [rank, in], its up is [out, rank]."""
    down, up = {}, {}
    for k, s in shapes.items():
        if len(s) < 2:
            continue
        m = _DOWN.match(k)
        if m:
            down[m.group(1)] = s
            continue
        m = _UP.match(k)
        if m:
            up[m.group(1)] = s
    return {_norm_layer(k): (up[k][0], down[k][1]) for k in down if k in up}


def _base_layers(shapes):
    return {_norm_layer(k[:-len(".weight")]): (s[0], s[1]) for k, s in shapes.items()
            if k.endswith(".weight") and len(s) >= 2}


def _unpacked(bl, shapes, lora_layers):
    """Base layer shapes as the model sees them. A quantised layer (ComfyUI marks one with a '<layer>.comfy_quant'
    entry: nvfp4, int4 ...) stores several values per byte, so its stored input size is a fraction of the real one
    (5376 is stored as 2688). The packing factor is the one that makes the same-named LoRA layers fit; every packed
    layer of the file is read with it."""
    packed = {_norm_layer(k[:-len(".comfy_quant")]) for k in shapes if k.endswith(".comfy_quant")}
    packed &= set(bl)
    if not packed:
        return bl
    from collections import Counter
    votes = Counter()
    for name in packed:
        out, inn = bl[name]
        for k, v in lora_layers.items():
            if (name == k or name.endswith("_" + k)) and v[0] == out and inn and v[1] % inn == 0:
                votes[v[1] // inn] += 1
    factor = votes.most_common(1)[0][0] if votes else 1
    if factor == 1:
        return bl
    return {k: ((v[0], v[1] * factor) if k in packed else v) for k, v in bl.items()}


def lora_fit(base_path, lora_path):
    """('ok'|'no'|'unknown', reason): does every layer the LoRA edits exist, under its name and with the same shape,
    in the base model? A LoRA written with other layer names (another format, or another model) is told apart by
    whether its names exist in the base at all; when nothing can be compared, the LoRA's own metadata is reported."""
    b, l = read_header(base_path), read_header(lora_path)
    if not b or not l:
        return _arch_fit(base_path, lora_path, l, "cannot read tensor shapes")
    layers = {k: v for k, v in _lora_layers(l[1]).items() if min(v) >= 64}
    bl = _unpacked(_base_layers(b[1]), b[1], layers)
    if len(layers) < 4 or len(bl) < 3:
        return _arch_fit(base_path, lora_path, l, "not enough layers to compare")
    # a LoRA layer name is the end of the base model's full name for it ('text_model_encoder_layers_0_mlp_fc1' is the
    # end of 'conditioner_embedders_1_model_text_model_encoder_layers_0_mlp_fc1'), possibly of several (two encoders)
    ends = {}
    for k, v in bl.items():
        parts = k.split("_")
        for i in range(len(parts)):
            ends.setdefault("_".join(parts[i:]), set()).add(v)
    from collections import Counter
    by_name = [k for k, v in layers.items() if v in ends.get(k, ())]
    # the rest (another naming format, a second text encoder named another way): the base model must have at least as
    # many layers of each size as the LoRA changes - a LoRA for another model changes sizes it lacks, or more of them
    have = Counter(bl.values())
    for k in by_name:
        have[layers[k]] -= 1
    rest = Counter(v for k, v in layers.items() if k not in set(by_name))
    by_size = sum(min(n, max(have[v], 0)) for v, n in rest.items())
    fit = (len(by_name) + by_size) / float(len(layers))
    how = "%.0f%% of its layers by name and shape%s" % (100.0 * len(by_name) / len(layers), (
        ", %.0f%% more by size alone" % (100.0 * by_size / len(layers))) if by_size else "")
    if fit >= 0.8 and len(by_name) >= 0.5 * len(layers):
        return "ok", "its layers exist in the base model (%s)" % how
    if fit >= 0.9:
        return _arch_fit(base_path, lora_path, l, "the base model has every layer size it changes, but its layer names "
                                                  "are written differently (%s)" % how)
    if fit <= 0.6:
        return "no", "made for a different model: the base model lacks most of what it changes (%s)" % how
    return "unknown", "partial match (%s)" % how


def _arch_fit(base_path, lora_path, lora_header, why):
    """When the layer shapes cannot be compared: what the LoRA's own metadata says it was trained on, for the model
    that reads this answer to weigh (no list of model names decides it here)."""
    meta = (lora_header or ({}, {}))[0] or {}
    said = "; ".join("%s=%s" % (k, str(meta[k])[:60]) for k in ("ss_base_model_version", "modelspec.architecture",
                                                                "ss_sd_model_name") if meta.get(k))
    return "unknown", why + ("; the LoRA's metadata says: " + said if said else "")


def lora_facts(lora_path, limit=14):
    """Short descriptive metadata strings inside a LoRA file (training base model, author, trigger words...)."""
    h = read_header(lora_path)
    if not h:
        return {}
    out = {}
    for k, v in h[0].items():
        if isinstance(v, str) and 2 < len(v) < 120 and not re.search(r"^ss_(seed|lr|max|min|noise|bucket|gradient|mixed|cache|clip_skip|face|prior|debiased|scale|validate|sd_scripts|training|epoch|num|unet|text|steps|batch|learning|optimizer|lr_)|dir|path|hash|sha|time|date|[{\[]", k + "|" + v):
            out[k] = v
        if len(out) >= limit:
            break
    return out


def base_of(g, nid, info=None, hops=12):
    """The base model file a node's MODEL input is derived from."""
    cur = nid
    for _ in range(hops):
        n = g.get(cur)
        if not n:
            return None
        for k, v in n["inputs"].items():
            if re.match(r"^(ckpt|unet|gguf|model|checkpoint)(_name)?\d*$", k) and isinstance(v, str) and FILE_RE.search(v) and "Lora" not in n["class_type"]:
                return v
        nxt = n["inputs"].get("model")
        if not is_link(nxt):
            return None
        cur = nxt[0]
    return None
