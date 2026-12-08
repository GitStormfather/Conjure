#!/usr/bin/env python3
"""
comfy_builder.py - builds a ComfyUI API workflow from a plain-text description.

Used by comfy_judge_loop.py (Conjure_CLI.bat) when workflow_mode is "build".
Fully offline: the only "AI" part is the local LM Studio model, and the only
network traffic is to your own ComfyUI.

How it works (so a small local model can do it reliably):
  1. discover(info)   Reads what ComfyUI says is installed (/object_info) and turns it into a list of
                      concrete, ready-to-run OPTIONS (a model file plus every companion file it needs).
  2. The LLM never writes graph JSON. It only picks from enumerated choices:
        step 1: which option, step 2: prompt, negative prompt, image size, LoRAs.
  3. A tested template turns those choices into the graph; validate() checks the graph
     against /object_info (node types, required inputs, links, listed values, number ranges).

To support a new model family, add one entry to FAMILIES (find + make functions).
"""
import copy, json, random, re

import comfy_models


class BuildError(Exception):
    pass


# ----------------------------- /object_info helpers -------------------------
def _spec(info, cls, field):
    node = info.get(cls) or {}
    inputs = node.get("input", {})
    return (inputs.get("required") or {}).get(field) or (inputs.get("optional") or {}).get(field)


def options_of(info, cls, field):
    """Listed values for a combo input, or [] if the node/field is missing."""
    spec = _spec(info, cls, field)
    if not spec:
        return []
    if isinstance(spec[0], list):
        return list(spec[0])
    extra = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    return list(extra.get("options") or [])


def _first(names, *patterns, avoid=()):
    """First name matching all patterns (case-insensitive) and none of avoid; shortest path wins."""
    hits = [n for n in names
            if all(re.search(p, n, re.I) for p in patterns)
            and not any(re.search(a, n, re.I) for a in avoid)]
    return sorted(hits, key=lambda n: (len(n), n))[0] if hits else None


def _node(cls, **inputs):
    return {"class_type": cls, "inputs": inputs}


# ----------------------------- families -------------------------------------
# size keys are what the LLM sees; values are (width, height)
SIZES_1MP = {"portrait": (832, 1216), "landscape": (1216, 832), "square": (1024, 1024)}
SIZES_TALL = {"portrait": (768, 1152), "landscape": (1152, 768), "square": (1024, 1024)}


def _stack_loras(g, model_ref, clip_ref, loras, with_clip):
    """Chain LoRA loader nodes after the model (and text encoder). Returns the new refs."""
    for i, (name, strength) in enumerate(loras, 1):
        nid = "lora_%d" % i
        if with_clip:
            g[nid] = _node("LoraLoader", model=model_ref, clip=clip_ref, lora_name=name,
                           strength_model=strength, strength_clip=strength)
            model_ref, clip_ref = [nid, 0], [nid, 1]
        else:
            g[nid] = _node("LoraLoaderModelOnly", model=model_ref, lora_name=name, strength_model=strength)
            model_ref = [nid, 0]
    return model_ref, clip_ref


def _tail(g, model, pos, neg, latent, vae, p, steps, cfg, sampler, scheduler):
    g["3"] = _node("KSampler", seed=p["seed"], steps=steps, cfg=cfg, sampler_name=sampler,
                   scheduler=scheduler, denoise=1, model=model, positive=pos, negative=neg,
                   latent_image=latent)
    g["8"] = _node("VAEDecode", samples=["3", 0], vae=vae)
    g["9"] = _node("SaveImage", filename_prefix="ComfyUI", images=["8", 0])
    return g


# --- SDXL / Pony / Illustrious: one checkpoint file holds model, CLIP and VAE
def _ckpt_arch(ck):
    """Architecture of a checkpoint file, from its header when the file can be found, else from its name."""
    key = json.dumps(comfy_models.FOLDERS, sort_keys=True)
    if _INDEX.get("k") != key:
        _INDEX.update(k=key, i=comfy_models.Index({}))
    return comfy_models.arch_of(ck, _INDEX["i"].path(ck, ("checkpoints",)))


_INDEX = {}


def _find_sdxl(inv):
    out = []
    for ck in inv["checkpoints"]:
        if re.search(r"sam\d|sdpose|pose|detect|segment|depth|controlnet|upscal|refiner", ck, re.I):
            continue
        if _ckpt_arch(ck) not in ("", "sdxl", "sd15"):
            continue                       # a checkpoint file of another family (e.g. Z-Image weights saved in checkpoints)
        if re.search(r"pony", ck, re.I):
            style, note = "pony", ("SDXL Pony. Booru-tag prompts. Stylised/anime/illustration and general-purpose "
                                   "people, strong with Pony LoRAs. Needs score_9, score_8_up, score_7_up tags.")
        elif re.search(r"illustrious|noob|animagine", ck, re.I):
            style, note = "anime_tags", "SDXL anime model. Danbooru-tag prompts. Anime/illustration."
        else:
            style, note = "sd", "SDXL/SD checkpoint. Keyword prompts. General purpose."
        out.append(dict(family="sdxl", model=ck, style=style, notes=note, sizes=SIZES_1MP,
                        lora_hint=r"pony|sdxl" if style == "pony" else r"sdxl|illustrious|noob", files={"ckpt": ck}))
    return out


def _make_sdxl(o, p):
    g = {"4": _node("CheckpointLoaderSimple", ckpt_name=o["files"]["ckpt"])}
    w, h = p["size"]
    model, clip = _stack_loras(g, ["4", 0], ["4", 1], p["loras"], with_clip=True)
    g["5"] = _node("EmptyLatentImage", width=w, height=h, batch_size=1)
    g["52"] = _node("CLIPTextEncode", text=p["positive"], clip=clip)
    g["7"] = _node("CLIPTextEncode", text=p["negative"], clip=clip)
    return _tail(g, model, ["52", 0], ["7", 0], ["5", 0], ["4", 2], p, 25, 5.0, "dpmpp_2m", "karras")


# --- Chroma (Flux-derived, T5 text encoder, real negative prompt)
def _find_chroma(inv):
    out = []
    for kind, names in (("gguf", inv["unet_gguf"]), ("safetensors", inv["unet"])):
        for u in names:
            if not re.search(r"chroma", u, re.I) or re.search(r"edit", u, re.I):
                continue
            t5 = _first(inv["clip"], r"t5xxl", avoid=(r"umt5",))
            vae = _first(inv["vae"], r"^ae\.safetensors$") or _first(inv["vae"], r"flux|(^|\\)ae\b")
            if not (t5 and vae and "chroma" in inv["clip_types"]):
                continue
            out.append(dict(family="chroma", model=u, style="flux",
                            notes="Chroma (Flux-based). Natural-language sentences, no tag lists. "
                                  "Best for photorealism and detailed people. Uses a negative prompt. ~26 steps.",
                            sizes=SIZES_TALL, lora_hint=r"chroma|flux",
                            files={"unet": u, "unet_kind": kind, "clip": t5, "vae": vae}))
    return out


def _make_chroma(o, p):
    f = o["files"]
    g = {"62": _node("UnetLoaderGGUF" if f["unet_kind"] == "gguf" else "UNETLoader", unet_name=f["unet"]),
         "63": _node("CLIPLoader", clip_name=f["clip"], type="chroma", device="default"),
         "64": _node("VAELoader", vae_name=f["vae"])}
    if f["unet_kind"] != "gguf":
        g["62"]["inputs"]["weight_dtype"] = "default"
    w, h = p["size"]
    model, _ = _stack_loras(g, ["62", 0], ["63", 0], p["loras"], with_clip=False)
    g["5"] = _node("EmptyLatentImage", width=w, height=h, batch_size=1)
    g["52"] = _node("CLIPTextEncode", text=p["positive"], clip=["63", 0])
    g["7"] = _node("CLIPTextEncode", text=p["negative"], clip=["63", 0])
    return _tail(g, model, ["52", 0], ["7", 0], ["5", 0], ["64", 0], p, 26, 3.7, "euler", "beta")


# --- Z-Image Turbo family (and its fine-tunes): few steps, cfg 1, no negative prompt
def _find_zimage(inv):
    out = []
    pool = [(u, "UNETLoader") for u in inv["unet"]] + [(c, "CheckpointLoaderSimple") for c in inv["checkpoints"]
                                                     if _ckpt_arch(c) == "zimage"]
    for u, loader in pool:
        if loader == "UNETLoader" and not re.search(r"zit|z[-_ ]?image", u, re.I):
            continue
        clip = _first(inv["clip"], r"qwen_?3_?4b", avoid=(r"vl", r"ace"))
        vae = _first(inv["vae"], r"(^|\\)ae\.safetensors$")
        if not (clip and vae and "lumina2" in inv["clip_types"]):
            continue
        out.append(dict(family="zimage", model=u, style="flux",
                        notes="Z-Image Turbo fine-tune. Fast (~9 steps). Natural-language sentences. "
                              "Good photorealism. NO negative prompt (ignored).",
                        sizes=SIZES_1MP, lora_hint=r"zit|z[-_ ]?image",
                        files={"unet": u, "clip": clip, "vae": vae, "loader": loader}))
    return out


def _make_zimage(o, p):
    f = o["files"]
    # a Z-Image file saved in checkpoints holds only the diffusion weights: its MODEL output is used, text encoder and VAE load separately
    loader = (_node("CheckpointLoaderSimple", ckpt_name=f["unet"]) if f.get("loader") == "CheckpointLoaderSimple"
              else _node("UNETLoader", unet_name=f["unet"], weight_dtype="default"))
    g = {"62": loader,
         "63": _node("CLIPLoader", clip_name=f["clip"], type="lumina2", device="default"),
         "64": _node("VAELoader", vae_name=f["vae"])}
    w, h = p["size"]
    model, _ = _stack_loras(g, ["62", 0], ["63", 0], p["loras"], with_clip=False)
    g["65"] = _node("ModelSamplingAuraFlow", model=model, shift=3.0)
    g["5"] = _node("EmptySD3LatentImage", width=w, height=h, batch_size=1)
    g["52"] = _node("CLIPTextEncode", text=p["positive"], clip=["63", 0])
    g["7"] = _node("ConditioningZeroOut", conditioning=["52", 0])
    return _tail(g, ["65", 0], ["52", 0], ["7", 0], ["5", 0], ["64", 0], p, 9, 1.0, "euler", "simple")


# --- Qwen-Image 2.1 text-to-image
def _find_qwen(inv):
    out = []
    for u in inv["unet"]:
        if not re.search(r"qwen_?image", u, re.I) or re.search(r"edit", u, re.I):
            continue
        v21 = bool(re.search(r"2\.1", u))
        clip = (_first(inv["clip"], r"qwen3vl_8b", avoid=(r"abliterat|heretic",)) if v21
                else _first(inv["clip"], r"qwen_2\.5_vl_7b"))
        vae = (_first(inv["vae"], r"qwen_image_2\.1_vae") if v21 else _first(inv["vae"], r"qwen_image_vae"))
        if not (clip and vae and "qwen_image" in inv["clip_types"]):
            continue
        out.append(dict(family="qwen", model=u, style="flux",
                        notes="Qwen-Image%s. Long natural-language descriptions. Best at text/typography, "
                              "complex scenes and following detailed instructions. Slower. NO negative prompt."
                              % (" 2.1" if v21 else ""),
                        sizes=SIZES_1MP, lora_hint=r"qwen", lora_avoid=r"edit",
                        files={"unet": u, "clip": clip, "vae": vae}))
    return out


def _make_qwen(o, p):
    f = o["files"]
    g = {"62": _node("UNETLoader", unet_name=f["unet"], weight_dtype="default"),
         "63": _node("CLIPLoader", clip_name=f["clip"], type="qwen_image", device="default"),
         "64": _node("VAELoader", vae_name=f["vae"])}
    w, h = p["size"]
    model, _ = _stack_loras(g, ["62", 0], ["63", 0], p["loras"], with_clip=False)
    g["65"] = _node("ModelSamplingAuraFlow", model=model, shift=3.1)
    g["5"] = _node("EmptySD3LatentImage", width=w, height=h, batch_size=1)
    g["52"] = _node("CLIPTextEncode", text=p["positive"], clip=["63", 0])
    g["7"] = _node("ConditioningZeroOut", conditioning=["52", 0])
    return _tail(g, ["65", 0], ["52", 0], ["7", 0], ["5", 0], ["64", 0], p, 25, 1.0, "euler", "simple")


FAMILIES = [
    ("sdxl", _find_sdxl, _make_sdxl),
    ("chroma", _find_chroma, _make_chroma),
    ("zimage", _find_zimage, _make_zimage),
    ("qwen", _find_qwen, _make_qwen),
]
_MAKERS = {fid: make for fid, _, make in FAMILIES}


# ----------------------------- discovery ------------------------------------
def inventory(info):
    return {
        "checkpoints": options_of(info, "CheckpointLoaderSimple", "ckpt_name"),
        "unet": options_of(info, "UNETLoader", "unet_name"),
        "unet_gguf": options_of(info, "UnetLoaderGGUF", "unet_name"),
        "clip": options_of(info, "CLIPLoader", "clip_name"),
        "clip_types": options_of(info, "CLIPLoader", "type"),
        "vae": options_of(info, "VAELoader", "vae_name"),
        "loras": options_of(info, "LoraLoaderModelOnly", "lora_name") or options_of(info, "LoraLoader", "lora_name"),
    }


def types_match(want, have):
    """Can an output of type have feed an input of type want? Wildcards ('*', match/any types of newer nodes) and
    unions ('FLOAT,INT') are honoured, as ComfyUI itself does."""
    want, have = str(want), str(have)
    if want == have or want == "COMBO":
        return True
    wild = lambda t: t == "*" or bool(re.search(r"MATCHTYPE|ANYTYPE|^ANY$|AUTOGROW", t, re.I))
    if wild(want) or wild(have):
        return True
    return bool(set(want.split(",")) & set(have.split(",")))


def _data_types(info):
    key = id(info)
    if _DATA.get("k") != key:
        _DATA.update(k=key, v={o for m in info.values() for o in (m.get("output") or []) if isinstance(o, str)})
    return _DATA["v"]


_DATA = {}


def discover(info):
    """Every runnable option, each with a unique key."""
    inv = inventory(info)
    opts = []
    for fid, find, _ in FAMILIES:
        try:
            found = find(inv)
        except Exception:
            found = []
        for o in found:
            o["key"] = "%s: %s" % (fid, o["model"])
            opts.append(o)
    return opts


def lora_candidates(opt, inv_loras):
    """LoRAs whose name suggests they belong to this model family."""
    hint, avoid = opt.get("lora_hint"), opt.get("lora_avoid")
    return [n for n in inv_loras
            if hint and re.search(hint, n, re.I) and not (avoid and re.search(avoid, n, re.I))]


# ----------------------------- validation -----------------------------------
def fill_defaults(wf, info):
    """Give every missing required setting (a number, text, switch or list choice - not a link) the default ComfyUI
    lists for it. Example workflows saved by older or newer ComfyUI versions often lack a setting a node has now, and
    ComfyUI refuses the whole graph for it. Returns ["node.field", ...] that were filled."""
    out = []
    for nid, node in wf.items():
        spec = (info.get(node.get("class_type")) or {}).get("input", {}).get("required") or {}
        inputs = node.setdefault("inputs", {})
        for field, s in spec.items():
            if field in inputs or any(k.startswith(field + ".") for k in inputs) or not s:
                continue
            extra = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
            if isinstance(s[0], list):
                value = extra.get("default", s[0][0] if s[0] else None)
            elif s[0] == "COMBO":
                opts = extra.get("options") or []
                value = extra.get("default", opts[0] if opts else None)
            elif s[0] in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                value = extra.get("default", {"INT": 0, "FLOAT": 0.0, "STRING": "", "BOOLEAN": False}[s[0]])
            else:
                continue                         # a link (IMAGE, MODEL, ...) cannot be made up
            if value is None:
                continue
            inputs[field] = value
            out.append("%s.%s" % (nid, field))
    return out


def validate(wf, info):
    """List of problems found by checking the graph against /object_info (empty = ok)."""
    errs = []
    for nid, node in wf.items():
        cls = node.get("class_type")
        spec = info.get(cls)
        if not spec:
            errs.append("node %s: type %s is not installed" % (nid, cls)); continue
        inputs = node.get("inputs", {})
        for sec in ("required", "optional"):
            for field, s in (spec.get("input", {}).get(sec) or {}).items():
                if field not in inputs:
                    t = s[0] if s and isinstance(s[0], str) else "COMBO"
                    grows = any(k.startswith(field + ".") for k in inputs)          # dynamic inputs: values.a, format.codec
                    editor_only = t not in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO") and t not in _data_types(info) \
                        and "DYNAMIC" not in t.upper()
                    if sec == "required" and not grows and not editor_only:
                        errs.append("node %s (%s): missing input %s" % (nid, cls, field))
                    continue
                v = inputs[field]
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                    src = wf.get(v[0])
                    if src is None: errs.append("node %s.%s links to missing node %s" % (nid, field, v[0])); continue
                    outs = (info.get(src.get("class_type")) or {}).get("output", [])
                    if not isinstance(v[1], int) or v[1] >= len(outs):
                        errs.append("node %s.%s links to a missing output of node %s" % (nid, field, v[0])); continue
                    want = s[0] if isinstance(s[0], str) else "COMBO"
                    if not types_match(want, outs[v[1]]):
                        errs.append("node %s.%s wants %s but node %s gives %s" % (nid, field, want, v[0], outs[v[1]]))
                    continue
                opts = s[0] if isinstance(s[0], list) else (s[1].get("options") if len(s) > 1 and isinstance(s[1], dict) else None)
                if opts and all(isinstance(o, dict) for o in opts):      # dynamic combo: options carry their own inputs
                    opts = [o.get("key") for o in opts]
                if opts is not None and v not in opts:
                    errs.append("node %s.%s: %r is not a listed value" % (nid, field, v))
                extra = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if "min" in extra and v < extra["min"]: errs.append("node %s.%s below minimum" % (nid, field))
                    if "max" in extra and v > extra["max"]: errs.append("node %s.%s above maximum" % (nid, field))
    return errs


# ----------------------------- the LLM steps --------------------------------
def _choose_option_schema(keys):
    return {"type": "object", "properties": {"option": {"type": "string", "enum": keys},
                                             "why": {"type": "string"}},
            "required": ["option", "why"]}


def _details_schema(sizes, loras):
    lora_item = {"type": "object", "properties": {
        "name": {"type": "string", "enum": loras},
        "strength": {"type": "number", "minimum": 0.2, "maximum": 1.3}},
        "required": ["name", "strength"]}
    props = {"positive_prompt": {"type": "string"}, "negative_prompt": {"type": "string"},
             "size": {"type": "string", "enum": list(sizes)}, "why": {"type": "string"},
             "loras": {"type": "array", "items": lora_item, "maxItems": 2}}
    if not loras:
        props["loras"] = {"type": "array", "items": {"type": "string"}, "maxItems": 0}
    return {"type": "object", "properties": props,
            "required": ["positive_prompt", "negative_prompt", "size", "loras", "why"]}


CHOOSE_TEXT = """You are choosing which installed AI image model to use for a request.
USER REQUEST: {goal}

INSTALLED OPTIONS (pick exactly one key):
{menu}
{avoid}
Choose the model that will best satisfy the request (subject matter, realism vs. illustration, text in image).
Return JSON: option (one of the keys above, copied exactly), why (one short sentence)."""

DETAIL_TEXT = """You are writing the generation settings for an AI image model.
USER REQUEST: {goal}
MODEL: {model}
ABOUT THIS MODEL: {notes}
PROMPT SYNTAX REQUIRED: {guide}
IMAGE SIZES: {sizes}
{lora_block}
Return JSON:
positive_prompt: the prompt, in the required syntax, keeping EVERY element of the user request
negative_prompt: short comma-separated list of unwanted things (never something the request asks for){neg_note}
size: one of {size_keys} (portrait for a standing person, landscape for scenery or wide scenes)
loras: [] or up to 2 of the offered LoRAs with a strength; only use one if it clearly helps the request.
  If you use a LoRA, put its trigger words in positive_prompt.
why: one short sentence"""


def build(goal, info, ask, guides, lora_notes=None, exclude=(), log=print, use_loras=True):
    """
    goal: the user's request.  info: /object_info.  ask(text, schema) -> dict or None (the loaded LLM).
    guides: {style: prompt-syntax text}.  lora_notes: {lora file: {notes}} (trigger words etc.).
    exclude: option keys already tried.  Returns dict(workflow, option, style, positive, negative, why).
    """
    lora_notes = lora_notes or {}
    all_opts = discover(info)
    if not all_opts:
        raise BuildError("No supported model family is installed. Supported: sdxl/pony (checkpoint), "
                         "chroma, z-image, qwen-image (see FAMILIES in comfy_builder.py).")
    opts = [o for o in all_opts if o["key"] not in exclude]
    if not opts:
        raise BuildError("every installed option has been tried")

    # ---- step 1: pick the model
    if len(opts) == 1:
        pick, why1 = opts[0], "only option installed"
    else:
        menu = "\n".join("- %s\n    %s" % (o["key"], o["notes"]) for o in opts)
        avoid = ("\nALREADY TRIED AND NOT GOOD ENOUGH (not offered): %s\n" % ", ".join(exclude)) if exclude else ""
        res = ask(CHOOSE_TEXT.format(goal=goal, menu=menu, avoid=avoid), _choose_option_schema([o["key"] for o in opts]))
        pick = next((o for o in opts if res and res.get("option") == o["key"]), None)
        why1 = (res or {}).get("why", "")
        if pick is None:
            pick = opts[0]; why1 = "the model gave no usable answer, using the first installed option"
            log("  [build] model choice failed - falling back to %s" % pick["key"])
    log("  [build] model: %s (%s)" % (pick["key"], why1))

    # ---- step 2: prompt, size, LoRAs
    inv_loras = inventory(info)["loras"]
    cands = lora_candidates(pick, inv_loras)[:25] if use_loras else []
    if cands:
        lines = []
        for n in cands:
            about = lora_notes.get(n) or {}
            lines.append("- %s %s" % (n, json.dumps(about, ensure_ascii=False) if about else ""))
        lora_block = "LORAS YOU MAY USE (optional):\n" + "\n".join(lines) + "\n"
    else:
        lora_block = "No LoRAs are available for this model; return loras: [].\n"
    neg_note = ""
    if pick["family"] in ("zimage", "qwen"):
        neg_note = " (this model ignores it; return an empty string)"
    text = DETAIL_TEXT.format(
        goal=goal, model=pick["model"], notes=pick["notes"], guide=guides.get(pick["style"], guides.get("keep", "")),
        sizes=", ".join("%s=%dx%d" % (k, *v) for k, v in pick["sizes"].items()), lora_block=lora_block,
        neg_note=neg_note, size_keys="/".join(pick["sizes"]))
    res = ask(text, _details_schema(pick["sizes"], cands))
    if not res or not str(res.get("positive_prompt", "")).strip():
        raise BuildError("the model did not return a usable prompt")
    loras = []
    for l in (res.get("loras") or [])[:2]:
        if isinstance(l, dict) and l.get("name") in cands:
            loras.append((l["name"], max(0.2, min(1.3, float(l.get("strength", 0.8))))))
    size = pick["sizes"].get(res.get("size"), next(iter(pick["sizes"].values())))
    params = dict(positive=str(res["positive_prompt"]).strip(),
                  negative="" if pick["family"] in ("zimage", "qwen") else str(res.get("negative_prompt", "")).strip(),
                  size=size, loras=loras, seed=random.randint(0, 2**31 - 1))
    wf = _MAKERS[pick["family"]](pick, params)
    errs = validate(wf, info)
    if errs:
        raise BuildError("built graph failed validation:\n  " + "\n  ".join(errs))
    log("  [build] %dx%d, LoRAs: %s" % (size[0], size[1], [n for n, _ in loras] or "none"))
    log("  [build] prompt: %s" % params["positive"])
    return {"workflow": wf, "option": pick["key"], "style": pick["style"], "positive": params["positive"],
            "negative": params["negative"], "why": why1 + " | " + str(res.get("why", ""))}
