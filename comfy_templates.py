#!/usr/bin/env python3
"""
comfy_templates.py - ComfyUI's own example workflows ("templates") as starting graphs for the builder.

ComfyUI ships a working example workflow for nearly every model family it supports (SDXL, Flux, Chroma, Z-Image,
Qwen-Image, Wan, LTX, Hunyuan Video, MiniMax H3, ...), including which model files each one needs and where to download
them. That makes them the most reliable source of "the correct way to run model X" on any machine, whether or not the
user has saved workflows of their own.

The templates are saved in the editor's (UI) format. This module:
  - finds them (ComfyUI's Python packages on disk, else ComfyUI's own /templates web route),
  - converts them to the API format the loop runs (subgraphs expanded, bypassed nodes passed through, notes dropped),
  - swaps each model file for the installed copy of the same file or the same model family,
  - reports the files that are still missing, with the template's own download link and folder.
"""
import copy, glob, json, os, re, urllib.parse, urllib.request

import comfy_builder, comfy_facts, comfy_models, comfy_profile

WIDGET_TYPES = ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")
CONTROL_WORDS = ("fixed", "increment", "decrement", "randomize")
UI_ONLY = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode", "Label (rgthree)", "Fast Groups Bypasser (rgthree)"}
VIDEO_SAVERS = re.compile(r"^(SaveVideo|SaveWEBM|SaveAnimatedWEBP|SaveAnimatedPNG|VHS_VideoCombine|CreateVideo)$|VideoCombine|SaveVideo", re.I)
IMAGE_SAVERS = re.compile(r"^SaveImage", re.I)
LOADER_DIR = {"CheckpointLoaderSimple": "checkpoints", "UNETLoader": "diffusion_models", "UnetLoaderGGUF": "unet",
              "CLIPLoader": "text_encoders", "DualCLIPLoader": "text_encoders", "TripleCLIPLoader": "text_encoders",
              "VAELoader": "vae", "LoraLoader": "loras", "LoraLoaderModelOnly": "loras"}
# words in a model file name that make it a different job of the same family (an edit model is not a text-to-image model)


def _spec_type(s):
    if not isinstance(s, (list, tuple)) or not s:
        return "*"
    return "COMBO" if isinstance(s[0], list) else str(s[0])


def _widget_inputs(meta):
    """[(name, spec)] of a node's inputs that the editor shows as widgets, in the order widgets_values stores them."""
    out = []
    for sec in ("required", "optional"):
        for f, s in ((meta.get("input") or {}).get(sec) or {}).items():
            out.append((f, s))
    return out


def _is_widget(spec):
    t = _spec_type(spec)
    return t in WIDGET_TYPES or "DYNAMICCOMBO" in t.upper()


def _assign_widgets(cls_meta, values, dest):
    """Put a UI node's widgets_values on its API inputs by name. Unknown layouts are skipped, never guessed."""
    if isinstance(values, dict):                         # some custom nodes store widgets by name
        for k, v in values.items():
            if not isinstance(v, (dict, list)):
                dest.setdefault(k, v)
        return
    vals, i = list(values or []), 0
    for name, spec in _widget_inputs(cls_meta):
        t = _spec_type(spec)
        if not _is_widget(spec):
            continue
        if i >= len(vals):
            break
        v = vals[i]
        i += 1
        dest[name] = v
        extra = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if t == "INT" and i < len(vals) and isinstance(vals[i], str) and vals[i] in CONTROL_WORDS and (
                extra.get("control_after_generate") or re.search(r"seed", name)):
            i += 1                                          # the "randomize/fixed" widget after a seed
        elif t == "INT" and i < len(vals) and isinstance(vals[i], str) and vals[i] in CONTROL_WORDS:
            i += 1
        if "DYNAMICCOMBO" in t.upper():                     # the chosen option's own widgets follow, named option.sub
            for opt in extra.get("options") or []:
                if isinstance(opt, dict) and opt.get("key") == v:
                    # ComfyUI lists an option's own inputs under "inputs" (a node's under "input")
                    for sub, sspec in _widget_inputs({"input": opt.get("inputs") or opt.get("input") or {}}):
                        if _is_widget(sspec) and i < len(vals):
                            dest["%s.%s" % (name, sub)] = vals[i]
                            i += 1
                            if (_spec_type(sspec) == "INT" and i < len(vals) and isinstance(vals[i], str)
                                    and vals[i] in CONTROL_WORDS):
                                i += 1                      # a sub-seed's "randomize/fixed" widget
        if t == "COMBO" and extra.get("image_upload") and i < len(vals) and vals[i] in ("image", "video", "audio"):
            i += 1                                          # the upload button keeps a value too


def _links_of(container):
    """{link id: (origin node, origin slot, target node, target slot)} for list-style and dict-style links."""
    out = {}
    for l in container.get("links") or []:
        if isinstance(l, dict):
            out[l["id"]] = (l["origin_id"], l["origin_slot"], l["target_id"], l["target_slot"])
        elif isinstance(l, list) and len(l) >= 5:
            out[l[0]] = (l[1], l[2], l[3], l[4])
    return out


class Converter:
    def __init__(self, ui, info):
        self.ui, self.info = ui, info
        self.defs = {s["id"]: s for s in ((ui.get("definitions") or {}).get("subgraphs") or [])}
        self.api, self.models, self.missing_classes = {}, {}, set()
        self.n = 0

    def _new_id(self):
        self.n += 1
        return str(self.n)

    def convert(self):
        self._level(self.ui.get("nodes") or [], _links_of(self.ui), None, depth=0)
        self._prune()
        return self.api

    def _level(self, nodes, links, parent_inputs, depth):
        """Convert one graph level. parent_inputs: what feeds this subgraph's inputs (by slot). Returns its outputs by slot."""
        if depth > 6:
            return {}
        by_id = {n["id"]: n for n in nodes}
        ids, outputs, memo = {}, {}, {}

        def node_out(nid, slot, seen=()):
            """('link', api id, slot) | ('value', v) | None for an output used at this level."""
            if (nid, slot) in memo:
                return memo[(nid, slot)]
            if nid in seen:
                return None
            seen = seen + (nid,)
            res = None
            if nid == -10:                                   # the subgraph's own input
                res = (parent_inputs or {}).get(slot)
            elif nid in by_id:
                n = by_id[nid]
                t, mode = n.get("type"), n.get("mode", 0)
                if mode == 2:
                    res = None
                elif t == "Reroute":
                    src = next((i.get("link") for i in n.get("inputs") or [] if i.get("link") is not None), None)
                    res = link_src(src, seen)
                elif t == "PrimitiveNode":
                    w = n.get("widgets_values") or []
                    res = ("value", w[0]) if w else None
                elif mode == 4:                              # bypassed: the input of the same type passes through
                    outs = n.get("outputs") or []
                    want = outs[slot].get("type") if slot < len(outs) else None
                    src = next((i.get("link") for i in n.get("inputs") or [] if i.get("link") is not None and i.get("type") == want), None)
                    res = link_src(src, seen)
                elif t in self.defs:
                    res = sub_outputs(n).get(slot)
                elif nid in ids:
                    res = ("link", ids[nid], slot)
            memo[(nid, slot)] = res
            return res

        def link_src(link_id, seen=()):
            if link_id is None or link_id not in links:
                return None
            o, os_, _, _ = links[link_id]
            return node_out(o, os_, seen)

        expanded = {}

        def sub_outputs(n):
            if n["id"] in expanded:
                return expanded[n["id"]]
            expanded[n["id"]] = {}
            sg = self.defs[n["type"]]
            sg_inputs = sg.get("inputs") or []
            ui_inputs = {i["name"]: i for i in n.get("inputs") or []}
            wnames = [i["name"] for i in sg_inputs if str(i.get("type")).upper() in WIDGET_TYPES]
            wvals = n.get("widgets_values")
            wmap = dict(zip(wnames, wvals)) if isinstance(wvals, list) and len(wvals) == len(wnames) else {}
            feed = {}
            for slot, si in enumerate(sg_inputs):
                ui = ui_inputs.get(si["name"])
                if ui and ui.get("link") is not None:
                    feed[slot] = link_src(ui["link"])
                elif si["name"] in wmap:
                    feed[slot] = ("value", wmap[si["name"]])
            inner_links = _links_of(sg)
            outs = self._level(sg.get("nodes") or [], inner_links, feed, depth + 1)
            expanded[n["id"]] = outs
            return outs

        # 1. give every real node an API id first (links may point forward)
        for n in nodes:
            t = n.get("type")
            if t in UI_ONLY or t in self.defs or n.get("mode", 0) in (2, 4):
                continue
            if t not in self.info:
                self.missing_classes.add(t)
                continue
            ids[n["id"]] = self._new_id()
        # 2. inputs
        for n in nodes:
            if n["id"] not in ids:
                continue
            meta = self.info[n["type"]]
            inputs = {}
            _assign_widgets(meta, n.get("widgets_values"), inputs)
            for pos, i in enumerate(n.get("inputs") or []):
                src = link_src(i.get("link")) if i.get("link") is not None else None
                if src is None:
                    continue
                name = i.get("name")
                inputs[name] = [src[1], src[2]] if src[0] == "link" else src[1]
            api_id = ids[n["id"]]
            self.api[api_id] = {"class_type": n["type"], "inputs": inputs, "_meta": {"title": n.get("title") or n["type"]}}
            for m in (n.get("properties") or {}).get("models") or []:
                if isinstance(m, dict) and m.get("name"):
                    self.models.setdefault(api_id, []).append({"name": m["name"], "url": m.get("url", ""), "directory": m.get("directory", "")})
        # 3. what this level hands back to its parent (subgraph outputs; an unknown wire leaves that output empty)
        for lid, (o, os_, tnode, tslot) in links.items():
            if tnode == -20:
                outputs[tslot] = node_out(o, os_)
        return outputs

    def _prune(self):
        """Keep only nodes that lead to an output node."""
        outs = [i for i, n in self.api.items() if (self.info.get(n["class_type"]) or {}).get("output_node")
                and not re.search("Preview", n["class_type"])]
        keep, stack = set(), list(outs)
        while stack:
            x = stack.pop()
            if x in keep or x not in self.api:
                continue
            keep.add(x)
            stack += [v[0] for v in self.api[x]["inputs"].values() if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)]
        for i in list(self.api):
            if i not in keep:
                del self.api[i]
                self.models.pop(i, None)
        # drop links to removed nodes (e.g. an optional input fed only by a preview branch)
        for n in self.api.values():
            for k, v in list(n["inputs"].items()):
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in self.api:
                    del n["inputs"][k]


def ui_to_api(ui, info):
    """(api graph, {api node id: [model file facts]}, missing node classes) for an editor-format workflow."""
    c = Converter(ui, info)
    g = c.convert()
    return g, c.models, sorted(c.missing_classes)


def resolve_switches(g, info):
    """Settle what a template fixes in place: a switch whose on/off value is a constant becomes the branch it picks,
    and a preview node used as a pass-through (it only shows a value in the editor) is skipped. Nodes that then feed
    no output are dropped (e.g. a prompt enhancer that is switched off). The graph keeps doing exactly what it did,
    but a prompt reaches its text encoder as plain text, where the builder and the loop can find it."""
    g = {k: dict(copy.deepcopy(n), inputs=dict(n.get("inputs") or {})) for k, n in g.items()}

    def link(v):
        return isinstance(v, list) and len(v) == 2 and isinstance(v[1], int) and str(v[0]) in g

    def replace(nid, value):
        """Everything that used node nid's first output gets value (a link or a literal) instead."""
        for n in g.values():
            for k, v in list(n["inputs"].items()):
                if isinstance(v, list) and len(v) == 2 and str(v[0]) == nid and v[1] == 0:
                    n["inputs"][k] = copy.deepcopy(value)

    for _ in range(len(g)):
        done = True
        for nid, n in list(g.items()):
            ins, c = n["inputs"], n["class_type"]
            if "Switch" in c and "on_true" in ins and "on_false" in ins and len((info.get(c) or {}).get("output") or [0]) == 1:
                on = _const(g, ins.get("switch"))
                if isinstance(on, bool):
                    pick = ins.get("on_true" if on else "on_false")
                    if pick is not None and pick != [nid, 0]:
                        replace(nid, pick)
                        del g[nid]
                        done = False
                        break
            if c == "PreviewAny" and "source" in ins and any(
                    isinstance(v, list) and len(v) == 2 and str(v[0]) == nid for m in g.values() for v in m["inputs"].values()):
                replace(nid, ins["source"])
                del g[nid]
                done = False
                break
        if done:
            break
    # keep what leads to an output node
    keep, stack = set(), [k for k, n in g.items() if (info.get(n["class_type"]) or {}).get("output_node")]
    while stack:
        k = stack.pop()
        if k in keep or k not in g:
            continue
        keep.add(k)
        stack.extend(str(v[0]) for v in g[k]["inputs"].values() if link(v))
    return {k: n for k, n in g.items() if k in keep} if keep else g


def broken_inputs(g, info):
    """Required link inputs with nothing connected (a template whose conversion lost a wire is not used)."""
    data_types = {o for m in info.values() for o in (m.get("output") or []) if isinstance(o, str)}
    out = []
    for nid, n in g.items():
        meta = info.get(n["class_type"]) or {}
        for f, spec in ((meta.get("input") or {}).get("required") or {}).items():
            t = _spec_type(spec)
            if _is_widget(spec) or t not in data_types or t == "*":
                continue                                     # widgets, editor-only previews, growing input lists
            if f not in n["inputs"] and not any(k.startswith(f + ".") for k in n["inputs"]):
                out.append("%s.%s" % (nid, f))
    return out


def media_of(g):
    """'video', 'image', 'audio', '3d' or '' from the graph's save node."""
    classes = [n["class_type"] for n in g.values()]
    if any(re.search(r"Save.*(GLB|Mesh|3D)", c, re.I) for c in classes):
        return "3d"                                  # a 3D model is the product; its preview pictures are not
    if any(VIDEO_SAVERS.search(c) for c in classes):
        return "video"
    if any(IMAGE_SAVERS.search(c) for c in classes):
        return "image"
    if any(re.search(r"SaveAudio", c) for c in classes):
        return "audio"
    return ""


def needs_input_media(g):
    """True if the graph loads an image/video/audio the user would have to supply."""
    return any(re.search(r"^Load(Image|Video|Audio)", n["class_type"]) for n in g.values())


# ----------------------------- finding templates ------------------------------
def template_dirs(roots):
    """Folders that hold ComfyUI's template JSON files, searched next to the given ComfyUI folders."""
    out = []
    for r in roots:
        if not r:
            continue
        for pat in ("comfyui_workflow_templates*/templates", "comfyui_workflow_templates_json/templates"):
            for sp in (r, os.path.join(r, ".venv", "Lib", "site-packages"), os.path.join(r, "python_embeded", "Lib", "site-packages"),
                       os.path.join(r, "venv", "Lib", "site-packages")):
                for d in glob.glob(os.path.join(sp, pat)):
                    if os.path.isdir(d) and glob.glob(os.path.join(d, "*.json")) and d not in out:
                        out.append(d)
            for d in glob.glob(os.path.join(r, ".venv", "lib", "python3*", "site-packages", "comfyui_workflow_templates*", "templates")):
                if os.path.isdir(d) and d not in out:
                    out.append(d)
    return out


def _http_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def load_index(dirs, base_url=None, cache_dir=None):
    """[{name, title, mediaType, tags, models, openSource, size}] of the local-model templates (cloud/API ones are left out)."""
    raw = None
    for d in dirs:
        p = os.path.join(d, "index.json")
        if os.path.isfile(p):
            try:
                raw = json.load(open(p, encoding="utf-8"))
                break
            except Exception:
                pass
    if raw is None and base_url:
        try:
            raw = _http_json(base_url.rstrip("/") + "/templates/index.json")
        except Exception:
            raw = None
    out = []
    for cat in raw or []:
        for t in cat.get("templates") or []:
            name = t.get("name")
            if not name or name.startswith("api_") or t.get("openSource") is False:
                continue
            out.append({"name": name, "title": t.get("title", ""), "description": t.get("description", ""),
                        "mediaType": t.get("mediaType", ""), "tags": t.get("tags") or [], "models": t.get("models") or [],
                        "size": t.get("size") or 0, "category": cat.get("category", "")})
    if not out:                                          # no index: every JSON in the folders
        for d in dirs:
            for p in sorted(glob.glob(os.path.join(d, "*.json"))):
                name = os.path.splitext(os.path.basename(p))[0]
                if not name.startswith(("api_", "index")):
                    out.append({"name": name, "title": name, "description": "", "mediaType": "", "tags": [], "models": [], "size": 0})
    return out


NOTES = {}     # model file -> the text of the Note nodes in ComfyUI's example workflows that use it (prompting tips)


def note_texts(ui):
    """The text of a UI workflow's Note / MarkdownNote nodes, its subgraphs included."""
    nodes = list(ui.get("nodes") or [])
    for sg in ((ui.get("definitions") or {}).get("subgraphs") or []):
        nodes += sg.get("nodes") or []
    out = []
    for n in nodes:
        if n.get("type") in ("Note", "MarkdownNote"):
            for v in n.get("widgets_values") or []:
                if isinstance(v, str) and v.strip():
                    out.append(v.strip())
    return out


def load_template(name, dirs, base_url=None, cache_dir=None):
    for d in dirs:
        p = os.path.join(d, name + ".json")
        if os.path.isfile(p):
            try:
                return json.load(open(p, encoding="utf-8"))
            except Exception:
                return None
    if cache_dir:
        p = os.path.join(cache_dir, re.sub(r"[^\w.\-]", "_", name) + ".json")
        if os.path.isfile(p):
            try:
                return json.load(open(p, encoding="utf-8"))
            except Exception:
                pass
    if base_url:
        try:
            g = _http_json(base_url.rstrip("/") + "/templates/" + urllib.parse.quote(name) + ".json")
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                json.dump(g, open(os.path.join(cache_dir, re.sub(r"[^\w.\-]", "_", name) + ".json"), "w", encoding="utf-8"))
            return g
        except Exception:
            return None
    return None


# ----------------------------- fitting a template to this computer -----------
MAIN_LOADER = re.compile(r"UNETLoader|UnetLoaderGGUF|CheckpointLoader", re.I)


MEDIA_RULES = 3          # how learn() reads a template's media; a record made by older rules is read again


def learn(api, models, media):
    """What a ComfyUI example workflow shows about its files, kept in model_facts.json: where each file is downloaded
    from, and what its one main model makes (a video template's model makes videos, a sound template's model sound). Called for the template as
    published and for its copy fitted to the installed files (so the installed file learns it too)."""
    for ms in models.values():
        for m in ms:
            if m.get("url"):
                comfy_facts.put(m["name"], url=m["url"])
    mains = {v for n in api.values() if MAIN_LOADER.search(n["class_type"])
             for v in n["inputs"].values() if isinstance(v, str) and comfy_models.FILE_RE.search(v)}
    if len(mains) == 1 and media:
        f = next(iter(mains))
        have = comfy_facts.get(f)
        if media in ("image", "video") and needs_input_media(api) and not comfy_profile.prompt_nodes(api)[0]:
            media = "other"     # it turns a given picture or video into something (a pose map, a mask): not a generator
        # a template is evidence and beats a guess. Among templates: video beats image (a video model also makes
        # single pictures, never the reverse), and image or video beats sound, 3D or a tool. A record made by older
        # rules is read again.
        rank = {"video": 3, "image": 2}
        fresh = (not have.get("media") or not have.get("media_from", "").startswith("ComfyUI")
                 or have.get("media_rules") != MEDIA_RULES)
        if fresh or rank.get(media, 1) > rank.get(have.get("media"), 1):
            comfy_facts.put(f, media=media, media_from="ComfyUI's example workflow", media_rules=MEDIA_RULES)


def _remote(wanted):
    """{"arch", "sig"} of a template's model file that is not installed, read once from its header on the web (the
    header only: tens to hundreds of KB) and remembered in model_facts.json; {} when it cannot be read."""
    f = comfy_facts.get(wanted)
    if f.get("sig") or f.get("remote_failed") or not f.get("url") or not re.search(r"\.(safetensors|sft)$", wanted, re.I):
        return f
    import struct
    try:
        def part(a, b):
            req = urllib.request.Request(f["url"], headers={"User-Agent": "Conjure/1.0 (model check)",
                                                            "Range": "bytes=%d-%d" % (a, b)})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read(b - a + 1)
        n = struct.unpack("<Q", part(0, 7))[0]
        if n > 50_000_000:
            raise ValueError("header too large")
        h = json.loads(part(8, 8 + n - 1))
        h.pop("__metadata__", None)
        shapes = {comfy_models._PREFIX.sub("", k): v.get("shape") or [] for k, v in h.items() if isinstance(v, dict)}
        comfy_facts.put(wanted, arch=comfy_models.arch_from_keys(list(shapes)), sig=comfy_models.signature(shapes))
    except Exception:
        comfy_facts.put(wanted, remote_failed=True)
    return comfy_facts.get(wanted)


def _local_layout(name, index):
    """(architecture, signature) of an installed file, read from its header the same way as _remote's."""
    h = comfy_profile.read_header(index.path(name)) if index.path(name) else None
    if not h:
        return "", ""
    return comfy_models.arch_from_keys([comfy_models._PREFIX.sub("", k) for k in h[1]]), comfy_models.signature(h[1])


def match_file(wanted, options, index, loader_cls="", takes_picture=False, few_steps=False):
    """The installed option that is this file or the same model. Returns (spelling, how) or (None, '').
    Same model: the same name apart from its precision or quantization, or - for a template that does not change a
    given picture - a file whose weights are laid out exactly like the template's file (a fine-tune or copy of it),
    read from both files' headers. Never by family words in the names."""
    hit = index.resolve(wanted, options)
    if hit:
        return hit, "same file"
    if re.search(r"Lora", loader_cls or ""):
        return None, ""                                  # a LoRA is a specific add-on: another one is not the same thing
    want_t = comfy_profile.family_tokens(wanted)
    files = [o for o in options if isinstance(o, str) and comfy_models.FILE_RE.search(o)]
    same = [o for o in files if want_t and comfy_profile.family_tokens(o) == want_t]
    if same:
        return sorted(same, key=lambda o: (len(o), o))[0], "same model, another precision"
    if takes_picture:
        return None, ""          # an editing or image-to-video model has the same layout as its text-only sibling
    if few_steps and (not loader_cls or MAIN_LOADER.search(loader_cls)):
        return None, ""          # a few-step schedule was made for that exact (distilled) main model
    far = _remote(wanted)
    if not far.get("sig") or not far.get("arch"):
        return None, ""
    cands = [o for o in files if comfy_facts.get(o).get("edits") is not True
             and _local_layout(o, index) == (far["arch"], far["sig"])]
    if cands:
        return sorted(cands, key=lambda o: (len(o), o))[0], "same weight layout as the template's file (%s)" % far["arch"]
    return None, ""


def _const(g, v):
    """Literal value of an input, following a link to a Primitive* node; None if unknown."""
    if isinstance(v, list) and len(v) == 2 and str(v[0]) in g:
        n = g[str(v[0])]
        if n["class_type"].startswith("Primitive"):
            return _const(g, n["inputs"].get("value"))
        return None
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def switch_variants(g, info, limit=6):
    """The graph with each constant on/off switch flipped (a Primitive feeding several switches flips them together),
    settled with resolve_switches: the branches a template has switched off, e.g. a second model it offers."""
    out, done = [], set()
    for nid, n in g.items():
        ins = n.get("inputs") or {}
        if "Switch" not in n["class_type"] or "on_true" not in ins or "on_false" not in ins:
            continue
        v = ins.get("switch")
        on = _const(g, v)
        src = str(v[0]) if isinstance(v, list) and len(v) == 2 else nid
        if not isinstance(on, bool) or src in done:
            continue
        done.add(src)
        h = copy.deepcopy(g)
        if src == nid:
            h[nid]["inputs"]["switch"] = not on
        else:
            h[src]["inputs"]["value"] = not on
        try:
            out.append(resolve_switches(h, info))
        except Exception:
            continue
        if len(out) >= limit:
            break
    return out


def active_nodes(g):
    """Nodes that feed a sampler or guider through the branches that are switched on."""
    seen, stack = set(), [nid for nid, n in g.items() if re.search(r"Sampler|Guider", n["class_type"])]
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in g:
            continue
        seen.add(nid)
        ins = g[nid]["inputs"]
        keys = list(ins)
        if "Switch" in g[nid]["class_type"] and "on_true" in ins and "on_false" in ins:
            on = _const(g, ins.get("switch"))
            if on is not None:
                keys = ["on_true" if on else "on_false"]
        for k in keys:
            v = ins.get(k)
            if isinstance(v, list) and len(v) == 2 and str(v[0]) in g:
                stack.append(str(v[0]))
    return seen


# speed adapters: the template's step count / sampler only work with them loaded


def few_step(g):
    """True if the template samples in very few steps (a distilled schedule)."""
    for n in g.values():
        ins = n["inputs"]
        if n["class_type"] == "ManualSigmas":
            sig = str(_const(g, ins.get("sigmas")) or "")
            if 0 < sig.count(",") <= 10:
                return True
        st = _const(g, ins.get("steps"))
        if isinstance(st, (int, float)) or (isinstance(st, str) and st.isdigit()):
            if 0 < int(st) <= 10:
                return True
        if str(ins.get("sampler_name", "")).lower() in ("lcm", "dpmpp_sde_gpu_lcm"):
            return True
    return False


def required_lora(g, nid, name):
    """A LoRA the template cannot run without: it is switched on in the model path, and it is a speed adapter or the
    template samples in a few steps (that schedule was made for the adapter)."""
    if nid not in active_nodes(g):
        return False
    return few_step(g) or comfy_facts.is_speed_lora(name, ask=False)


def adapt(g, models, info, index):
    """Swap the template's model files for installed ones. Returns (graph, swaps, missing).
    missing: [{"name", "url", "directory", "node", "field", "class"}] for files with no installed match.
    A missing add-on LoRA is removed from the graph; a missing base model, text encoder, VAE, or a speed adapter LoRA the
    template's few-step schedule depends on, is reported (without the adapter the schedule makes poor video and sound)."""
    g = copy.deepcopy(g)
    fields = comfy_models.file_fields(info)
    swaps, missing = [], []
    facts = {m["name"]: m for ms in models.values() for m in ms}
    takes_picture, few_steps = needs_input_media(g), few_step(g)
    for nid in list(g):
        if nid not in g:
            continue
        n = g[nid]
        cls = n["class_type"]
        for f, v in list(n["inputs"].items()):
            if not isinstance(v, str) or not comfy_models.FILE_RE.search(v):
                continue
            opts = fields.get((cls, f))
            if opts is None:
                continue
            hit, how = match_file(v, opts, index, cls, takes_picture, few_steps)
            if hit is None and cls == "UNETLoader":
                # the same model saved as a checkpoint file (diffusion weights only): load it with CheckpointLoaderSimple
                alt, how2 = match_file(v, fields.get(("CheckpointLoaderSimple", "ckpt_name"), []), index, "", takes_picture, few_steps)
                if alt:
                    n["class_type"] = "CheckpointLoaderSimple"
                    n["inputs"] = {"ckpt_name": alt}
                    swaps.append("%s -> %s (checkpoint file, %s)" % (v, alt, how2))
                    continue
                # the same model as a GGUF (a smaller, quantized copy in models/unet): load it with UnetLoaderGGUF
                alt, how2 = match_file(v, fields.get(("UnetLoaderGGUF", "unet_name"), []), index, "", takes_picture, few_steps)
                if alt:
                    n["class_type"] = "UnetLoaderGGUF"
                    n["inputs"] = {"unet_name": alt}
                    swaps.append("%s -> %s (GGUF file, %s)" % (v, alt, how2))
                    continue
            if hit:
                if hit != v:
                    swaps.append("%s -> %s (%s)" % (v, hit, how))
                n["inputs"][f] = hit
                continue
            fact = facts.get(v, {})
            if re.search(r"Lora", cls) and not required_lora(g, nid, v) and comfy_profile.remove_passthrough(g, nid, info):
                swaps.append("removed LoRA %s (not installed; optional)" % v)
                break
            missing.append({"name": v, "url": fact.get("url", ""), "directory": fact.get("directory") or LOADER_DIR.get(cls, ""),
                            "node": nid, "field": f, "class": cls})
    return g, swaps, missing


def main_model_arch(g, index):
    """Architecture of the graph's main model (header first, then name)."""
    for n in g.values():
        if re.search(r"UNETLoader|UnetLoaderGGUF|CheckpointLoader", n["class_type"]):
            for k, v in n["inputs"].items():
                if isinstance(v, str) and comfy_models.FILE_RE.search(v):
                    return comfy_models.arch_of(v, index.path(v))
    return ""


def _project(url):
    """The project a download address belongs to (its site and first two path parts: a Hugging Face repository);
    "" when there is none."""
    p = urllib.parse.urlparse(str(url or ""))
    parts = [x for x in p.path.split("/") if x]
    return ("%s/%s" % (p.netloc.lower(), "/".join(parts[:2]).lower())) if p.netloc and len(parts) >= 2 else ""


class Library:
    """The templates usable on this computer, converted and fitted, with what each one still needs."""

    def __init__(self, info, dirs=(), base_url=None, cache_dir=None, index=None, log=print):
        self.info, self.dirs, self.base_url, self.cache_dir, self.log = info, list(dirs), base_url, cache_dir, log
        self.index = index or comfy_models.Index(info)
        self.entries = []
        self._loaded = False

    def load(self, want_media=None, limit=None):
        """Convert every usable template once. want_media filters ('image'/'video')."""
        if not self._loaded:
            self._loaded = True
            idx = load_index(self.dirs, self.base_url, self.cache_dir)
            for t in idx:
                ui = load_template(t["name"], self.dirs, self.base_url, self.cache_dir)
                if not isinstance(ui, dict) or "nodes" not in ui:
                    continue
                try:
                    api, models, missing_cls = ui_to_api(ui, self.info)
                except Exception:
                    continue
                if not api:
                    continue
                raw = api
                try:
                    api = resolve_switches(api, self.info)
                except Exception:
                    pass
                for alt in switch_variants(raw, self.info):
                    # a template that offers two models behind a switch shows what the switched-off one makes too
                    if media_of(alt):
                        learn(alt, {}, media_of(alt))
                if any((self.info.get(n["class_type"]) or {}).get("api_node") for n in api.values()):
                    continue
                media = media_of(api)
                if not media:
                    continue
                learn(api, models, media)            # what its model makes holds even if it cannot run here as it is
                if broken_inputs(api, self.info):
                    continue
                fitted, swaps, missing = adapt(api, models, self.info, self.index)
                learn(fitted, {}, media)
                bad_classes = [c for c in missing_cls if c not in UI_ONLY]
                # the example's own sample picture/video is not on this computer: the user supplies that input
                loaders = {"node %s.%s:" % (nid, f) for nid, n in fitted.items()
                           if re.search(r"^Load(Image|Video|Audio)", n["class_type"]) for f in ("image", "video", "audio", "file")}
                errors = [e for e in comfy_builder.validate(fitted, self.info)
                          if (not missing or "is not a listed value" not in e)
                          and not ("is not a listed value" in e and any(e.startswith(l) for l in loaders))]
                self.entries.append({"name": t["name"], "title": t.get("title", ""), "description": t.get("description", ""),
                                     "tags": t.get("tags", []), "size": t.get("size", 0), "media": media, "errors": errors,
                                     "needs_input": needs_input_media(fitted), "graph": fitted, "swaps": swaps,
                                     "missing": missing, "missing_nodes": bad_classes})
                comfy_profile.add_template_prompts(t["name"], fitted)
                notes = note_texts(ui)
                if notes:
                    notes = ["(from ComfyUI's example \"%s\") %s" % (t.get("title") or t["name"], x) for x in notes]
                    urls = {m["name"]: m.get("url") or "" for ms in models.values() for m in ms}
                    was = {b.strip(): a.strip() for a, b in (re.match(r"(.+?) -> (.+?) \(", s).groups()
                                                             for s in swaps if re.match(r"(.+?) -> (.+?) \(", s))}
                    gone = [m.get("url") or "" for m in missing]
                    for n in fitted.values():
                        for v in n.get("inputs", {}).values():
                            if isinstance(v, str) and re.search(r"\.(safetensors|gguf|ckpt|sft|pt|pth)$", v, re.I):
                                # an example that needs files from another project than this file's own (a different
                                # text encoder or prompt rewriter around the same base model) prompts differently:
                                # its notes are not about prompting this file
                                own = _project(urls.get(was.get(v, v), ""))
                                if any(not own or _project(u) != own for u in gone):
                                    continue
                                key = os.path.basename(v.replace("\\", "/"))
                                NOTES.setdefault(key, [])
                                NOTES[key] += [x for x in notes if x not in NOTES[key]]
        out = [e for e in self.entries if not want_media or e["media"] == want_media]
        return out[:limit] if limit else out

    def ready(self, want_media=None, text_only=True):
        """Templates that run with what is installed now."""
        return [e for e in self.load(want_media) if not e["missing"] and not e["missing_nodes"] and not e["errors"]
                and not (text_only and e["needs_input"])]

    def needing_download(self, want_media=None, text_only=True):
        """Templates that only lack model files (not node packs), fewest missing first, then smallest download."""
        c = [e for e in self.load(want_media) if e["missing"] and not e["missing_nodes"] and not (text_only and e["needs_input"])
             and all(m.get("url") for m in e["missing"])]
        return sorted(c, key=lambda e: (len(e["missing"]), e.get("size") or 0))
