#!/usr/bin/env python3
"""
comfy_agent.py - a local LLM builds a ComfyUI workflow from nothing, the way a person would.

The model gets the same abilities a person has in the ComfyUI editor, one step at a time:
  search the installed nodes, read a node's inputs/outputs, list the model files that are really
  installed, look at (or open) workflows that already work, add a node, connect/set its inputs,
  delete a node, look at the graph, check it, and finish.
Nothing is hard-coded per model family or per feature (LoRAs, face detailers, upscalers, ControlNet,
custom node packs...): whatever is installed in ComfyUI shows up in the search and can be used.

Every step is checked against ComfyUI's own node definitions (/object_info), so the model gets an
exact error message instead of silently building a broken graph. Fully offline.
"""
import copy, math, difflib, json, os, random, re, time

import comfy_builder, comfy_civitai, comfy_facts, comfy_models, comfy_profile, comfy_recipes, comfy_templates


class AgentError(Exception):
    pass


VRAM_GB = None          # set by the judge loop from nvidia-smi; only used to tell the builder how big the GPU is


# ----------------------------- /object_info readers -------------------------
def spec_type(s):
    return "COMBO" if isinstance(s[0], list) else s[0]


def spec_extra(s):
    return s[1] if len(s) > 1 and isinstance(s[1], dict) else {}


def spec_options(s):
    if isinstance(s[0], list):
        return s[0]
    return spec_extra(s).get("options") if s[0] == "COMBO" else None


def is_group(s):
    """An input that is really a growing group of inputs (ComfyUI 'autogrow': values.a, values.b, ...)."""
    return isinstance(s[0], str) and "AUTOGROW" in s[0].upper()


def group_slots(s):
    """(names, spec of one slot) of an autogrow group: e.g. (['a','b',...], ['FLOAT,INT,BOOLEAN', {}])."""
    tpl = spec_extra(s).get("template") or {}
    names = [str(n) for n in tpl.get("names") or []]
    slot = None
    for sec in ("required", "optional"):
        for _f, sp in ((tpl.get("input") or {}).get(sec) or {}).items():
            slot = slot or sp
    return names, (slot or ["*", {}])


def sub_input(ins, f):
    """Spec for a dotted slot of a group input ('values.a'), or None."""
    head, _, name = f.partition(".")
    if not name or head not in ins or not is_group(ins[head][0]):
        return None
    names, slot = group_slots(ins[head][0])
    if (name not in names) if names else not re.fullmatch(r"[A-Za-z_]+\d*", name):
        return None
    return slot


def node_inputs(meta):
    """{field: (spec, required?)} in declaration order."""
    out = {}
    for sec, req in (("required", True), ("optional", False)):
        for f, s in ((meta.get("input") or {}).get(sec) or {}).items():
            out[f] = (s, req)
    return out


def _tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    return re.findall(r"[a-z0-9]+", text.lower())


def _pack(meta):
    mod = meta.get("python_module") or ""
    return mod.split(".", 1)[1].split(".")[0] if mod.startswith("custom_nodes.") else "core"


FILE_RE = re.compile(r"\.(safetensors|ckpt|pt|pth|gguf|bin|onnx|sft|pkl)$", re.I)
MODEL_NAME_FIELDS = re.compile(r"(ckpt_name|lora_name|vae_name|clip_name|control_net_name|model_name|unet_name|gguf_name|style_model_name)$")
GENERIC_WORDS = {"detail", "detailer", "detector", "detect", "node", "nodes", "model", "models", "loader", "image", "pass", "stage",
                 "using", "with", "the", "and", "for", "add", "make", "need", "from", "that", "this", "into", "your",
                 "inpaint", "segment", "control", "upscale", "sam", "bbox", "ultralytics", "yolo", "each", "auto",
                 "retry", "pipe", "hook", "afterdetailer", "foreach", "mask", "segs", "segm", "provider"}
CAPABILITY = re.compile(r"detail|detect|control|upscale|sam|inpaint|segment", re.I)


def _short(v, n=70):
    """v on one line, cut to n characters for the builder's model (its context is small); n=0: whole, for the log."""
    s = v if isinstance(v, str) else json.dumps(v)
    s = s.replace("\n", " ")
    return s if n <= 0 or len(s) <= n else s[:n] + "...(%d chars)" % len(v)


WHERE_BY_FOLDER = {
    "ultralytics": "Hugging Face: search for a detector (.pt) made to find what the stage has to find",
    "controlnet": "Hugging Face: search for a ControlNet made for this base model's architecture",
    "upscale_models": "https://openmodeldb.info/ (an upscaler .pth or .safetensors)",
    "sams": "a SAM checkpoint (.pth), from the SAM project page or Hugging Face",
    "loras": "a LoRA trained for the current base model (Civitai or Hugging Face). The filename must match the file you save.",
    "checkpoints": "a checkpoint .safetensors for this pipeline (Hugging Face or the model author's page)",
    "vae": "a VAE .safetensors that belongs with this base model",
    "text_encoders": "the text encoder this base model was trained with",
    "diffusion_models": "a diffusion / UNET file for this pipeline",
    "unet": "a UNET or GGUF file for this pipeline",
}


def one_line(text, n=180):
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = re.split(r"(?<=[.!?])\s", s)[0]
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "..."


def concrete_download(spec):
    """Fill filename, url, and folder_key, or return None if this is not a real missing file.
    A node name such as 'hand detailer pipe' is not a download."""
    spec = dict(spec)
    need = str(spec.get("need") or "")
    named = spec.get("filename") or ""
    if not named and FILE_RE.search(need):
        named = os.path.basename(need.replace("\\", "/"))
    words = set(re.findall(r"[a-z0-9]+", need.lower()))
    folder = spec.get("folder_key") or ""
    sub = spec.get("subfolder") or ""
    url = spec.get("url") or ""
    if not named or not FILE_RE.search(str(named)):
        # "some file for this folder" only helps when there is nothing of that kind yet; otherwise the builder
        # wanted something the installed files do not do, and an unnamed download would not do it either
        if folder in WHERE_BY_FOLDER and not (spec.get("installed_all") or spec.get("installed")):
            spec["filename"] = ""
            spec["url"] = WHERE_BY_FOLDER[folder]
            spec["file_kind"] = "a file that belongs in the %s folder (.safetensors, .pt, or .pth), made for the current base model" % folder
            spec["why"] = one_line(spec.get("why") or "a stage needs a file in this folder and none is installed")
            return spec
        return None
    if not folder:
        return None
    spec["filename"] = os.path.basename(named.replace("\\", "/"))
    spec["url"] = url or WHERE_BY_FOLDER.get(folder, "")
    spec["folder_key"] = folder
    spec["subfolder"] = sub
    spec["why"] = one_line(spec.get("why") or "a stage needs this file and it is not installed")
    installed_names = {comfy_models.base(x) for x in (spec.get("installed_all") or spec.get("installed") or [])}
    if comfy_models.base(spec["filename"]) in installed_names:
        return None
    if not spec["url"]:
        return None
    return spec


def human_mb(mb):
    return "about %.1f GB" % (mb / 1024.0) if mb >= 1024 else "about %d MB" % mb


def format_download_ask(spec, folder=""):
    """The question shown when a specific missing file can be named, linked, and placed."""
    filename = spec.get("filename") or ""
    kind = spec.get("file_kind") or ""
    save_as = os.path.join(folder, filename) if folder and filename else (folder or "")
    lines = ["", "=" * 64, "A model file is not installed. Download this file.",
             "File: %s" % (filename or kind or "(unknown)"),
             "What it is: %s" % one_line(spec.get("about") or "(not known)"),
             "Size: %s" % (human_mb(spec["size_mb"]) if spec.get("size_mb") else "(not known)"),
             "Get it from: %s" % (spec.get("url") or "(unknown)"),
             "Save it as: %s" % (save_as or "(unknown folder)"),
             "Why: %s" % one_line(spec.get("why") or "the builder needs this file")]
    installed = spec.get("installed") or []
    if installed:
        lines.append("Already installed of this kind: %s" % ", ".join(installed))
    lines += ["Type continue after that file is at that path, or type what to do instead.", "=" * 64]
    return "\n".join(lines)


def wait_for_user(run_dir, spec, folder="", isatty=None, input_fn=None, sleep=time.sleep, log=print):
    """Pause until the user says continue, or denies it and gives other instructions.
    A console reads the answer. Otherwise it waits for download_response.json
    ({"decision": "continue"} or {"decision": "deny", "instructions": "..."})."""
    os.makedirs(run_dir, exist_ok=True)
    req, resp = os.path.join(run_dir, "download_request.json"), os.path.join(run_dir, "download_response.json")
    if os.path.isfile(resp):
        os.remove(resp)
    payload = dict(spec, folder=folder)
    payload.pop("key", None)
    payload.pop("installed_all", None)
    with open(req, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    log(format_download_ask(spec, folder))
    try:
        import comfy_notify
        comfy_notify.engine_notify("Conjure needs a model", "%s is not installed - the run is waiting for you."
                                   % (spec.get("filename") or spec.get("file_kind") or "A model file"))
    except Exception:
        pass
    if isatty if isatty is not None else sys_isatty():
        read = input_fn or input
        try:
            while True:
                line = read("continue, or other instructions: ").strip()
                if not line:
                    continue
                if line.lower() in ("continue", "c", "yes", "y", "downloaded"):
                    return {"decision": "continue", "instructions": ""}
                return {"decision": "deny", "instructions": line}
        except EOFError:
            log("  no console attached - waiting for a response file instead")
    log("  WAITING for an answer in %s" % resp)
    log('  {"decision": "continue"}   or   {"decision": "deny", "instructions": "what to do instead"}')
    while not os.path.isfile(resp):
        sleep(1)
    try:
        with open(resp, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        data = {}
    try:
        os.remove(resp)
    except OSError:
        pass
    decision = str(data.get("decision", "")).lower()
    if decision in ("continue", "yes", "downloaded"):
        return {"decision": "continue", "instructions": ""}
    return {"decision": "deny", "instructions": str(data.get("instructions") or "Do not use that model. Continue without it.")}


def sys_isatty():
    import sys
    return bool(getattr(sys.stdin, "isatty", lambda: False)())


# ----------------------------- the node catalog -----------------------------


class Catalog:
    def __init__(self, info):
        self.info = info
        # cloud/API nodes need the internet and an account, deprecated ones are being removed: neither is offered.
        # ComfyUI marks its own API nodes; a node pack's cloud node shows itself by asking for a key or token
        cloud = {c for c, m in info.items() if m.get("api_node") or any(
            re.search(r"api_?key|auth|secret|password|access_?token|^token$", f, re.I) for f in node_inputs(m))}
        # helpers whose outputs only cloud nodes take (their input bundles) are of no use without them
        takers = {}
        for c, m in info.items():
            for _f, (sp, _r) in node_inputs(m).items():
                takers.setdefault(spec_type(sp), set()).add(c)
        for _ in range(3):                    # helpers of helpers (a file bundle fed to another bundle node)
            for c, m in info.items():
                outs = [str(t) for t in m.get("output") or []]
                if c not in cloud and outs and all(takers.get(t, set()) - {c} and takers[t] - {c} <= cloud
                                                   for t in outs):
                    cloud.add(c)
        self.nodes = {c: m for c, m in info.items() if c not in cloud and not m.get("deprecated")}
        self._index = {}
        for c, m in self.nodes.items():
            ins = node_inputs(m)
            self._index[c] = dict(
                name=set(_tokens(c)), display=set(_tokens(m.get("display_name"))),
                cat=set(_tokens(m.get("category"))), pack=set(_tokens(_pack(m))),
                desc=set(_tokens(m.get("description"))),
                types=set(_tokens(" ".join(str(spec_type(s)) for s, _ in ins.values()) + " " +
                                  " ".join(str(o) for o in m.get("output", []) if isinstance(o, str)))),
                flat=re.sub(r"[^a-z0-9]", "", c.lower()))
        # how many nodes use each word: a rare word ('dtype') says more about what is wanted than a common one ('model')
        self._df = {}
        for ix in self._index.values():
            for w in ix["name"] | ix["display"]:
                self._df[w] = self._df.get(w, 0) + 1
        self.groups = self._model_groups()

    # ---- search
    def search(self, query, limit=8):
        qt = _tokens(query)
        flat_q = re.sub(r"[^a-z0-9]", "", (query or "").lower())
        if not qt:
            return []
        scored = []
        n_all = max(len(self._index), 1)
        weight = {t: max(0.3, math.log(n_all / (1 + sum(v for w, v in self._df.items() if w == t or w.startswith(t)))))
                  for t in qt}
        for c, ix in self._index.items():
            sc = 0
            if flat_q and flat_q in ix["flat"]:
                sc += 8 + (6 if flat_q == ix["flat"] else 0)
            for t in qt:
                hit = ((6 if t in ix["name"] else 0) + (3 if any(w.startswith(t) for w in ix["name"]) else 0)
                       + (4 if t in ix["display"] else 0) + (2 if t in ix["cat"] else 0) + (2 if t in ix["pack"] else 0)
                       + (1 if t in ix["desc"] else 0) + (1 if t in ix["types"] else 0))
                sc += hit * weight[t]
            if sc:
                scored.append((-sc, len(c), c))
        scored.sort()
        return [c for _, _, c in scored[:limit]]

    def one_line(self, c):
        m = self.nodes[c]
        ins = ", ".join("%s:%s" % (f, spec_type(s)) for f, (s, r) in node_inputs(m).items()
                        if spec_type(s) not in ("COMBO", "INT", "FLOAT", "STRING", "BOOLEAN") and r)
        outs = ",".join(str(o) if isinstance(o, str) else "COMBO" for o in m.get("output", []))
        return "%s [%s | %s] takes(%s) -> %s" % (c, m.get("display_name") or c, _pack(m) + "/" + str(m.get("category", "")),
                                                  ins or "-", outs or "(output node)")

    def by_type(self, tname, makes, limit=12):
        tname = tname.strip().upper()
        hits = []
        for c, m in self.nodes.items():
            if makes:
                ok = any(o == tname for o in m.get("output", []) if isinstance(o, str))
            else:
                ok = any(spec_type(s) == tname for s, _ in node_inputs(m).values())
            if ok: hits.append(c)
        hits.sort(key=lambda c: (_pack(self.nodes[c]) != "core", len(c), c))
        return hits[:limit], len(hits)

    def describe(self, c):
        m = self.nodes.get(c)
        if not m:
            near = difflib.get_close_matches(c, list(self.nodes), 5, 0.5) or self.search(c, 5)
            return "No node called %r is installed. Similar: %s" % (c, ", ".join(near) or "none (use search_nodes)")
        lines = ["%s  (display: %s, pack: %s, category: %s)" % (c, m.get("display_name") or c, _pack(m), m.get("category"))]
        if m.get("description"): lines.append("what it does: " + _short(m["description"], 300))
        ins = node_inputs(m)
        for req in (True, False):
            part = []
            for f, (s, r) in ins.items():
                if r != req: continue
                t, ex, opts = spec_type(s), spec_extra(s), spec_options(s)
                if is_group(s):
                    names, slot = group_slots(s)
                    part.append("  %s: GROUP of inputs - set each slot by name: %s (each takes %s, a value or a LINK)" % (
                        f, ", ".join("%s.%s" % (f, n) for n in (names or ["a", "b"])[:4]) + (", ..." if len(names) > 4 else ""), spec_type(slot)))
                    continue
                if opts is not None:
                    shown = [str(o) for o in opts[:60]]
                    d = "one of [%s%s]" % (", ".join(shown), ", ...(%d total)" % len(opts) if len(opts) > len(shown) else "")
                    if "default" in ex: d += " default=%s" % ex["default"]
                    part.append("  %s: %s" % (f, d))
                elif t in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                    bits = [str(t)]
                    if "default" in ex: bits.append("default=%s" % _short(ex["default"], 40))
                    if "min" in ex or "max" in ex: bits.append("range %s..%s" % (ex.get("min", ""), ex.get("max", "")))
                    part.append("  %s: %s" % (f, " ".join(bits)))
                else:
                    part.append("  %s: %s  <- LINK from another node's output" % (f, t))
            if part:
                lines.append(("required inputs:" if req else "optional inputs:"))
                lines += part
        outs = m.get("output", [])
        names = m.get("output_name") or outs
        lines.append("outputs (slot number: name TYPE): " + (", ".join(
            "%d: %s %s" % (i, names[i] if i < len(names) else "", o if isinstance(o, str) else "COMBO")
            for i, o in enumerate(outs)) or "none - this is an output node (it saves/shows a result)"))
        return "\n".join(lines)

    # ---- installed model files
    def _model_groups(self):
        """One group per distinct file list, labelled by its most canonical loader node and field."""
        groups = {}
        for c, m in self.nodes.items():
            for f, (s, _) in node_inputs(m).items():
                opts = spec_options(s)
                if opts and all(isinstance(o, str) for o in opts) and any(FILE_RE.search(o) for o in opts):
                    key = tuple(o for o in opts if FILE_RE.search(o))
                    groups.setdefault(key, []).append((c, f))
        out = []
        for opts, pairs in groups.items():
            pairs.sort(key=lambda cf: (_pack(self.nodes[cf[0]]) != "core", "Loader" not in cf[0], not cf[1].endswith("_name"), " " in cf[1], len(cf[0]), cf[0]))
            out.append(dict(field=pairs[0][1], options=list(opts), classes=[c for c, _ in pairs],
                            label="%s.%s" % pairs[0]))
        out.sort(key=lambda g: (_pack(self.nodes[g["classes"][0]]) != "core", -len(g["options"]), g["label"]))
        return out

    def missing_models(self):
        """ComfyUI's own loaders whose model folder is empty: stages that need them cannot be built."""
        out = []
        for c, m in self.nodes.items():
            if _pack(m) != "core": continue
            for f, (sp, _) in node_inputs(m).items():
                o = spec_options(sp)
                if o is not None and not [x for x in o if isinstance(x, str) and FILE_RE.search(x)] and f.endswith("_name") and "Loader" in c:
                    out.append("%s (%s)" % (c, f))
        return out

    def models_overview(self, limit=24):
        lines = []
        for g in self.groups[:limit]:
            lines.append("- %s (%d files): %s" % (g["label"], len(g["options"]),
                         ", ".join(_short(o, 38) for o in g["options"][:3]) + (" ..." if len(g["options"]) > 3 else "")))
        if len(self.groups) > limit:
            lines.append("- (%d more file lists: use list_models)" % (len(self.groups) - limit))
        miss = self.missing_models()
        if miss:
            lines.append("NOT INSTALLED - NO MODEL FILES AT ALL, so stages needing them are IMPOSSIBLE (do not plan or build them): " + ", ".join(miss))
        return "\n".join(lines)

    def models(self, query, notes=None, per_group=40, fit=None):
        qt = _tokens(query)
        out = []
        for g in self.groups:
            head = " ".join(_tokens(g["label"] + " " + " ".join(g["classes"][:6]))) 
            file_hits = [o for o in g["options"] if qt and all(t in o.lower() for t in qt)]
            head_hit = bool(qt) and all(t in head for t in qt)
            if qt and not (file_hits or head_hit): continue
            show = file_hits if (file_hits and not head_hit) else g["options"]
            lines = ["%s - usable on %s - %d files%s:" % (
                g["label"], ", ".join(g["classes"][:4]) + ("..." if len(g["classes"]) > 4 else ""), len(g["options"]),
                " (%d match)" % len(file_hits) if file_hits and not head_hit else "")]
            hidden = 0
            shown = []
            for o in show:
                tag = (fit or (lambda x: ""))(o) if "lora" in g["label"].lower() else ""
                # a file for a different base model is not a choice: listing it makes a small model retry it for the whole step budget
                if "WRONG BASE" in tag:
                    hidden += 1
                    continue
                shown.append((o, tag))
            if not shown and hidden:
                out.append("%s: %d file(s) match, but none fit the current base model. Do not use them." % (g["label"], hidden))
                continue
            for o, tag in shown[:per_group]:
                note = (notes or {}).get(o)
                lines.append("   " + o + tag + ("   " + json.dumps(note, ensure_ascii=False)[:260] if note else ""))
            if len(shown) > per_group: lines.append("   ...(%d more; narrow the query)" % (len(shown) - per_group))
            if hidden: lines.append("   (%d other file(s) exist but do not fit this base model and are not listed)" % hidden)
            out.append("\n".join(lines))
        # a loader whose folder is empty has no file list at all, so say so instead of showing unrelated files
        empty = [m for m in self.missing_models()
                 if any(t in m.lower() for t in qt if t == "upscale" or (t not in GENERIC_WORDS and len(t) >= 4))]
        if not out and empty:
            up = any("Upscale" in m for m in empty)
            return ("NOT INSTALLED: no files for %s. If the request needs one, call request_download with an exact filename%s; "
                    "otherwise build without it%s." % (", ".join(empty), " (for example 4x-UltraSharp.pth for an upscaler)" if up else "",
                                                       " (add_hires_pass enlarges the image and needs no file)" if up else ""))
        if not out and len(qt) > 1:
            for t in qt:
                if t in GENERIC_WORDS or t in ("file", "files", "pth", "safetensors", "gguf", "ckpt", "bin"): continue
                r = self.models(t, notes, per_group, fit)
                if not r.startswith(("No installed", "NOT INSTALLED")): out.append(r)
        return "\n".join(out[:5]) or "No installed model files match %r. (Some stages need a model type that is not installed.)" % query


# ----------------------------- examples (workflows that already work) --------
def unrunnable(g, info):
    """Why a saved workflow cannot run here as it is, or "": a node type that is not installed, a file that is not
    installed (inside nested groups too), or a video / sound it starts from that the user did not give."""
    if any(re.search(r"^Load(Video|Audio)", str(n.get("class_type"))) for n in g.values()):
        return "it starts from a video or sound file"
    for e in comfy_builder.validate(g, info):
        if "is not installed" in e:
            return e
    missing = sorted({v for n in g.values() for f, v in (n.get("inputs") or {}).items()
                      if not file_installed(info, n.get("class_type"), f, v)})
    if missing:
        return "model file%s not installed: %s" % ("s" if len(missing) > 1 else "", ", ".join(missing[:3]))
    return ""


def swap_variants(g, info):
    """In one of your own saved workflows, a model file that is not installed under that name is swapped for the
    installed file in the same loader's list that is the same model apart from precision or one more word in its name
    (a variant you picked in the dropdown when you ran it, e.g. an abliterated copy), when exactly one file matches.
    LoRAs are never swapped (another LoRA is another add-on). Returns ["wanted -> used"]."""
    out = []
    for n in g.values():
        cls = str(n.get("class_type") or "")
        if re.search(r"(?i)lora", cls):
            continue
        for f, v in list((n.get("inputs") or {}).items()):
            if file_installed(info, cls, f, v):
                continue
            want = comfy_profile.family_tokens(v)
            ext = os.path.splitext(v)[1].lower()
            hits = []
            for o in comfy_builder.options_of(info, cls, f) or []:
                if not isinstance(o, str) or os.path.splitext(o)[1].lower() != ext:
                    continue
                have = comfy_profile.family_tokens(o)
                extra = [t for t in have if t not in want]
                if len(want) >= 3 and all(t in have for t in want) and len(extra) <= 1 \
                        and not any(re.fullmatch(r"\d+(\.\d+)?", t) for t in extra):
                    hits.append(o)
            if len(hits) == 1:
                n["inputs"][f] = hits[0]
                out.append("%s -> %s" % (v, hits[0]))
    return out


def file_installed(info, cls, field, v):
    """False when v is a model file the node lists its choices for and it is not one of them (not installed)."""
    if not (isinstance(v, str) and FILE_RE.search(v)):
        return True
    opts = comfy_builder.options_of(info, cls, field)
    return not opts or v in opts or v.replace("\\", "/") in [str(o).replace("\\", "/") for o in opts]


def load_examples(dirs, info, library=None, start_image=None):
    """{name: api-format graph}: the recipes Conjure learned from its own passing runs (comfy_recipes), your own saved
    workflows, and ComfyUI's example workflows that run with what is installed. With start_image (a picture in
    ComfyUI's input folder), the ones that start from a picture are included too, pointed at that picture."""
    ex, skipped = {}, []
    try:
        have = _installed(info)
        for name, g in comfy_recipes.examples().items():
            if takes_picture(g):
                if not start_image:
                    continue
                for n in g.values():
                    if re.search(r"^LoadImage", n["class_type"]) and isinstance(n["inputs"].get("image"), str):
                        n["inputs"]["image"] = start_image
            if all(comfy_models.FILE_RE.search(v) is None or v in have
                   for n in g.values() for v in (n.get("inputs") or {}).values() if isinstance(v, str)):
                ex[name] = g                       # only while every file it uses is still installed
    except Exception:
        pass
    index = library.index if library else None
    for d in dirs:
        if not d or not os.path.isdir(d): continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".json"): continue
            p = os.path.join(d, fn)
            try:
                if os.path.getsize(p) > 3_000_000: continue
                g = json.load(open(p, encoding="utf-8"))
            except Exception:
                continue
            if isinstance(g, dict) and "nodes" in g:            # saved from the editor (File -> Save): convert it
                try:
                    g, models, _miss = comfy_templates.ui_to_api(g, info)
                    if index is not None:
                        g, _swaps, missing = comfy_templates.adapt(g, models, info, index)
                        if missing:
                            continue
                except Exception:
                    continue
            if isinstance(g, dict) and g and "nodes" not in g and all(
                    isinstance(v, dict) and "class_type" in v and isinstance(v.get("inputs"), dict) for v in g.values()):
                swapped = swap_variants(g, info)
                why = unrunnable(g, info)
                if swapped and not why:
                    skipped.append("%s: uses %s (the file it names is not installed under that name)"
                                   % (os.path.splitext(fn)[0], "; ".join(swapped)))
                if why:
                    skipped.append("%s (%s)" % (os.path.splitext(fn)[0], why))
                    continue
                ex["yours: " + os.path.splitext(fn)[0]] = g
    if library is not None:
        try:
            for e in library.ready(text_only=not start_image):
                if e["media"] not in ("image", "video"):
                    continue
                g = e["graph"]
                if e["needs_input"]:
                    if any(re.search(r"^Load(Video|Audio)", n["class_type"]) for n in g.values()):
                        continue                         # needs a video or a sound the user did not give
                    g = copy.deepcopy(g)
                    for n in g.values():
                        if re.search(r"^LoadImage", n["class_type"]) and isinstance(n["inputs"].get("image"), str):
                            n["inputs"]["image"] = start_image
                ex.setdefault("template: " + e["name"], g)
        except Exception:
            pass
    load_examples.skipped = skipped                     # saved workflows left out, and why (the builder logs them)
    return ex


def _installed(info):
    """Every file name ComfyUI lists for any loader."""
    out = set()
    for meta in (info or {}).values():
        for group in ("required", "optional"):
            for spec in ((meta.get("input") or {}).get(group) or {}).values():
                if isinstance(spec, list) and spec and isinstance(spec[0], list):
                    out.update(x for x in spec[0] if isinstance(x, str))
    return out


def takes_picture(g):
    """The graph loads a picture and uses it (an image-to-video / image-to-image start)."""
    used = {str(v[0]) for n in g.values() for v in (n.get("inputs") or {}).values()
            if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int)}
    return any(re.search(r"^LoadImage", n.get("class_type", "")) and str(nid) in used for nid, n in g.items())




def edits_picture(g):
    """The graph takes the user's picture as a REFERENCE for an edit model (not only image-to-image)."""
    return takes_picture(g) and comfy_recipes.picture_guides(g)


SUPPORT_RE = re.compile(r"Lora|Upscale|Control|Detector|SAM|Segm|Provider|Style|IPAdapter|Patch|Embedding", re.I)


def companions_of(examples):
    """{base model file: {loader class: {files used with it}}} learned from workflows that are known to work."""
    out = {}
    for name, g in examples.items():
        mains = main_models(g)
        if not mains: continue
        for n in g.values():
            c = n["class_type"]
            if "Loader" not in c or SUPPORT_RE.search(c): continue
            for k, v in n["inputs"].items():
                if isinstance(v, str) and FILE_RE.search(v) and not (MODEL_FIELDS.match(k) and v in mains):
                    for m in mains:
                        d = out.setdefault(m, {}).setdefault(c, {}).setdefault(k, set())
                        d.add(v)
                        if k == "type" or True: pass
            for k, v in n["inputs"].items():
                if k == "type" and isinstance(v, str):
                    for m in mains:
                        out.setdefault(m, {}).setdefault(c, {}).setdefault("type", set()).add(v)
    return out


def first_pass_samplers(g, info):
    """Samplers that start from an empty latent at full denoise: the model's own sampling settings."""
    out = []
    for n in g.values():
        i = n["inputs"]
        if re.search("KSampler", n["class_type"]) and isinstance(i.get("cfg"), (int, float)):
            d = i.get("denoise", 1.0)
            src = i.get("latent_image")
            from_empty = is_link(src) and src[0] in g and re.search("Empty", g[src[0]]["class_type"])
            if from_empty and isinstance(d, (int, float)) and d >= 0.99: out.append(i)
        elif re.match(r"SamplerCustom", n["class_type"]):
            # split form: the settings live in the linked KSamplerSelect / scheduler / guider nodes
            flat = {k: v for k, v in i.items() if not is_link(v)}
            for port, fields in (("sampler", ("sampler_name",)), ("sigmas", ("scheduler", "steps", "denoise")),
                                 ("guider", ("cfg",))):
                src = i.get(port)
                if is_link(src) and src[0] in g:
                    for f in fields:
                        v = g[src[0]]["inputs"].get(f)
                        if v is not None and not is_link(v): flat[f] = v
            src = i.get("latent_image")
            refine = is_link(src) and src[0] in g and re.search("VAEEncode|Upscale|Sampler|LoadLatent", g[src[0]]["class_type"])
            d = flat.get("denoise", 1.0)
            if not refine and isinstance(d, (int, float)) and d >= 0.99: out.append(flat)
    return out


def model_patches(g, info):
    """Classes that sit on the MODEL wire between the loader and the sampler (e.g. ModelSampling*, not LoRAs)."""
    out = set()
    for n in g.values():
        c = n["class_type"]
        meta = info.get(c) or {}
        if "MODEL" in (meta.get("output") or []) and is_link(n["inputs"].get("model")) and not re.search("Lora|LoRA", c) and "Loader" not in c:
            out.add(c)
    return out


def learn_recipes(examples, info):
    """{base model file: {"cfg": set, "steps": set, "sampler_name": set, "scheduler": set, "patches": set}} from working workflows."""
    out = {}
    for g in examples.values():
        mains = main_models(g)
        sams = first_pass_samplers(g, info)
        if not mains or not sams: continue
        patches = model_patches(g, info)
        for m in mains:
            r = out.setdefault(m, {"cfg": set(), "steps": set(), "sampler_name": set(), "scheduler": set(), "patches": None, "n": 0})
            r["n"] += 1
            # only patches EVERY working example uses are required (your own workflows override my generated ones)
            r["patches"] = set(patches) if r["patches"] is None else r["patches"] & patches
            for i in sams:
                for k in ("cfg", "steps", "sampler_name", "scheduler"):
                    if k in i and not is_link(i[k]): r[k].add(i[k])
    return out


def graph_media(g):
    """'video' or 'image' (or '') from what the graph saves."""
    return comfy_templates.media_of(g)


def _value(g, v, depth=0):
    """A number input's value, following links to primitive nodes and switches; None if it is computed."""
    if isinstance(v, bool): return None
    if isinstance(v, (int, float)): return v
    if isinstance(v, str):
        try: return float(v)
        except ValueError: return None
    if not (isinstance(v, list) and len(v) == 2 and v[0] in g) or depth > 5: return None
    n = g[v[0]]
    ins = n.get("inputs", {})
    if "Switch" in n["class_type"] and "switch" in ins:
        s = ins["switch"]
        s = g[s[0]]["inputs"].get("value") if isinstance(s, list) and s and s[0] in g else s
        on = str(s).lower() in ("true", "1")
        return _value(g, ins.get("on_true" if on else "on_false"), depth + 1)
    for k in ("value", "int", "float", "number"):
        if k in ins: return _value(g, ins[k], depth + 1)
    return None


def cost_parts(g):
    """(total sampling steps, pixels per frame, frames) as far as the graph's own numbers say (0 where unreadable)."""
    steps = [x for n in g.values() for x in [_value(g, n["inputs"].get("steps"))] if x]
    mp = [x * 1e6 for n in g.values() for x in [_value(g, n["inputs"].get("megapixels"))] if x]
    wh = [w * h for n in g.values() for w, h in [(_value(g, n["inputs"].get("width")), _value(g, n["inputs"].get("height")))] if w and h]
    frames = [x for n in g.values() for k in ("length", "num_frames", "video_length", "frames")
              for x in [_value(g, n["inputs"].get(k))] if x]
    return sum(steps), max(mp + wh or [0]), max(frames or [0])


def fast_setup(g):
    """What in the graph allows few sampling steps: speed LoRA files and the on/off switches for them."""
    out = set()
    for nid, n in g.items():
        title = str((n.get("_meta") or {}).get("title", ""))
        for k, v in n.get("inputs", {}).items():
            if isinstance(v, str) and "lora" in k.lower() and comfy_facts.is_speed_lora(v, ask=False):
                out.add(("lora", v))
    return out


def compute_cost(g):
    """Rough generation cost of a graph: sampling steps x pixels per frame x frames (0 if not readable).
    A part that is unreadable in either graph must not count, so compare with cost_ratio, not by dividing these."""
    s, p, f = cost_parts(g)
    return s * p * (f or 1) if s and p else 0


def cost_ratio(old, new):
    """(how many times more expensive new is than old, 'what changed') using only the parts both graphs state."""
    a, b = cost_parts(old), cost_parts(new)
    ratio, why = 1.0, []
    for name, x, y in zip(("sampling steps", "pixels per frame", "frames"), a, b):
        if x and y and x != y:
            ratio *= y / x
            why.append("%s %s -> %s" % (name, "%g" % x if name != "pixels per frame" else "%.2f MP" % (x / 1e6),
                                         "%g" % y if name != "pixels per frame" else "%.2f MP" % (y / 1e6)))
    return ratio, ", ".join(why)


def example_summary(name, g):
    skip = re.compile(r"Primitive|Note|Reroute|Preview|Seed")
    classes = []
    for v in g.values():
        c = v["class_type"]
        if c not in classes and not skip.search(c): classes.append(c)
    files = [str(x) for v in g.values() for k, x in v["inputs"].items()
             if isinstance(x, str) and FILE_RE.search(x)]
    media = graph_media(g)
    return "%s%s - %d nodes: %s | files: %s" % (name, " [makes %s]" % media.upper() if media else "", len(g), ", ".join(classes[:14]) + (" ..." if len(classes) > 14 else ""),
                                              ", ".join(dict.fromkeys(_short(f, 45) for f in files[:6])) or "none")


# ----------------------------- graph operations -----------------------------
def is_link(v):
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)


FIND_TYPES = {"MASK", "BOUNDING_BOX", "BBOX", "SEGS", "BBOX_DETECTOR", "SEGM_DETECTOR"}
AREA_INPUTS = {"MASK", "SEGS", "BBOX_DETECTOR", "SEGM_DETECTOR", "BOUNDING_BOX", "BBOX"}
SAMPLING_INPUTS = {"MODEL", "BASIC_PIPE", "DETAILER_PIPE"}


def _file_options(meta):
    files = []
    for f, (sp, _req) in node_inputs(meta).items():
        opts = spec_options(sp) if isinstance(sp, list) and sp else None
        if opts and any(isinstance(o, str) and FILE_RE.search(o) for o in opts):
            files += [o for o in opts if isinstance(o, str) and FILE_RE.search(o)]
    return files


def area_tools(info, most=16):
    """What is installed to fix one area of a picture, found only from each node's input and output types (no node
    is known by name): (finders, redrawers), each a list of "Class (inputs -> outputs)" lines.
    A finder locates an area of a picture (it takes a picture, or makes a detector, and puts out a mask, boxes or
    regions); those that take a text description come first. A redrawer takes a picture, an area and a model and
    puts out a picture."""
    finders, redrawers = [], []
    for cls, meta in (info or {}).items():
        if not isinstance(meta, dict) or meta.get("deprecated") or str(meta.get("python_module", "")).startswith("comfy_api_nodes"):
            continue
        outs = {str(o) for o in meta.get("output") or []}
        ins = node_inputs(meta)
        req_types = {spec_type(sp) for sp, req in ins.values() if req and isinstance(sp, list) and sp}
        all_types = {spec_type(sp) for sp, _ in ins.values() if isinstance(sp, list) and sp}
        files = _file_options(meta)
        needs_file = any(isinstance(sp, list) and sp and spec_options(sp) is not None and req and not spec_options(sp)
                         for sp, req in ins.values())
        if needs_file:
            continue                                  # its model list is empty: nothing installed for it
        sig = "%s (takes %s -> gives %s)%s" % (cls, ", ".join(sorted(t for t in all_types if t != "COMBO")) or "settings",
                                               ", ".join(sorted(outs)) or "nothing",
                                               ("; files: " + ", ".join(files[:4])) if files else "")
        # a description in words: a free-text input named like one, or text conditioning
        text = "CONDITIONING" in all_types or any(
            isinstance(sp, list) and sp and spec_type(sp) == "STRING" and re.search(r"text|query|prompt|label|class|caption|word", f, re.I)
            for f, (sp, _r) in ins.items())
        if (outs & FIND_TYPES and not (all_types & {"MASK", "SEGS"})
                and ("IMAGE" in req_types or outs & {"BBOX_DETECTOR", "SEGM_DETECTOR"})):
            finders.append((not text, "comfy_extras" not in str(meta.get("python_module")), sig + (" [takes a text description]" if text else "")))
        if "IMAGE" in outs and "IMAGE" in req_types and req_types & AREA_INPUTS and all_types & SAMPLING_INPUTS:
            redrawers.append(("comfy_extras" not in str(meta.get("python_module")), sig))
    return [x[-1] for x in sorted(finders)[:most]], [x[-1] for x in sorted(redrawers)[:most]]


def area_fix_note(info, what):
    """Instructions for the builder to redraw the one area of the picture that is still wrong, with whatever finder
    and redrawer nodes are installed. "" when nothing installed can find an area or redraw it."""
    finders, redrawers = area_tools(info)
    if not finders or not redrawers:
        return ""
    return ("STILL WRONG IN THE PICTURE: %s\n"
            "If this is about one area of the picture (a part of the subject, an object, a region), add a stage AFTER the "
            "picture is decoded that (1) FINDS that area with one of the installed area finders below - one that takes a "
            "text description is best, given a few words naming the area (for example the body parts or objects "
            "involved) - and (2) REDRAWS only that area with one of the installed area redrawers below, using the same "
            "model and a prompt that describes how that area should look. Give the redrawer the SAME sampler, scheduler, "
            "cfg and steps as the graph's own sampler (a redrawer's defaults suit other models), and a denoise of about "
            "0.4-0.6. The redrawn picture must go to the save node. "
            "Read node_info for each node you use. Keep everything else. If the problem is not about one area, or no "
            "finder below can locate it, call finish without changing anything.\n"
            "AREA FINDERS:\n- %s\nAREA REDRAWERS:\n- %s" % (what, "\n- ".join(finders), "\n- ".join(redrawers)))


def match_sampling(wf):
    """Give every stage that redraws the decoded picture (an area redrawer) the sampler, scheduler, cfg and steps
    of the graph's first sampler - the one that starts from an empty latent - since node defaults suit other models.
    Only literal values are changed. Returns the node ids changed."""
    def literal(n, k):
        v = n.get("inputs", {}).get(k)
        return v is not None and not isinstance(v, list)
    keys = ("sampler_name", "scheduler", "cfg", "steps")
    samplers = [k for k, n in wf.items() if all(literal(n, x) for x in keys)]
    first = next((k for k in samplers if isinstance(wf[k]["inputs"].get("latent_image"), list)
                  and "Empty" in str(wf.get(wf[k]["inputs"]["latent_image"][0], {}).get("class_type", ""))), None)
    if not first:
        return []
    changed = []
    for k in samplers:
        n = wf[k]["inputs"]
        if k == first or "latent_image" in n or not any(isinstance(v, list) and "image" in x.lower() for x, v in n.items()):
            continue                                 # a latent stage (two-stage models may differ on purpose)
        if any(n.get(x) != wf[first]["inputs"][x] for x in keys):
            for x in keys:
                n[x] = wf[first]["inputs"][x]
            changed.append(k)
    return changed


def attach_hires(wf, info, scale=None, denoise=0.5, max_pixels=2_400_000):
    """Hires pass with no extra model: the first sampler's latent is enlarged (LatentUpscaleBy) and re-sampled by a
    second KSampler with the same settings at partial denoise, before decoding. Returns (new_graph, note, new_ids)
    or (None, reason, [])."""
    if "LatentUpscaleBy" not in info or "KSampler" not in info:
        return None, "LatentUpscaleBy or KSampler is not installed", []
    g = copy.deepcopy(wf)
    firsts = [nid for nid, n in g.items() if n.get("class_type") == "KSampler"
              and any(n["inputs"] is i for i in first_pass_samplers(g, info))]
    if not firsts:
        return None, "no plain KSampler that starts from an empty latent (a hires pass is only added to that kind of graph)", []
    if any(n.get("class_type") in ("LatentUpscaleBy", "LatentUpscale") for n in g.values()):
        return None, "the graph already has a latent upscale stage", []
    src = firsts[0]
    s = g[src]["inputs"]
    lat = g.get(s["latent_image"][0], {}).get("inputs", {})
    w, h = lat.get("width"), lat.get("height")
    pixels = w * h if isinstance(w, int) and isinstance(h, int) else 1024 * 1024
    if scale is None:
        scale = 2.0
    fit = (max_pixels / float(pixels)) ** 0.5           # the final image must stay within what the GPU checks allow
    if fit < 1.2:
        return None, "the base image is already %.1f megapixels: lower its width/height first, then add the hires pass" % (pixels / 1e6), []
    scale = max(1.2, min(float(scale), 2.0, fit))
    meta = (info["LatentUpscaleBy"].get("input") or {}).get("required") or {}
    methods = meta.get("upscale_method", [[]])[0] or ["nearest-exact"]
    method = "bislerp" if "bislerp" in methods else methods[0]
    users = [(o, k) for o, n in g.items() for k, v in n["inputs"].items() if is_link(v) and v[0] == src and v[1] == 0]
    if not users:
        return None, "nothing uses the sampler's output", []
    ids = [int(x) for x in g if str(x).isdigit()]
    up, k2 = str(max(ids + [0]) + 1), str(max(ids + [0]) + 2)
    g[up] = {"class_type": "LatentUpscaleBy", "inputs": {"samples": [src, 0], "upscale_method": method, "scale_by": round(scale, 2)}}
    g[k2] = {"class_type": "KSampler", "inputs": dict(copy.deepcopy(s), latent_image=[up, 0], denoise=denoise)}
    for o, k in users:
        g[o]["inputs"][k] = [k2, 0]
    return g, ("added a hires pass: node %s enlarges the latent %.2fx (%s), node %s re-samples it at denoise %.2f with "
               "the same model, prompt and settings as node %s" % (up, scale, method, k2, denoise, src)), [up, k2]


class Graph:
    def __init__(self, nodes=None):
        self.nodes = nodes if nodes is not None else {}

    def new_id(self):
        ids = [int(i) for i in self.nodes if re.fullmatch(r"\d+", i)]
        return str(max(ids, default=0) + 1)

    def depends_on(self, nid, target, seen=None):
        """True if node nid (directly or not) takes input from target."""
        seen = seen if seen is not None else set()
        if nid in seen or nid not in self.nodes: return False
        seen.add(nid)
        for v in self.nodes[nid]["inputs"].values():
            if is_link(v) and (v[0] == target or self.depends_on(v[0], target, seen)): return True
        return False

    def _ends(self, nid, depth=0):
        """The inputs a node's output finally sets, looking through switches and primitives ("8.steps (BasicScheduler)")."""
        out = []
        for cid, c in self.nodes.items():
            for f, v in c["inputs"].items():
                if is_link(v) and v[0] == nid:
                    if re.search(r"Primitive|Switch", c["class_type"]) and depth < 4:
                        out += [e + " (when %s.%s is chosen)" % (cid, f) if "Switch" in c["class_type"] and f.startswith("on_") else e
                                for e in self._ends(cid, depth + 1)]
                    else:
                        out.append("%s.%s (%s)" % (cid, f, c["class_type"]))
        return out

    def text(self, cat, limit=6500):
        if not self.nodes: return "(empty - no nodes yet)"
        lines = []
        for nid, n in self.nodes.items():
            parts, missing = [], []
            meta = cat.info.get(n["class_type"]) or {}
            for f, v in n["inputs"].items():
                parts.append("%s<-%s.%s" % (f, v[0], v[1]) if is_link(v) else "%s=%s" % (f, _short(v, 60)))
            for f, (s, req) in node_inputs(meta).items():
                if req and f not in n["inputs"] and not any(k.startswith(f + ".") for k in n["inputs"]):
                    missing.append(f)
            title = str((n.get("_meta") or {}).get("title", ""))
            name = n["class_type"] + (" \"%s\"" % title if title and title != n["class_type"] else "")
            feeds = ""
            if re.search(r"Primitive|Switch", n["class_type"]):      # say what a bare number really sets (steps, length...)
                ends = self._ends(nid)
                if ends: feeds = "   -> sets " + ", ".join(ends[:4])
            lines.append("%s %s: %s%s%s" % (nid, name, ", ".join(parts), feeds,
                                           ("   !MISSING: " + ", ".join(missing)) if missing else ""))
        t = "\n".join(lines)
        return t if len(t) <= limit else t[:limit] + "\n...(graph text cut; %d nodes)" % len(self.nodes)


def coerce(spec, raw):
    """Turn the model's text into a value that fits the input, or raise ValueError saying what is allowed."""
    t, ex, opts = spec_type(spec), spec_extra(spec), spec_options(spec)
    raw = "" if raw is None else str(raw)
    if opts is not None:
        norm = lambda x: x.replace("/", "\\").strip().lower()
        for o in opts:
            if o == raw: return o
        for o in opts:
            if isinstance(o, str) and norm(o) == norm(raw): return o
        same_name = [o for o in opts if isinstance(o, str) and FILE_RE.search(o) and comfy_models.base(o) == comfy_models.base(raw)]
        if len(same_name) == 1:
            return same_name[0]                         # the file sits in a subfolder: use its full installed name
        near = [o for o in opts if isinstance(o, str) and raw.strip().lower() and raw.strip().lower() in o.lower()]
        near = near or difflib.get_close_matches(raw, [o for o in opts if isinstance(o, str)], 6, 0.4)
        raise ValueError("%r is not an installed/allowed value. %s" % (
            raw, ("Closest: " + "; ".join(near[:6])) if near else "Allowed: " + "; ".join(map(str, opts[:25]))))
    if t in ("INT", "FLOAT"):
        try: num = float(raw.strip())
        except ValueError: raise ValueError("%r is not a number" % raw)
        if t == "INT": num = int(round(num))
        if "min" in ex and num < ex["min"]: raise ValueError("%s is below the minimum %s" % (raw, ex["min"]))
        if "max" in ex and num > ex["max"]: raise ValueError("%s is above the maximum %s" % (raw, ex["max"]))
        return num
    if t == "BOOLEAN":
        if raw.strip().lower() in ("true", "1", "yes", "on"): return True
        if raw.strip().lower() in ("false", "0", "no", "off"): return False
        raise ValueError("%r is not true/false" % raw)
    if t == "STRING":
        tip = str(ex.get("tooltip") or "")
        if raw.strip() and re.search(r"\bJSON\b", tip):
            # the node's own description says this text is read as JSON: plain words would fail when it runs
            try:
                json.loads(raw)
            except ValueError:
                raise ValueError("%r is not JSON, and this input is read as JSON (%s). Leave it empty, or give "
                                 "JSON in that form" % (_short(raw, 60), _short(tip, 160)))
        return raw
    raise ValueError("this input is a %s: it needs a LINK from another node (set link_node and link_slot), not a value" % t)


def default_for(spec, field):
    t, ex, opts = spec_type(spec), spec_extra(spec), spec_options(spec)
    if opts is not None: return ex.get("default", opts[0]) if opts else None
    if re.fullmatch(r"(noise_)?seed", field): return random.randint(0, 2**31 - 1)
    if t in ("INT", "FLOAT"): return ex.get("default", ex.get("min", 0))
    if t == "BOOLEAN": return ex.get("default", False)
    if t == "STRING": return ex.get("default", "")
    return None


MODEL_FIELDS = re.compile(r"^(ckpt|unet|gguf|model|checkpoint)(_name)?\d*$")


# a node that makes the picture: a sampler, or what a custom sampler takes (a guider), or a video wrapper's sampler
GENERATES = re.compile(r"sampler|guider|ksampler|denoise", re.I)
MODEL_EDGE = re.compile(r"^(model|unet|diffusion_model|transformer)(_?\d+|_(high|low)(_noise)?)?$", re.I)


def main_models(g):
    """Base model files the graph loads (not LoRAs/detectors): files whose loader leads to a node that makes the picture.
    A segmenter, motion tracker or detector loaded by a general loader (a checkpoint loader, say) feeds no sampler, so it
    is left out. A graph with no node recognisable as a sampler keeps every loaded model file."""
    found = []
    for nid, n in g.items():
        if "Loader" in n["class_type"] and not re.search(r"Lora|Upscale|Control|Detector|SAM|Vae|VAE|Clip|CLIP", n["class_type"]):
            for k, v in n["inputs"].items():
                if MODEL_FIELDS.match(k) and isinstance(v, str): found.append((nid, v))
    users = {}                  # only along the model itself: a mask or motion data reaching the sampler does not count
    for nid, n in g.items():
        for k, v in (n.get("inputs") or {}).items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and MODEL_EDGE.match(k):
                users.setdefault(v[0], []).append(nid)

    def feeds_sampler(start):
        seen, todo = set(), [start]
        while todo:
            x = todo.pop()
            for u in users.get(x, []):
                if u in seen:
                    continue
                seen.add(u)
                if GENERATES.search(str(g[u].get("class_type"))):
                    return True
                todo.append(u)
        return False

    if any(GENERATES.search(str(n.get("class_type"))) for n in g.values()):
        kept = [v for nid, v in found if feeds_sampler(nid)]
        if kept:
            found = [(None, v) for v in kept]
    return list(dict.fromkeys(v for _, v in found))


# ----------------------------- the agent -------------------------------------
ACTIONS = ["search_nodes", "node_info", "nodes_making", "nodes_taking", "list_models", "list_examples",
           "peek_example", "load_example", "add_node", "insert_node", "set_inputs", "delete_node", "show_graph",
           "check_graph", "request_download", "add_hires_pass", "finish"]

# every string and list has a bound: an unbounded field lets a model repeat itself until the answer is cut off
ENTRY = {"type": "object", "properties": {
    "field": {"type": "string", "maxLength": 80}, "value": {"type": "string", "maxLength": 2000},
    "link_node": {"type": "string", "maxLength": 12}, "link_slot": {"type": "integer"}},
    "required": ["field", "value", "link_node", "link_slot"]}
STEP_SCHEMA = {"type": "object", "properties": {
    "thought": {"type": "string", "maxLength": 600}, "action": {"type": "string", "enum": ACTIONS},
    "query": {"type": "string", "maxLength": 200}, "class_type": {"type": "string", "maxLength": 120},
    "node_id": {"type": "string", "maxLength": 12},
    "entries": {"type": "array", "items": ENTRY, "maxItems": 24}},
    "required": ["thought", "action", "query", "class_type", "node_id", "entries"]}

PLAN_SCHEMA = {"type": "object", "properties": {
    "requirements": {"type": "array", "items": {"type": "string"}},
    "base_model": {"type": "string", "enum": ["__BASES__"]}, "extra_stages": {"type": "array", "items": {"type": "string"}},
    "negative_prompt_needed": {"type": "boolean"}},
    "required": ["requirements", "base_model", "extra_stages", "negative_prompt_needed"]}
REVIEW_SCHEMA = {"type": "object", "properties": {
    "all_met": {"type": "boolean"}, "missing": {"type": "array", "items": {"type": "string"}}},
    "required": ["all_met", "missing"]}

PLAN_TEXT = """Before building a ComfyUI workflow, plan it.
USER REQUEST: {goal}
THE RESULT MUST BE: {media}
{extra}
INSTALLED MODEL FILES (overview):
{models}
EXAMPLES that already work:
{examples}
Return JSON:
requirements: every separate thing the request needs from the PIPELINE (not just the subject): e.g. a specific look, a face-detail pass because it asks for a sharp face, an upscale/hires pass because it asks for fine detail or high resolution, a LoRA for a character/style, ControlNet for a pose. One short string each.
base_model: the installed base model file best suited to the request (copy an exact file name from the lists above). It must be able to make the kind of result required above (an image model cannot make a video). Match its strengths to the request: for example a request with specific words/lettering in the image needs a model that is good at text rendering
extra_stages: the extra pipeline stages needed beyond the basic text-to-image chain (empty list if none). Do not add a stage the request does not need (no ControlNet unless the request gives a pose/reference image). Prefer stages that work with what is installed (a high-resolution request can use a second sampling pass on an upscaled latent, which needs no extra model). A stage that needs a model type listed under NOT INSTALLED is only allowed when the request cannot be met without it (for example it names that kind of model); then end that stage with "(needs download)" and the builder will ask the user for the file
negative_prompt_needed: true if the chosen model family uses a negative prompt"""

REVIEW_TEXT = """You are checking a finished ComfyUI workflow against the request.
USER REQUEST: {goal}
PLANNED REQUIREMENTS: {reqs}
THE GRAPH (node id, node type, inputs; 'name<-N.s' means linked to output slot s of node N):
{graph}
For EACH requirement decide if the graph really does it (a node for it exists AND is wired into the path that produces the saved image). A requirement about the picture's subject is met if the prompt text mentions it. A requirement about sound (speech, music, noises) is met if the graph produces audio (an audio decode node feeding the saved video) and the prompt text describes that sound: video models that make sound need no separate audio node.
{origin}{declined}Return JSON: all_met (true only if every requirement is met), missing (what is not done, as short instructions for the builder; [] if all met)."""

SYSTEM = """You are an expert ComfyUI user. You build a ComfyUI workflow one step at a time by using the tools below, exactly like a person working in the editor who knows every node and model installed on this computer. You make a workflow that produces what the USER REQUEST asks for, using only what is installed.

HOW COMFYUI GRAPHS WORK
- A graph is a set of nodes. Each node has a class_type (like KSampler) and inputs. An input is either a literal value (number, text, or a file name from a list) or a LINK to another node's output, written as link_node (node id) + link_slot (output slot number).
- Types must match: a MODEL output only fits a MODEL input, IMAGE to IMAGE, and so on. node_info shows every input's type and every output's slot number.
- ComfyUI only runs nodes that lead to an output node, so the graph must end in a node that SAVES the result to disk (e.g. SaveImage).
- A normal image graph: load the model (and any separate text encoder/VAE) -> text-encode the positive and negative prompts -> empty latent at the wanted size -> sampler -> decode -> save. A VIDEO graph uses a video model and its own nodes (its latent has a frame count / length), and ends in a video save node (SaveVideo, VHS_VideoCombine, SaveAnimatedWEBP...). Never answer a video request with an image graph. Extra stages (LoRAs, upscaling, face/hand detail passes, ControlNet, and so on) are added by inserting nodes and re-linking.
- Different model families need DIFFERENT matching parts (loader node, text encoder, VAE, sampler settings). A model file must be used with the parts that belong to it. Never combine one model's CLIP/VAE with another model's weights.
- Workflows that already work are listed under EXAMPLES. The best first step is almost always: pick the base model for the request, load_example the example for that model, then change the prompt text and add or change stages (LoRA, face detail, upscale, ControlNet...) by searching for the nodes you need. Building from nothing is allowed but riskier.
- A stage you add must be fully used: its output has to feed something that leads to the saved image, and every stage that works on latents/images needs the right kind of input (e.g. an upscaled latent must go through a second sampler before decoding).

TOOLS (put the tool name in "action"; unused fields stay empty: "" or [])
- search_nodes: query = words about what you need ("face detail", "upscale", "lora", "controlnet"). Finds installed node classes, including custom node packs.
- node_info: class_type = exact class name. READ THIS before using any node you have not used yet.
- nodes_making / nodes_taking: query = a type name such as IMAGE, MASK, LATENT, MODEL, CONDITIONING; nodes that produce / accept that type.
- list_models: query = words (e.g. "lora", "vae", "upscale", "detector"). Lists model files that are REALLY installed, with notes if known. Never invent a file name.
- request_download: query = the exact missing filename (for example hand_yolov8s.pt), not a node name. Call this only when list_models has no file for that job. It asks the user to download that file into a specific folder. They may say continue after downloading, or tell you to do something else. Follow that answer. Do not add the node until then.
- list_examples: query = words; lists working workflows. peek_example / load_example: query = the example's name (load replaces the whole current graph).
- add_node: class_type + entries. Each entry sets one input: {field, value} for a literal, or {field, link_node, link_slot} for a link. Inputs you leave out get the editor's defaults (first list item, default number). Link inputs you leave out are auto-connected when exactly one compatible output exists; when several exist the result lists them and you set the right one with set_inputs.
- insert_node: class_type + node_id (+ query = output slot number, default 0). Splices a new node into the wire leaving node_id: the new node takes node_id's output, and everything that used that output now uses the new node's output. THIS is how you add a stage in the middle of a pipeline (a LoRA after the model loader, an upscaler or face detailer before the save node, a ControlNet on the conditioning). Then fill in the new node's other inputs with set_inputs.
- add_hires_pass: (query = scale, optional, default 2). For high resolution / fine detail / "upscale" when no upscale model is installed or the user declined one: enlarges the first sampler's latent and re-samples it with a second sampler before decoding, all wired for you. Needs no model file.
- set_inputs: node_id + entries. Change inputs or re-link existing nodes.
- delete_node: node_id.
- show_graph / check_graph: look at the graph / check it for errors. finish: only after check_graph says OK.
RULES
- Entry value is always text, even for numbers ("25") and booleans ("true"). For a link, value is "" and link_slot is the output's slot number. For a literal, link_node is "" and link_slot is 0.
- The positive prompt text must be written into a text-encode node that feeds the sampler's positive input, in the prompt style the chosen model needs. If the model uses a negative prompt, give it its own text node. Put LoRA trigger words in the prompt.
- Use only installed node classes and model files. If you need a model file that is not installed, call request_download instead of inventing a filename or skipping the stage silently. The GPU has {vram}: keep the image under about 1.3 megapixels, batch size 1, no more than a couple of heavy extra stages.
- Think briefly (thought: one or two short sentences), take ONE action per step, and finish when the graph is complete and check_graph is OK."""


class Agent:
    def __init__(self, info, goal, ask, guides, lora_notes=None, example_dirs=(), compat=None,
                 start_graph=None, problem="", avoid_models=(), notes="", max_steps=60, log=print,
                 problem_title="THE GRAPH BELOW FAILED when ComfyUI tried to run it. Fix it. ComfyUI said:",
                 profiles=None, model_dirs=(), lora_dirs=(), research=None, history_dirs=(), template_dirs=(),
                 on_download=None, media=None, library=None, start_image=None, community=None, research_wiring=None,
                 speed_hint=None, may_switch=False, makes_of=None, unfit_of=None, edits_of=None):
        self.info, self.goal, self.ask, self.guides = info, goal, ask, guides
        # the starting graph was rejected by ComfyUI: the builder may replace it with another working example
        self.may_switch = may_switch
        self.makes_of = makes_of      # base model file -> one line on what its pictures look like ("" = unknown)
        self.unfit_of = unfit_of      # (request, [models]) -> {model: why it cannot make what the request asks}
        self.edits_of = edits_of      # base model file -> True when it is made to edit a given picture
        self.cat = Catalog(info)
        self.notes = lora_notes or {}
        self.media = media                  # "video" / "image" / None (anything)
        self.library = library              # comfy_templates.Library: ComfyUI's example workflows fitted to this computer
        self.index = library.index if library else comfy_models.Index(info)
        self.example_dirs = list(example_dirs)
        self.community = community          # base model file -> its Civitai prompts (comfy_civitai.lookup), or None
        self.speed_hint = speed_hint  # base model file -> how fast an output should be made, and its installed speed LoRA
        self.research_wiring = research_wiring  # base model file -> how it is wired, read online (stored in recipes.json)
        self.start_image = start_image      # name of the user's first-frame picture in ComfyUI's input folder, or None
        self.examples = load_examples(example_dirs, info, library, start_image)
        for why in getattr(load_examples, "skipped", [])[:8]:
            log("  [agent] %s your saved workflow %s" % ("using" if ": uses " in why else "left out", _short(why, 0)))
        self.compat = compat or (lambda g: [])
        self.avoid = [a for a in avoid_models if a]
        self.extra = notes
        self.example_prompt = ""            # the loaded example's own prompt: the format to copy
        self.problem, self.problem_title = problem, problem_title
        self.max_steps, self.log = max_steps, log
        self.g = Graph(copy.deepcopy(start_graph) if start_graph else {})
        self.baseline_errors = set(comfy_builder.validate(self.g.nodes, info)) if start_graph else set()
        self.start_nodes = copy.deepcopy(self.g.nodes) if start_graph else None   # cost baseline
        self._start = bool(start_graph)
        self.history, self.done, self.final_thought = [], False, ""
        self.plan, self.reviews, self.reqs, self.stages, self.ok_checks = "", 0, [], [], 0
        self.comp = companions_of(self.examples)
        self.recipes = learn_recipes(self.examples, info)
        self.profiles, self.model_dirs, self.lora_dirs = profiles, list(model_dirs), list(lora_dirs)
        self.research, self.history_dirs, self.template_dirs = research, list(history_dirs), list(template_dirs)
        self.on_download = on_download
        self.profile = None
        self._lock_next = False
        self.pending = []           # auto-fixes not yet reported to the builder
        self.refused_loras = set()  # file names already refused for this base model (do not insert them again)
        self.denied = {}            # missing-model asks the user already answered with other instructions
        self.upgrade_asked = False  # offered a different model after every installed one was tried
        self.intent, self.intent_step, self.step, self.last_thought = "", 0, 0, ""
        self.lost = {}              # (node, input): its node's type - an input a deleted node fed, left without a link
        self.added = set()          # nodes the builder itself created (auto-fixes only ever touch these, never your own graph)
        self.added_at = {}          # node id -> step it was added (a fresh node gets a few steps to be wired up)
        self.added_edit, self.edits = {}, 0   # node id -> graph changes made before it was added; graph changes so far
        self.locked = set()         # loader nodes of the chosen base model: the planner chose it, the builder must not swap it
        self.snapshot = None        # last graph that passed every check
        if self._start:             # repairing/improving: keep the base model and its matching parts
            self.locked = {nid for nid, n in self.g.nodes.items() if "Loader" in n["class_type"] and not SUPPORT_RE.search(n["class_type"])
                           and (MODEL_FIELDS.match(next(iter(n["inputs"]), "")) or n["class_type"] in ("CheckpointLoaderSimple",))
                           and self.has_files(n)}
        self.stale = set()          # text copied from an example that must be rewritten for this request
        self.overview = self.cat.models_overview()

    # ---- checks
    def problems(self, final=True):
        if self.g.nodes: self.autofix(final)
        errs = [e for e in comfy_builder.validate(self.g.nodes, self.info) if e not in self.baseline_errors]
        probs = list(errs)
        if not self.g.nodes:
            return ["the graph is empty"]
        outs = [nid for nid, n in self.g.nodes.items()
                if (self.info.get(n["class_type"]) or {}).get("output_node")
                and re.search(r"save|combine|export", n["class_type"], re.I) and not re.search("preview", n["class_type"], re.I)]
        if not outs:
            probs.append("no node that SAVES the result to disk (an output node such as SaveImage must exist)")
        else:
            reach, stack = set(), list(outs)
            while stack:
                x = stack.pop()
                if x in reach or x not in self.g.nodes: continue
                reach.add(x)
                stack += [v[0] for v in self.g.nodes[x]["inputs"].values() if is_link(v)]
            if not any(self.g.nodes[x]["class_type"] for x in reach if re.search(r"Sampler|Guider|KSampler", self.g.nodes[x]["class_type"])):
                probs.append("the saved output is not produced by a sampler")
        for nid, n in self.g.nodes.items():
            w, h = n["inputs"].get("width"), n["inputs"].get("height")
            if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w * h > 2_400_000 and not isinstance(w, bool):
                probs.append("node %s sets a %dx%d size (%.1f megapixels): too large for the GPU. Keep every size under about 2 megapixels" % (nid, w, h, w * h / 1e6))
            if (re.search("Empty", n["class_type"]) and self.media != "video" and isinstance(w, (int, float)) and isinstance(h, (int, float))
                    and not isinstance(w, bool) and w * h < 400_000):
                # image models draw badly far below their native size; shrinking the base to allow a bigger upscale ruins the picture
                probs.append("node %s makes the first image only %dx%d: image models need about 1 megapixel (e.g. 1024x1024 or 832x1216) "
                             "to draw well. Set it back near 1 megapixel; a smaller final upscale is fine" % (nid, w, h))
            sb = n["inputs"].get("scale_by")
            if isinstance(sb, (int, float)) and sb > 2.01:
                probs.append("node %s scales by %s: more than 2x can run out of VRAM; use 2.0 or less. A request for 4x cannot be met "
                             "this way without an upscale model; the largest allowed scale is the right answer" % (nid, sb))
        probs += self.duplicate_problems()
        probs += self.fit_problems()
        probs += self.profile_problems()
        probs += self.own_parts_problems()
        probs += self.companion_problems()
        probs += self.recipe_problems()
        probs += self.stale_text()
        probs += self.sanity()
        probs += self.compat(self.g.nodes)
        made = graph_media(self.g.nodes)
        if self.media == "video" and made != "video":
            probs.append("the request asks for a VIDEO but this graph saves %s. Use a video model and end in a video save node "
                         "(start from an example marked [makes VIDEO])" % ("an image" if made == "image" else "no video"))
        elif self.media == "image" and made == "video":
            probs.append("the request asks for an IMAGE but this graph saves a video. Use an image graph (an example marked [makes IMAGE])")
        used = main_models(self.g.nodes)
        bad = [m for m in used if m in self.avoid]
        if bad and [b for b in self.media_bases() if b not in self.avoid]:   # only when there is another model to switch to
            probs.append("base model %s was already tried and scored badly - build with a different base model" % ", ".join(bad))
        return probs

    def pass_through(self, nid):
        """{output slot: the link into this node of the same type}, for the outputs that hand on what one input takes
        (a LoRA loader's MODEL and CLIP); an output with no such input, or with two, is left out."""
        n = self.g.nodes.get(nid) or {}
        meta = self.info.get(n.get("class_type")) or {}
        types = {f: str(spec_type(sp)) for f, (sp, _r) in node_inputs(meta).items()}
        out = {}
        for slot, t in enumerate(meta.get("output") or []):
            src = [v for f, v in (n.get("inputs") or {}).items() if is_link(v) and types.get(f) == str(t)]
            if len(src) == 1:
                out[slot] = src[0]
        return out

    def sanity(self):
        """Generic 'valid but nonsense' checks. No model-family knowledge: only how the graph is wired."""
        g, probs = self.g.nodes, []
        # inputs a deleted node fed that are still empty: a switch's inputs are optional, so ComfyUI's own check passes
        # a switch left with nothing to pass on, and the run fails
        empty = sorted((o, k) for (o, k), c in self.lost.items()
                       if o in g and g[o].get("class_type") == c and not is_link(g[o]["inputs"].get(k)))
        if empty:
            probs.append("these inputs lost their link when a node was deleted and are still empty: %s. Connect each to "
                         "the node that should feed it" % ", ".join("%s.%s" % u for u in empty))
        # a stage the builder added that hands on what it takes (a LoRA loader) while nothing takes its main output:
        # the stage is skipped (a LoRA whose MODEL goes nowhere changes nothing in the picture)
        for nid in sorted(self.added & set(g)):
            for slot, src in self.pass_through(nid).items():
                if slot == 0 and not any(is_link(v) and v[0] == nid and v[1] == slot for n in g.values() for v in n["inputs"].values()):
                    t = (self.info.get(g[nid]["class_type"]) or {}).get("output", [])[slot]
                    probs.append("node %s (%s) takes the %s from node %s but nothing uses the %s it gives, so it changes "
                                 "nothing there: connect what node %s's %s fed to node %s instead" % (
                                     nid, g[nid]["class_type"], t, src[0], t, src[0], t, nid))
        outs = [nid for nid, n in g.items() if (self.info.get(n["class_type"]) or {}).get("output_node")
                and not re.search("preview", n["class_type"], re.I)]
        reach, stack = set(), list(outs)
        while stack:
            x = stack.pop()
            if x in reach or x not in g: continue
            reach.add(x)
            stack += [v[0] for v in g[x]["inputs"].values() if is_link(v)]
        # only the builder's own leftovers matter: ComfyUI never runs a node that does not lead to an output, so unused
        # nodes of the starting workflow (spare primitives, notes) are harmless and chasing them wastes the step budget
        dead = [nid for nid in g if nid not in reach and nid in self.added]
        # a big fixed volume boost: quiet generated audio has loud moments too, so +20 dB or more mostly clips them, and
        # it cannot add a sound that is not there (that needs a different prompt or seed)
        for nid, n in g.items():
            for k, v in n["inputs"].items():
                if nid in self.added and re.search(r"volume|gain", k, re.I) and re.search(r"Audio", n["class_type"]) \
                        and isinstance(v, (int, float)) and v > 18 and "dB" in json.dumps(self.info.get(n["class_type"]) or {}):
                    probs.append("node %s (%s): %s=%s dB is far too much (+6 dB doubles the level) and will clip. Keep it at 12 or less, "
                                 "or use NormalizeAudioLoudness (lufs about -16) to bring quiet audio up evenly. Volume cannot create a "
                                 "missing sound: the prompt has to ask for it." % (nid, n["class_type"], k, v))
        if dead:
            probs.append("node(s) %s do nothing: nothing connected to the saved result uses them. Connect them or delete_node them" % ", ".join(dead))
        # a video graph made many times slower than the working graph it started from (resolution x steps x length)
        if self.start_nodes and graph_media(g) == "video" and not re.search(r"\b\d+(\.\d+)?\s*(s|sec|secs|seconds?)\b", self.goal, re.I):
            # a shorter clip is not a fix: the length stays as the working graph had it unless the user gave one
            def lengths(nodes):
                out = {}
                for nid, n in nodes.items():
                    title = str((n.get("_meta") or {}).get("title", ""))
                    for k, v in n["inputs"].items():
                        if (k in ("length", "num_frames", "video_length", "frames") or
                                (k == "value" and re.search(r"duration|seconds|length", title, re.I))) and \
                                isinstance(v, (int, float)) and not isinstance(v, bool):
                            out[(nid, k)] = v
                return out
            before, after = lengths(self.start_nodes), lengths(g)
            for key, v in before.items():
                if key in after and after[key] < 0.8 * v:
                    probs.append("node %s.%s was %s and is now %s: that makes the clip shorter than the working graph's, "
                                 "which the user did not ask for. Set it back to %s" % (key[0], key[1], v, after[key], v))
        # far fewer sampling steps than the working graph, with no speed LoRA (lightning/turbo/LCM) switched on to allow it
        if self.start_nodes:
            s0, s1 = cost_parts(self.start_nodes)[0], cost_parts(g)[0]
            if s0 and s1 and s1 < 0.6 * s0 and fast_setup(g) == fast_setup(self.start_nodes):
                probs.append("the sampling steps went from %g to %g: the base model needs about %g for a clean result, and fewer "
                             "steps give a blurry, unfinished picture. Set the steps back to %g (only a lightning/turbo LoRA "
                             "allows few steps)" % (s0, s1, s0, s0))
            p0, p1 = cost_parts(self.start_nodes)[1], cost_parts(g)[1]
            oom = re.search(r"out of memory|exceed allowed memory|allocat\w+ .*memory|\bOOM\b", self.problem or "", re.I)
            if p0 and p1 and p1 < 0.7 * p0 and not oom:     # after an out-of-memory error a smaller picture IS the fix
                probs.append("the picture size went from %.2f MP to %.2f MP: the working graph you started from ran at %.2f MP, "
                             "so there is no need to go smaller, and a smaller picture is blurrier. Set it back to %.2f MP"
                             % (p0 / 1e6, p1 / 1e6, p0 / 1e6, p0 / 1e6))
        if self.start_nodes and graph_media(g) == "video":
            ratio, why = cost_ratio(self.start_nodes, g)
            if ratio > 2:
                probs.append("these settings make each clip about %.1fx slower to generate than the working graph you started from "
                             "(%s). A missing or small detail is fixed in the prompt (closer framing, describe it more), not by "
                             "multiplying the compute. Keep steps and resolution within 1.5x of the starting values unless the "
                             "user asked for a higher resolution." % (ratio, why))
        # a loader that supplies CLIP/VAE (or text) to the result while its MODEL goes unused, next to another model loader that does the sampling
        def used(nid, slot):
            return any(is_link(v) and v[0] == nid and v[1] == slot for m in g.values() for v in m["inputs"].values())
        loaders = [nid for nid in reach if "MODEL" in (self.info.get(g[nid]["class_type"]) or {}).get("output", [])
                   and not [v for v in g[nid]["inputs"].values() if is_link(v)] and "Loader" in g[nid]["class_type"]]
        for nid in loaders:
            outs_ = (self.info.get(g[nid]["class_type"]) or {}).get("output", [])
            for slot, t in enumerate(outs_):
                if t in ("CLIP", "VAE") and used(nid, slot) and not used(nid, outs_.index("MODEL")):
                    probs.append("node %s (%s) supplies its %s to the graph but its MODEL output is unused, while a different model does the sampling. "
                                 "A model must be used with ITS OWN text encoder/VAE: take the %s from the loader whose MODEL feeds the sampler "
                                 "(or from the separate CLIP/VAE loader that model's example uses)" % (nid, g[nid]["class_type"], t, t))
                    break
        # a partial-denoise sampler fed (through resizes) straight from an empty latent only refines noise: the result is mush
        for nid, n in g.items():
            d = n["inputs"].get("denoise")
            if nid not in reach or not re.search("KSampler", n["class_type"]) or not isinstance(d, (int, float)) or d >= 0.95:
                continue
            src, hops = n["inputs"].get("latent_image"), 0
            while is_link(src) and src[0] in g and hops < 8:
                c = g[src[0]]["class_type"]
                if re.search("Sampler|VAEEncode|LoadLatent", c): break
                if re.search("Empty", c):
                    probs.append("node %s samples at denoise %s from an EMPTY latent (node %s) that no sampler has drawn on yet, so it only "
                                 "refines noise. A hires pass is: first sampler at denoise 1.0 on the empty latent -> LatentUpscaleBy -> "
                                 "second sampler at about 0.5 (add_hires_pass builds exactly this)" % (nid, d, src[0]))
                    break
                src = g[src[0]]["inputs"].get("samples") or g[src[0]]["inputs"].get("latent") or g[src[0]]["inputs"].get("latent_image")
                hops += 1
        # upscaled latents decoded with no further sampling come out soft
        for nid, n in g.items():
            if nid in reach and n["class_type"] in ("VAEDecode", "VAEDecodeTiled"):
                src = n["inputs"].get("samples")
                hops = 0
                while is_link(src) and src[0] in g and hops < 6:
                    c = g[src[0]]["class_type"]
                    if re.search("Sampler", c): break
                    if re.search("LatentUpscale|Upscale.*Latent", c):
                        probs.append("node %s decodes an upscaled latent that was never re-sampled, which looks blurry. Feed the upscaled latent into a "
                                     "second sampler (denoise about 0.4-0.55) before decoding, or upscale the IMAGE with a model instead" % nid)
                        break
                    nxt = [v for v in g[src[0]]["inputs"].values() if is_link(v) and ((self.info.get(g[v[0]]["class_type"]) or {}).get("output") or [""])[min(v[1], len((self.info.get(g[v[0]]["class_type"]) or {}).get("output") or [""]) - 1)] == "LATENT"] if src[0] in g else []
                    src = nxt[0] if nxt else None
                    hops += 1
        # compounding size: a latent/image made at W x H and then scaled up
        base = max([n["inputs"]["width"] * n["inputs"]["height"] for n in g.values()
                    if isinstance(n["inputs"].get("width"), (int, float)) and isinstance(n["inputs"].get("height"), (int, float))
                    and re.search("Empty|Latent", n["class_type"]) and "Upscale" not in n["class_type"]] or [0])
        factor = 1.0
        for nid, n in g.items():
            if nid in reach and isinstance(n["inputs"].get("scale_by"), (int, float)): factor *= n["inputs"]["scale_by"] ** 2
        if base and base * factor > 2_600_000:
            probs.append("the final image would be about %.1f megapixels (%.1f MP base x scale-ups): too large for the GPU. "
                         "Lower the scale factor (not the base size) so the final image stays under about 2.5 megapixels" % (base * factor / 1e6, base / 1e6))
        # samplers sharing one model should share its settings; a refine pass with a wildly different cfg is a copy/paste slip
        by_model = {}
        for nid, n in g.items():
            if nid in reach and n["class_type"] in ("KSampler", "KSamplerAdvanced") and is_link(n["inputs"].get("model")):
                by_model.setdefault(tuple(n["inputs"]["model"]), []).append(nid)
        for key, ids in by_model.items():
            if len(ids) > 1:
                cfgs = {i: g[i]["inputs"].get("cfg") for i in ids if isinstance(g[i]["inputs"].get("cfg"), (int, float))}
                if cfgs and max(cfgs.values()) - min(cfgs.values()) > 1.5:
                    probs.append("samplers %s use the same model but very different cfg (%s). A refine pass uses the same cfg, sampler and scheduler as "
                                 "the first pass (only steps and denoise change): copy them from the first sampler" % (
                                     ", ".join(ids), ", ".join("%s=%s" % kv for kv in cfgs.items())))
                fixed = [i for i in ids if g[i]["inputs"].get("seed", g[i]["inputs"].get("noise_seed")) in (12345, 1234567890, 0, 1, 42)]
        saves = [nid for nid in outs if re.search(r"save|combine|export", g[nid]["class_type"], re.I)]
        if len(saves) > 1:
            probs.append("nodes %s all save an image. Keep ONE save node for the final result and delete_node the others" % ", ".join(saves))
        # identical stages stacked on the same input
        seen = {}
        for nid, n in g.items():
            key = (n["class_type"], json.dumps([v for v in n["inputs"].values() if is_link(v)]))
            if re.search("Upscale|Detailer", n["class_type"]) and key in seen:
                probs.append("nodes %s and %s are the same stage on the same input; keep one" % (seen[key], nid))
            seen[key] = nid
        return probs

    def companion_problems(self):
        """A base model used in a working example must keep the same text encoder / VAE / loader type as in that example."""
        probs = []
        mains = main_models(self.g.nodes)
        for m in mains:
            known = self.comp.get(m)
            if not known: continue
            for nid, n in self.g.nodes.items():
                c = n["class_type"]
                if "Loader" not in c or SUPPORT_RE.search(c) or c not in known: continue
                for k, v in n["inputs"].items():
                    if k in known[c] and isinstance(v, str) and v not in known[c][k]:
                        probs.append("node %s.%s = %r does not belong with the base model %s. Working workflows with this model use %s=%s" % (
                            nid, k, _short(v, 50), _short(m, 40), k, " or ".join(sorted(known[c][k]))))
        return probs

    def recipe_problems(self):
        """The base model's first sampler should use the settings (and model patches) that work in known-good workflows."""
        probs = []
        mains = main_models(self.g.nodes)
        for m in mains:
            rec = self.recipes.get(m)
            if not rec: continue
            for i in first_pass_samplers(self.g.nodes, self.info):
                cfg, steps = i.get("cfg"), i.get("steps")
                if rec["cfg"] and isinstance(cfg, (int, float)) and not any(abs(cfg - c) <= max(0.6, 0.35 * abs(c)) for c in rec["cfg"]):
                    probs.append("the main sampler uses cfg=%s but working workflows with %s use cfg=%s. Set cfg to %s" % (
                        cfg, _short(m, 40), "/".join(str(c) for c in sorted(rec["cfg"])), sorted(rec["cfg"])[0]))
                if rec["steps"] and isinstance(steps, (int, float)) and not (min(rec["steps"]) * 0.6 <= steps <= max(rec["steps"]) * 1.6):
                    probs.append("the main sampler uses steps=%s but working workflows with %s use steps=%s. Set steps near %s" % (
                        steps, _short(m, 40), "/".join(str(c) for c in sorted(rec["steps"])), sorted(rec["steps"])[0]))
                for k in ("sampler_name", "scheduler"):
                    if rec[k] and i.get(k) is not None and i.get(k) not in rec[k]:   # a graph without that setting (e.g. manual sigmas) is not a mismatch
                        probs.append("the main sampler uses %s=%s but working workflows with %s use %s=%s" % (
                            k, i.get(k), _short(m, 40), k, " or ".join(sorted(rec[k]))))
            have = model_patches(self.g.nodes, self.info)
            gone = [c for c in (rec["patches"] or ()) if c not in have]
            if gone:
                probs.append("working workflows with %s pass the model through %s before sampling; this graph does not. Add it (insert_node after the model loader, "
                             "peek_example shows its settings)" % (_short(m, 40), ", ".join(gone)))
        return probs

    def own_parts_problems(self):
        """Checkpoint loaders supply MODEL+CLIP+VAE that belong together. Replacing CLIP/VAE with separate loaders is only right
        when a known-good workflow for that model does it."""
        probs, g = [], self.g.nodes
        for nid, n in g.items():
            outs = (self.info.get(n["class_type"]) or {}).get("output", [])
            if "Loader" not in n["class_type"] or not ("MODEL" in outs and "CLIP" in outs and "VAE" in outs): continue
            base = next((v for k, v in n["inputs"].items() if MODEL_FIELDS.match(k) and isinstance(v, str)), None)
            if not base: continue
            def used(slot): return any(is_link(v) and v[0] == nid and v[1] == slot for m in g.values() for v in m["inputs"].values())
            known = self.comp.get(base, {})
            if not used(outs.index("MODEL")): continue      # this checkpoint is not the model doing the sampling
            if not self.has_own_parts(base): continue        # diffusion weights only: separate CLIP/VAE loaders are required
            for t, cls in (("CLIP", "CLIPLoader"), ("VAE", "VAELoader")):
                slot = outs.index(t)
                alien = [i for i, m in g.items() if (m["class_type"] in (cls, "DualCLIPLoader") if cls == "CLIPLoader" else m["class_type"] == cls)
                         and any(is_link(v) and v[0] == i for o in g.values() for v in o["inputs"].values())]
                if alien and cls not in known:
                    probs.append("node %s (%s) already provides this model's own %s (output slot %d), but the graph uses a separate %s (node %s) instead. "
                                 "A checkpoint's own %s is the only one that works with it. Link the %s consumers to node %s slot %d and delete_node the extra loader" % (
                                     nid, n["class_type"], t, slot, cls, alien[0], t, t, nid, slot))
        return probs

    def autofix(self, final=True):
        """Apply fixes that have exactly one correct answer, so a small model never has to find them. Returns notes."""
        g, notes = self.g.nodes, []
        # 0. a group input (values) set as one input next to its named slots (values.a): the bare key is meaningless
        for nid, n in g.items():
            ins = node_inputs(self.info.get(n["class_type"]) or {})
            for f in [f for f in n["inputs"] if f in ins and is_group(ins[f][0])]:
                if any(k.startswith(f + ".") for k in n["inputs"]):
                    del n["inputs"][f]
                    notes.append("node %s: removed stray input %r (its slots %s.a, ... are what is used)" % (nid, f, f))
        # 1. a checkpoint's own CLIP/VAE: consumers of a stray separate loader go back to the checkpoint's output
        for nid, n in list(g.items()):
            outs = (self.info.get(n["class_type"]) or {}).get("output", [])
            if nid not in g or "Loader" not in n["class_type"] or not ("MODEL" in outs and "CLIP" in outs and "VAE" in outs): continue
            base = next((v for k, v in n["inputs"].items() if MODEL_FIELDS.match(k) and isinstance(v, str)), None)
            if not base or not any(is_link(v) and v[0] == nid and v[1] == outs.index("MODEL") for m in g.values() for v in m["inputs"].values()):
                continue
            known = self.comp.get(base, {})
            if not self.has_own_parts(base): continue
            for t, cls in (("CLIP", "CLIPLoader"), ("VAE", "VAELoader")):
                if cls in known: continue
                slot = outs.index(t)
                for aid, a in list(g.items()):
                    if aid == nid or aid not in g or aid not in self.added: continue
                    if not (a["class_type"] in (cls, "DualCLIPLoader") if cls == "CLIPLoader" else a["class_type"] == cls): continue
                    users = [(o, k) for o, m in g.items() for k, v in m["inputs"].items() if is_link(v) and v[0] == aid]
                    if not users: continue
                    for o, k in users: g[o]["inputs"][k] = [nid, slot]
                    del g[aid]
                    notes.append("%s of %s used a separate %s (node %s): relinked %d input(s) to the checkpoint's own %s and removed it" % (
                        base, "the graph", cls, aid, len(users), t))
        # 2. a LoRA that duplicates another on the same chain, or was made for a different base model
        for keep, drop in comfy_profile.find_duplicates(g):
            victim = drop if drop in self.added else keep if keep in self.added else None
            if victim and victim in g and comfy_profile.remove_passthrough(g, victim, self.info):
                notes.append("removed duplicate LoRA node %s" % victim)
        for nid, n in list(g.items()):
            if nid not in g or nid not in self.added or "Lora" not in n["class_type"] or not is_link(n["inputs"].get("model")): continue
            lname, base = n["inputs"].get("lora_name"), comfy_profile.base_of(g, nid)
            if lname and base and comfy_profile.lora_fit(comfy_profile.find_file(base, self.model_dirs), comfy_profile.find_file(lname, self.lora_dirs))[0] == "no":
                if comfy_profile.remove_passthrough(g, nid, self.info):
                    notes.append("removed LoRA %s: made for a different base model than %s" % (_short(lname, 40), _short(base, 36)))
        # 3. nodes nothing uses
        outs_ = [nid for nid, n in g.items() if (self.info.get(n["class_type"]) or {}).get("output_node") and not re.search("preview", n["class_type"], re.I)]
        if outs_:
            reach, stack = set(), list(outs_)
            while stack:
                x = stack.pop()
                if x in reach or x not in g: continue
                reach.add(x); stack += [v[0] for v in g[x]["inputs"].values() if is_link(v)]
            # a node added recently may still be waiting for its links (looking things up does not count, only
            # changes to the graph): keep it until check_graph/finish
            for nid in [i for i in g if i not in reach and i in self.added and i not in self.locked
                        and (final or self.edits - self.added_edit.get(i, -99) > 4)]:
                del g[nid]; notes.append("removed unused node %s" % nid)
        for n_ in notes: self.log("  [agent] auto-fix: " + n_)
        self.pending += notes
        return notes

    def is_edit_model(self, base):
        """True when what is known about this model file says it edits a given picture from an instruction."""
        try:
            return bool(self.edits_of and self.edits_of(base))
        except Exception:
            return False

    def has_own_parts(self, ckpt):
        """False when the checkpoint file's header shows it holds no text encoder or VAE (only diffusion weights)."""
        facts = comfy_models.inspect(self.index.path(ckpt, ("checkpoints",)))
        if facts.get("has_clip") is not None:
            return bool(facts.get("has_clip") or facts.get("has_vae"))
        # header unreadable: assume it does (a checkpoint loader that gets no text encoder or VAE says so when run)
        return True

    def load_profile(self):
        """Prompting profile of the base model the graph uses (mined from your own workflows, notes and past images)."""
        if not self.profiles: return None
        mains = main_models(self.g.nodes)
        if not mains: return None
        self.profile = self.profiles.get(mains[0], self.examples, self.ask, self.model_dirs, self.log, self.research, self.history_dirs, self.template_dirs,
                                         self.community)
        return self.profile

    def profile_problems(self):
        prof = self.profile or {}
        probs = []
        pos, neg = comfy_profile.prompt_nodes(self.g.nodes)
        for nodes, req, where in ((pos, prof.get("positive_required"), "positive"), (neg, prof.get("negative_required"), "negative")):
            for nid, f in nodes:
                lack = comfy_profile.missing_terms(str(self.g.nodes[nid]["inputs"][f]), req or [])
                if lack:
                    probs.append("the %s prompt (node %s, %s) lacks terms this model always needs: %s. Add them%s" % (
                        where, nid, f, ", ".join(lack), " at the start" if where == "positive" else ""))
        return probs

    def duplicate_problems(self):
        probs = ["node %s duplicates node %s (same %s file applied twice on the same model chain). Delete one with delete_node" % (
            drop, keep, self.g.nodes[keep]["class_type"]) for keep, drop in comfy_profile.find_duplicates(self.g.nodes)]
        seen = {}
        for nid, n in self.g.nodes.items():
            f = tuple(sorted((k, v) for k, v in n["inputs"].items() if isinstance(v, str) and FILE_RE.search(v)))
            if f and "Lora" in n["class_type"]:
                # the same LoRA on two DIFFERENT base models (e.g. high/low-noise pairs) is legitimate
                # (the same LoRA on two separate loader nodes of the same file is a deliberate two-pass pipeline: judged per loader)
                root = n["inputs"].get("model")
                while is_link(root) and root[0] in self.g.nodes and "Lora" in self.g.nodes[root[0]]["class_type"]:
                    root = self.g.nodes[root[0]]["inputs"].get("model")
                seen.setdefault((f, root[0] if is_link(root) else None), []).append(nid)
        for (f, _b), ids in seen.items():
            if len(ids) > 1 and not any(i in " ".join(probs) for i in ids[1:]):
                probs.append("the LoRA %s is loaded %d times on the same model (nodes %s). A LoRA is never useful twice: keep one and delete_node the rest" % (
                    f[0][1], len(ids), ", ".join(ids)))
        return probs

    def fit_problems(self):
        """LoRAs made for a different base model than the one they are attached to (read from the files' tensor shapes)."""
        probs = []
        for nid, n in self.g.nodes.items():
            if "Lora" not in n["class_type"] or not is_link(n["inputs"].get("model")): continue
            lname = n["inputs"].get("lora_name")
            base = comfy_profile.base_of(self.g.nodes, nid)
            if not (lname and base): continue
            verdict, why = comfy_profile.lora_fit(comfy_profile.find_file(base, self.model_dirs), comfy_profile.find_file(lname, self.lora_dirs))
            if verdict == "no":
                probs.append("LoRA %s (node %s) does not fit the base model %s: %s. Remove it (delete_node) or pick a LoRA made for this base model" % (
                    _short(lname, 45), nid, _short(base, 40), why))
        return probs

    def stale_text(self):
        out = []
        for nid, n in self.g.nodes.items():
            for k, v in n["inputs"].items():
                if isinstance(v, str) and ("(prompt)" in v or "(negative prompt)" in v or (len(v) > 25 and v in self.stale)):
                    out.append("node %s.%s still holds text copied from the example (%s). Rewrite it for THIS request%s" % (
                        nid, k, _short(v, 60), "" if k != "text" else " (a negative prompt: keep only generic quality terms)"))
        return out

    def _out_type(self, nid, slot):
        outs = (self.info.get(self.g.nodes[nid]["class_type"]) or {}).get("output", [])
        return outs[slot] if 0 <= slot < len(outs) else None

    def autolink(self, nid):
        """Like a person dragging wires: connect each empty link input to the one compatible output in the graph.
        Returns notes about links made and ones that need a decision."""
        node = self.g.nodes[nid]
        notes = []
        for f, (spec, req) in node_inputs(self.info[node["class_type"]]).items():
            want = spec_type(spec)
            if f in node["inputs"] or is_group(spec) or want in ("COMBO", "INT", "FLOAT", "STRING", "BOOLEAN") or not req:
                continue
            cands = []
            for other, n in self.g.nodes.items():
                if other == nid or self.g.depends_on(other, nid): continue
                for slot, t in enumerate((self.info.get(n["class_type"]) or {}).get("output", [])):
                    if isinstance(t, str) and (t == want or want == "*"): cands.append((other, slot))
            if len(cands) == 1:
                node["inputs"][f] = [cands[0][0], cands[0][1]]
                notes.append("%s <- node %s slot %d (auto)" % (f, cands[0][0], cands[0][1]))
            elif len(cands) > 1:
                notes.append("%s: several %s outputs exist (%s) - set it with set_inputs" % (
                    f, want, ", ".join("%s.%d" % c for c in cands[:6])))
        return notes

    def insert_node(self, cls, src, slot_text, entries):
        """Splice a new node into the wire that leaves src: everything that used src's output now uses the new node's output."""
        if src not in self.g.nodes: return "There is no node %r to insert after. Nodes: %s" % (src, ", ".join(self.g.nodes))
        slot = int(slot_text) if str(slot_text).strip().isdigit() else 0
        t = self._out_type(src, slot)
        if t is None: return "node %s has no output slot %d" % (src, slot)
        meta = self.info[cls]
        ins = node_inputs(meta)
        in_field = next((f for f, (sp, rq) in ins.items() if rq and spec_type(sp) == t), None) or next(
            (f for f, (sp, rq) in ins.items() if spec_type(sp) == t), None)
        out_slot = next((i for i, o in enumerate(meta.get("output", [])) if o == t), None)
        if in_field is None or out_slot is None:
            return "%s cannot be inserted after node %s: it needs to both take and give a %s (it takes: %s; gives: %s)" % (
                cls, src, t, ", ".join(f for f, (sp, rq) in ins.items() if spec_type(sp) not in ("COMBO", "INT", "FLOAT", "STRING", "BOOLEAN")) or "-",
                ", ".join(str(o) for o in meta.get("output", [])))
        users = [(o, k) for o, n in self.g.nodes.items() for k, v in n["inputs"].items() if is_link(v) and v[0] == src and v[1] == slot]
        nid = self.g.new_id()
        self.added.add(nid); self.added_at[nid] = self.step; self.added_edit[nid] = self.edits
        node = {"class_type": cls, "inputs": {}}
        for f, (spec, req) in ins.items():
            if req and spec_type(spec) in ("COMBO", "INT", "FLOAT", "STRING", "BOOLEAN"):
                d = default_for(spec, f)
                if d is not None: node["inputs"][f] = d
        node["inputs"][in_field] = [src, slot]
        self.g.nodes[nid] = node
        for o, k in users: self.g.nodes[o]["inputs"][k] = [nid, out_slot]
        msgs = self._entries(nid, entries)
        if any(m.startswith("ERROR") for m in msgs):
            del self.g.nodes[nid]
            self.added.discard(nid)
            for o, k in users: self.g.nodes[o]["inputs"][k] = [src, slot]
            return "NOT inserted (%s). The graph is unchanged. Do not retry the same file.\n%s" % (cls, "\n".join(msgs))
        msgs += self.autolink(nid)
        miss = [f for f, (sp, rq) in ins.items() if rq and f not in node["inputs"]]
        return "inserted node %s (%s) after node %s slot %d: its %s input now comes from node %s, and %d input(s) that used node %s now use node %s slot %d.%s%s" % (
            nid, cls, src, slot, in_field, src, len(users), src, nid, out_slot,
            (" Still needs: " + ", ".join(miss) + ".") if miss else "", ("\n" + "\n".join(msgs)) if msgs else "")

    def resolve_id(self, nid, cls, query):
        """The model sometimes gives a class name (or nothing) where a node id belongs: accept it when unambiguous."""
        nodes = self.g.nodes
        if nid in nodes: return nid
        for cand in (nid, cls, query):
            cand = str(cand or "").strip()
            if cand in nodes: return cand
            hits = [i for i, n in nodes.items() if n["class_type"] == cand]
            if len(hits) == 1: return hits[0]
            if len(hits) > 1: return hits[-1]
        return nid

    # ---- actions
    def _entries(self, nid, entries, creating=False):
        node = self.g.nodes[nid]
        meta = self.info[node["class_type"]]
        ins = node_inputs(meta)
        msgs = []
        for e in entries or []:
            f = str(e.get("field", "")).strip()
            if not f: continue
            sub = sub_input(ins, f) if f not in ins else None
            if f in ins and is_group(ins[f][0]):
                names = group_slots(ins[f][0])[0]
                have = [k for k in node["inputs"] if k.startswith(f + ".")]
                msgs.append("ERROR %s: %r is a group of inputs, not one input. Set its slots by name: %s%s" % (
                    f, f, ", ".join("%s.%s" % (f, n) for n in names[:4]) or f + ".a", (" (this node already uses: %s)" % ", ".join(have)) if have else ""))
                continue
            if f not in ins and sub is None:
                msgs.append("ERROR %s: node %s (%s) has no input %r. Its inputs: %s" % (f, nid, node["class_type"], f, ", ".join(
                    ("%s.a, %s.b..." % (k, k)) if is_group(s) else k for k, (s, _r) in ins.items())))
                continue
            spec = sub if sub is not None else ins[f][0]
            if nid in self.locked and not str(e.get("link_node", "")).strip() and FILE_RE.search(str(node["inputs"].get(f, ""))):
                msgs.append("ERROR %s: node %s is part of the chosen base model and is locked" % (f, nid)); continue
            link_node = str(e.get("link_node", "")).strip()
            try:
                if link_node:
                    if link_node not in self.g.nodes: raise ValueError("there is no node %s" % link_node)
                    if link_node == nid or self.g.depends_on(link_node, nid):
                        raise ValueError("that would make a loop (node %s depends on node %s)" % (link_node, nid))
                    slot = int(e.get("link_slot", 0) or 0)
                    outs = (self.info.get(self.g.nodes[link_node]["class_type"]) or {}).get("output", [])
                    if slot < 0 or slot >= len(outs):
                        raise ValueError("node %s (%s) has %d output slot(s) (0..%d)" % (
                            link_node, self.g.nodes[link_node]["class_type"], len(outs), len(outs) - 1))
                    want, have = spec_type(spec), outs[slot]
                    if not comfy_builder.types_match(want, have):
                        raise ValueError("type mismatch: this input takes %s but node %s slot %d gives %s" % (want, link_node, slot, have))
                    node["inputs"][f] = [link_node, slot]
                    msgs.append("%s <- node %s slot %d" % (f, link_node, slot))
                else:
                    v = coerce(spec, e.get("value", ""))
                    if f == "lora_name":
                        key = re.sub(r"[\\/]+", "/", str(v)).strip().lower()
                        if key in self.refused_loras:
                            raise ValueError("%s was already refused for this base model. Do not try it again. Use list_models and pick one marked [FITS]." % _short(v, 40))
                        mains = main_models(self.g.nodes)
                        if mains:
                            fit, why = comfy_profile.lora_fit(comfy_profile.find_file(mains[0], self.model_dirs), comfy_profile.find_file(v, self.lora_dirs))
                            if fit == "no":
                                self.refused_loras.add(key)
                                raise ValueError("%s does not fit the base model %s (%s). It will not be listed again. Pick a LoRA marked [FITS the current base model] in list_models" % (
                                    _short(v, 40), _short(mains[0], 36), why))
                        if any(o != nid and m["inputs"].get("lora_name") == v for o, m in self.g.nodes.items()):
                            raise ValueError("%s is already loaded in this graph. A LoRA is never useful twice" % _short(v, 40))
                    node["inputs"][f] = v
                    msgs.append("%s = %s" % (f, _short(v, 60)))
            except ValueError as err:
                msgs.append("ERROR %s: %s" % (f, err))
        return msgs

    def refresh_info(self, info):
        """ComfyUI was restarted after a download: use the new node and file lists."""
        self.info = info
        self.cat = Catalog(info)
        self.overview = self.cat.models_overview()
        if self.library is not None:
            self.library = comfy_templates.Library(info, self.library.dirs, self.library.base_url, self.library.cache_dir,
                                                   comfy_models.Index(info), self.log)
            self.index = self.library.index
        else:
            self.index = comfy_models.Index(info)
        self.examples = load_examples(self.example_dirs, info, self.library, self.start_image)
        self.comp = companions_of(self.examples)
        self.recipes = learn_recipes(self.examples, info)

    def model_files(self, cls):
        meta = self.info.get(cls) or {}
        out = []
        for f, (sp, _) in node_inputs(meta).items():
            if not MODEL_NAME_FIELDS.search(f):
                continue
            opts = spec_options(sp) or []
            out.append((f, [x for x in opts if isinstance(x, str)]))
        return out

    def providers_of(self, typ):
        """The installed nodes that make a value of this type by loading a model file (read from ComfyUI's node list)."""
        out = []
        for c, m in self.info.items():
            if typ in [str(t) for t in m.get("output") or []] and self.model_files(c):
                out.append(c)
        return sorted(out, key=lambda c: (len(node_inputs(self.info.get(c) or {})), c))

    def folder_of(self, cls):
        """The ComfyUI models folder a loader reads its files from: where the files it lists are on disk, else what was
        learned or the loaded model says (remembered in model_facts.json). ""."""
        for _f, opts in self.model_files(cls):
            for o in opts:
                hit = self.index.disk(o) if self.index else []
                if hit:
                    return hit[0][0]
        known = comfy_facts.get("node:" + cls).get("folder")
        if known or not comfy_facts.ASK:
            return known or ""
        folders = sorted(comfy_models.FOLDERS)
        r = comfy_facts.ASK("The ComfyUI node %r (from the node pack %r) loads model files. Which of ComfyUI's model "
                            "folders does it read them from? Folders: %s. JSON {\"folder\": one of them, or \"\" if "
                            "you do not know}" % (cls, _pack(self.info.get(cls) or {}), ", ".join(folders)),
                            {"type": "object", "additionalProperties": False, "required": ["folder"],
                             "properties": {"folder": {"type": "string", "maxLength": 60}}})
        f = str((r or {}).get("folder") or "")
        if f in folders:
            comfy_facts.put("node:" + cls, folder=f)
            return f
        return ""

    def dependency_files(self, cls):
        """Model files a node needs: its own file input, else the loader that feeds a required type."""
        own = self.model_files(cls)
        if own:
            return own, [cls]
        providers, files = [], []
        for _, (sp, req) in node_inputs(self.info.get(cls) or {}).items():
            if not req:
                continue
            for prov in self.providers_of(spec_type(sp))[:1]:
                if prov not in providers:
                    providers.append(prov)
                    files.extend(self.model_files(prov))
        return files, providers

    def misplaced(self, cls, named_file, field):
        """A message when the builder named an installed file in a loader that does not list it (wrong folder/loader), else ""."""
        if not named_file or not FILE_RE.search(named_file):
            return ""
        own = [x for f, opts in self.model_files(cls) if not field or f == field for x in opts]
        if self.index.resolve(named_file, own):
            return ""
        same = [x for x in own if comfy_models.base(x) == comfy_models.base(named_file)]
        if same:
            return "several installed files are called %s. Use the exact name of one: %s" % (_short(named_file, 50), "; ".join(same[:6]))
        where = [(c, f, o) for c, f, o in self.index.where(named_file) if c != cls]
        disk = self.index.disk(named_file)
        if not where and not disk:
            return ""
        canon = sorted(where, key=lambda w: (_pack(self.info.get(w[0]) or {}) != "core", len(w[0])))
        if canon:
            c, f, o = canon[0]
            kind = {"CheckpointLoaderSimple": "a checkpoint", "UNETLoader": "a diffusion model", "CLIPLoader": "a text encoder",
                    "VAELoader": "a VAE", "LoraLoader": "a LoRA", "LoraLoaderModelOnly": "a LoRA"}.get(c, "a %s file" % c)
            facts = comfy_models.inspect(self.index.path(named_file))
            arch = facts.get("arch") or comfy_models.arch_from_name(named_file)
            return ("%s is already installed - it is %s%s (listed by %s.%s as %r), not an input of %s.%s. Nothing needs downloading. "
                    "Load it with %s (%s=%r), or pick a file that %s really lists (list_models)." % (
                        _short(named_file, 60), kind, " for %s" % arch if arch else "", c, f, o, cls, field or "?", c, f, o, cls))
        key, rel, _full = disk[0]
        return ("%s is already on disk in the %s folder (%s), but no installed node lists it for %s. Nothing needs downloading: "
                "use a loader that reads the %s folder, or another file." % (_short(named_file, 60), key, rel, cls, key))

    def download_spec(self, cls, named_file="", field=""):
        """A missing-model ask, or None when this node can be built with what is installed."""
        if not self.on_download or not cls:
            return None
        files, providers = self.dependency_files(cls)
        installed = [x for _, opts in files for x in opts]
        norm = lambda s: str(s).replace("\\", "/").lower()
        if named_file:
            if not FILE_RE.search(named_file) or not MODEL_NAME_FIELDS.search(field or ""):
                return None
            if self.index.resolve(named_file, installed) or self.index.installed(named_file):
                return None                     # installed (maybe in a subfolder, or for another loader): never a download
            need, key = named_file, (norm(named_file),)
        else:
            if not files and not providers:
                return None                     # the node loads no model file at all (e.g. LatentUpscaleBy): nothing to download
            tokens = [t for t in _tokens(self.intent) if len(t) >= 3 and t not in GENERIC_WORDS]
            recent = bool(self.intent) and self.step - self.intent_step <= 4
            capable = bool(CAPABILITY.search(cls) or any(CAPABILITY.search(p) for p in providers))
            empty = bool(files) and any(not opts for _, opts in files)
            miss = recent and capable and tokens and not any(t in f.lower() for t in tokens for f in installed)
            if empty:
                need, key = (self.intent or cls), ("empty", providers[0] if providers else cls)
            elif miss:
                need, key = self.intent, tuple(sorted(tokens))
                if not concrete_download({"need": need, "folder_key": self.folder_of(providers[0] if providers else cls),
                                          "installed_all": installed}):
                    return None      # only a guess from the last search words, and not a real file: never block the node
            else:
                return None
        sub = ""
        if installed and all("/" in x.replace("\\", "/") for x in installed):
            # the loader lists its files by subfolder (e.g. bbox/... and segm/...): a new file goes in one of them
            sub = installed[0].replace("\\", "/").split("/")[0]
        spec = {"need": need,
                "why": self.last_thought or (self.problem or "")[:300] or "the builder tried to add a stage that needs it",
                "node": cls, "installed": installed[:8], "installed_all": installed,
                "folder_key": self.folder_of(providers[0] if providers else cls),
                "subfolder": sub,
                "key": key}
        if key in self.denied:
            spec["already"] = self.denied[key]
        return spec

    def _named_file(self, entries):
        """A model filename the builder already put in this step's entries, if any."""
        for e in entries or []:
            field, value = str(e.get("field") or ""), str(e.get("value") or "")
            if MODEL_NAME_FIELDS.search(field) and FILE_RE.search(value):
                return value, field
        return "", ""

    def _clear_hires(self):
        """A copy of the graph without the latent-upscale and second-sampler nodes the builder added itself, with the
        decoder put back on the first sampler, and a too-small first image restored to about 1 megapixel.
        Returns (graph, removed ids). Nodes of your own workflow are never removed."""
        g = copy.deepcopy(self.g.nodes)
        firsts = [nid for nid, n in g.items() if n.get("class_type") == "KSampler"
                  and isinstance(n["inputs"].get("denoise", 1.0), (int, float)) and n["inputs"].get("denoise", 1.0) >= 0.99
                  and is_link(n["inputs"].get("latent_image")) and n["inputs"]["latent_image"][0] in g
                  and re.search("Empty", g[n["inputs"]["latent_image"][0]]["class_type"])]
        if not firsts:
            return g, []
        first = firsts[0]
        drop = [nid for nid, n in g.items() if nid in self.added and nid != first
                and (re.search("LatentUpscale", n["class_type"]) or n["class_type"] == "KSampler")]
        for nid in drop:
            del g[nid]
        for n in g.values():
            for k, v in list(n["inputs"].items()):
                if is_link(v) and v[0] in drop:
                    n["inputs"][k] = [first, 0]
        # VAEDecode inputs that lost their latent go back to the first sampler
        for n in g.values():
            if n["class_type"] in ("VAEDecode", "VAEDecodeTiled") and not is_link(n["inputs"].get("samples")):
                n["inputs"]["samples"] = [first, 0]
        lat = g[g[first]["inputs"]["latent_image"][0]]["inputs"]
        w, h = lat.get("width"), lat.get("height")
        if isinstance(w, int) and isinstance(h, int) and w * h < 400_000:
            lat["width"], lat["height"] = (1024, 1024) if abs(w - h) < 64 else ((832, 1216) if h > w else (1216, 832))
        return g, drop

    def _ask_download(self, spec):
        if spec.get("already"):
            return "The user already said not to download that. Follow these instructions instead: " + spec["already"]
        ready = concrete_download(spec)
        if ready:
            self.log("  [agent] needs a model that is not installed: %s" % _short(spec.get("need", ""), 0))
        if not ready:
            return ("Do not ask the user to download %r. A download ask needs an exact filename and a folder. "
                    "Use an installed file, or call request_download with an exact missing filename." % spec.get("need", "that"))
        spec = ready
        name = spec.get("filename") or ""
        told = getattr(self, "similar_told", set())
        if name and name not in told and hasattr(self.index, "similar"):
            close = self.index.similar(name)
            if close:
                self.similar_told = told | {name}
                return ("%s is not installed, but these installed files have very similar names: %s. If one of them is the "
                        "model you meant, use it with the node shown (no download needed). Ask for %s again only if it is "
                        "really a different file." % (name, "; ".join("%s (loaded by %s)" % (f, ", ".join("%s.%s" % w for w in where[:2]) or "a loader")
                                                                    for f, where in close), name))
        kind = ("folder", spec.get("folder_key") or "")
        if kind[1] and kind in self.denied:
            # a "no" covers that kind of model for this build, not just the one file name
            return ("The user already said not to download a %s model. Do not ask again with another file name. "
                    "Follow these instructions instead: %s" % (kind[1], self.denied[kind]))
        try:
            answer = self.on_download(spec) or {}
        except Exception as e:
            return "Could not ask the user about the missing model (%s). Do not add this node." % e
        if answer.get("decision") == "deny":
            text = answer.get("instructions") or "Do not use that model. Continue without it."
            self.denied[spec["key"]] = text
            if spec.get("folder_key"): self.denied[("folder", spec["folder_key"])] = text
            return "The user does not want that model downloaded. Follow these instructions instead: " + text
        return "The user said to continue. " + (answer.get("note") or "Use list_models and pick a file that is now installed.")

    def _do(self, a):
        q0 = str(a.get("query", "")).strip()
        if q0.startswith("{"):          # the model sometimes puts the whole call ({"node_id":..., "entries":[...]}) in query
            try:
                inner = json.loads(q0)
                if isinstance(inner, dict):
                    a = dict(a, query=inner.get("query", ""), **{k: v for k, v in inner.items()
                                                               if k != "query" and not a.get(k)})
            except ValueError:
                pass
        act, q = a["action"], str(a.get("query", "")).strip()
        cls, nid, entries = str(a.get("class_type", "")).strip(), str(a.get("node_id", "")).strip(), a.get("entries") or []
        if act in ("set_inputs", "delete_node"): nid = self.resolve_id(nid, cls, q)
        if act == "search_nodes":
            self.intent, self.intent_step = q or cls, self.step
            hits = self.cat.search(q or cls)
            return "\n".join(self.cat.one_line(c) for c in hits) or "No installed node matches %r. Try other words." % q
        if act == "node_info":
            return self.cat.describe(cls or q)
        if act in ("nodes_making", "nodes_taking"):
            hits, total = self.cat.by_type(q or cls, act == "nodes_making")
            return ("%d nodes, showing %d:\n" % (total, len(hits)) + "\n".join(self.cat.one_line(c) for c in hits)) if hits else "No nodes found for type %r." % q
        if act == "list_models":
            self.intent, self.intent_step = q or cls, self.step
            return self.cat.models(q or cls, self.notes, fit=self._lora_tag)
        if act in ("list_examples", "peek_example", "load_example"):
            return self._examples(act, q or cls)
        if act == "add_node":
            if cls not in self.cat.nodes:
                return self.cat.describe(cls)
            named, field = self._named_file(entries)
            wrong = self.misplaced(cls, named, field)
            if wrong:
                return "NOT added (%s). %s" % (cls, wrong)
            spec = self.download_spec(cls, named_file=named, field=field)
            if spec:
                return self._ask_download(spec)
            meta = self.info[cls]
            nid2 = self.g.new_id()
            self.added.add(nid2); self.added_at[nid2] = self.step; self.added_edit[nid2] = self.edits
            node = {"class_type": cls, "inputs": {}}
            for f, (spec, req) in node_inputs(meta).items():
                if req and spec_type(spec) in ("COMBO", "INT", "FLOAT", "STRING", "BOOLEAN"):
                    d = default_for(spec, f)
                    if d is not None: node["inputs"][f] = d
            self.g.nodes[nid2] = node
            msgs = self._entries(nid2, entries, True)
            if any(m.startswith("ERROR") for m in msgs):
                del self.g.nodes[nid2]
                self.added.discard(nid2)
                return "NOT added (%s). The graph is unchanged.\n%s" % (cls, "\n".join(msgs))
            msgs += self.autolink(nid2)
            miss = [f for f, (s, r) in node_inputs(meta).items() if r and f not in node["inputs"]
                    and not any(k.startswith(f + ".") for k in node["inputs"])]
            outs = ", ".join("%d:%s" % (i, o if isinstance(o, str) else "COMBO") for i, o in enumerate(meta.get("output", [])))
            return "added node %s (%s). outputs: %s.%s%s" % (
                nid2, cls, outs or "none", (" still needs links/values for: " + ", ".join(miss) + ".") if miss else "",
                ("\n" + "\n".join(msgs)) if msgs else "")
        if act == "insert_node":
            if cls not in self.cat.nodes: return self.cat.describe(cls)
            named, field = self._named_file(entries)
            wrong = self.misplaced(cls, named, field)
            if wrong:
                return "NOT inserted (%s). %s" % (cls, wrong)
            spec = self.download_spec(cls, named_file=named, field=field)
            if spec:
                return self._ask_download(spec)
            return self.insert_node(cls, self.resolve_id(nid, "", ""), q, entries)
        if act == "set_inputs":
            if nid not in self.g.nodes: return "There is no node %r. Nodes: %s" % (nid, ", ".join(self.g.nodes) or "none")
            node_cls = self.g.nodes[nid]["class_type"]
            for e in entries:
                if str(e.get("link_node") or "").strip():
                    continue
                if MODEL_NAME_FIELDS.search(str(e.get("field") or "")):
                    wrong = self.misplaced(node_cls, str(e.get("value") or ""), str(e.get("field") or ""))
                    if wrong:
                        return "node %s unchanged. %s" % (nid, wrong)
                spec = self.download_spec(node_cls, named_file=str(e.get("value") or ""), field=str(e.get("field") or ""))
                if spec:
                    return self._ask_download(spec)
            msgs = self._entries(nid, entries)
            return "node %s (%s):\n%s" % (nid, self.g.nodes[nid]["class_type"], "\n".join(msgs) or "no entries given")
        if act == "delete_node":
            if nid not in self.g.nodes: return "There is no node %r." % nid
            if nid in self.locked:
                return "Node %s (%s) belongs to the chosen base model and its matching parts: keep it. Add your stage with insert_node/add_node." % (
                    nid, self.g.nodes[nid]["class_type"])
            users = [(o, k) for o, n in self.g.nodes.items() for k, v in n["inputs"].items() if is_link(v) and v[0] == nid]
            through = self.pass_through(nid)
            gone = self.g.nodes.pop(nid)
            joined, lost = [], []
            for o, k in users:
                src = through.get(self.g.nodes[o]["inputs"][k][1])
                if src:
                    # a stage that takes a thing and gives the same kind back (a LoRA loader's MODEL and CLIP):
                    # what it fed now takes what fed it, so taking the stage out does not break the chain
                    self.g.nodes[o]["inputs"][k] = list(src)
                    joined.append("%s.%s <- node %s" % (o, k, src[0]))
                else:
                    del self.g.nodes[o]["inputs"][k]
                    lost.append((o, k))
            # a deleted node's own empty inputs go with it (its number can be given to a new node of another type)
            self.lost = {u: c for u, c in self.lost.items() if u[0] != nid}
            self.lost.update({(o, k): self.g.nodes[o]["class_type"] for o, k in lost})
            return "deleted node %s (%s).%s%s" % (
                nid, gone["class_type"],
                (" Reconnected to what fed it: " + ", ".join(joined) + ".") if joined else "",
                (" These inputs lost their link and need a new one: " + ", ".join("%s.%s" % u for u in lost)) if lost else "")
        if act == "show_graph":
            return self.g.text(self.cat)
        if act == "request_download":
            if FILE_RE.search(q) and self.index.installed(q):
                where = self.index.where(q)
                return ("%s is already installed%s. Nothing needs downloading: use it (list_models shows its exact name)." % (
                    _short(q, 60), (" as %r for %s.%s" % (where[0][2], where[0][0], where[0][1])) if where else ""))
            if FILE_RE.search(q) and (not cls or cls not in self.info):
                # the builder named the file but not the node that loads it: the loader that lists the installed files
                # with the closest names (a detector next to detectors, an upscaler next to upscalers)
                near = [w for _f, ws in self.index.similar(q, 0.5) for w in ws]
                cls = (near[0][0] if near else "") or cls
            spec = self.download_spec(cls, named_file=q if FILE_RE.search(q) else "", field="model_name" if FILE_RE.search(q) else "")
            if spec is None:
                return ("Do not ask the user to download %r. That is a node or a description, not a missing model file. "
                        "Use a file list_models already showed, or name an exact missing filename (for example hand_yolov8s.pt)." % (q or cls or "that"))
            return self._ask_download(spec)
        if act == "add_hires_pass":
            try:
                scale = float(q) if q else None
            except ValueError:
                scale = None
            base, cleared = self._clear_hires()
            g2, note, new_ids = attach_hires(base, self.info, scale)
            if g2 is None:
                return "No hires pass added: " + note
            self.g.nodes = g2
            if cleared:
                note += " (first removed the earlier upscale/second-sampler nodes %s)" % ", ".join(cleared)
            applied = g2[new_ids[0]]["inputs"].get("scale_by")
            if scale and applied and scale > applied + 0.01:
                note += (". %.2fx is the LARGEST scale this GPU allows from this image size; %sx is not possible without an upscale "
                         "model, and calling add_hires_pass again gives the same result. The upscale stage is DONE" % (applied, q))
            for x in new_ids:
                self.added.add(x); self.added_at[x] = self.step; self.added_edit[x] = self.edits
            return note.capitalize() + ". Run check_graph next."
        if act == "check_graph":
            p = self.problems(final=False)
            self.ok_checks = self.ok_checks + 1 if not p else 0
            if not p: self.snapshot = copy.deepcopy(self.g.nodes)
            if not p and self.ok_checks >= 2:
                return self._do({"action": "finish", "query": "", "class_type": "", "node_id": "", "entries": []})
            drift = self.drift()
            return ("OK - the graph is valid. If everything the request needs is in it, call finish now; otherwise add the missing stage."
                    if not p else "PROBLEMS:\n- " + "\n- ".join(p[:12])) + (("\nCOMPARED WITH THE WORKING GRAPH YOU STARTED FROM:\n- "
                    + "\n- ".join(drift) + "\nIts nodes and settings are what make it work: put them back unless the request "
                    "itself needs this change.") if drift else "")
        if act == "finish":
            p = self.problems()
            if p: return "CANNOT FINISH yet:\n- " + "\n- ".join(p[:12])
            noisy = self.noisy_denoise()
            if noisy:
                return ("CANNOT FINISH yet: the denoise of node %s was lowered below 1, but that sampler does not start from "
                        "an encoded picture (its latent is not made by VAEEncode), so a denoise below 1 leaves noise in the "
                        "result. The working graph you started from uses denoise 1 there: set it back to 1. (An edit model "
                        "keeps the picture through its text-encode node, not through denoise.)" % ", ".join(noisy))
            if self.stages and not self.added and not getattr(self, "stage_warned", False):
                self.stage_warned = True
                return ("CANNOT FINISH yet - the plan listed extra stages and none have been added: "
                        + "; ".join(self.stages)
                        + ". Add those stages with installed nodes, call request_download if a model file is missing, "
                        + "or call finish again only if the stage is impossible.")
            if self.reviews < 2:
                self.reviews += 1
                kinds = sorted({k[1] for k in self.denied if isinstance(k, tuple) and len(k) == 2 and k[0] == "folder"})
                declined = ("THE USER DECLINED downloading these kinds of model: %s. A requirement that needed one counts as met "
                            "when the graph does the closest thing possible with what is installed (for example a hires pass "
                            "instead of an upscale model).\n" % ", ".join(kinds)) if kinds else ""
                r = self.ask(REVIEW_TEXT.format(goal=self.goal, reqs="; ".join(self.reqs) or "(none listed)",
                                                graph=self.g.text(self.cat, 5000), declined=declined,
                                                origin=self._review_origin()), REVIEW_SCHEMA)
                if r and not r.get("all_met") and r.get("missing"):
                    return "CANNOT FINISH yet - the review found requirements that are not done:\n- " + "\n- ".join(
                        str(m) for m in r["missing"][:6]) + "\nDo these (or, if one is impossible with what is installed, say so by calling finish again)."
            for note in comfy_profile.enforce(self.g.nodes, self.profile):
                self.log("  [agent] " + note)
            self.done = True
            return "finished"
        return "unknown action"

    def author_prompt(self, g):
        """The longest prompt an author wrote in a working example with the same base model(s) and the same kind of
        job (takes / edits the user's picture or not) as graph g, or ''."""
        mains, kind = set(main_models(g)), (takes_picture(g), edits_picture(g))
        if not mains:
            return ""
        best = ""
        for prefix in ("template: ", "yours: "):
            for n, eg in self.examples.items():
                if not n.startswith(prefix) or set(main_models(eg)) != mains or (takes_picture(eg), edits_picture(eg)) != kind:
                    continue
                pos, _neg = comfy_profile.prompt_nodes(eg)
                for nid, f in pos:
                    t = str(eg[nid]["inputs"][f])
                    if len(t) > max(80, len(best)):
                        best = t
            if best:
                return best
        return ""


    def pick_start(self, names):
        """Which working example to start from, when several use the chosen model: the builder reads their names and
        descriptions and picks the one made for this kind of request (a general edit, not background removal).
        names is in the script's order of preference; the first is kept when there is no clear answer."""
        names = names[:8]
        if len(names) < 2:
            return names[0]
        proven = [n for n in names if n.startswith("learned") and "weak" not in n]
        if proven:
            return proven[0]        # it already passed for this model and job: reuse it (a weak one is left to the builder)
        about = {}
        if self.library is not None:
            try:
                for e in self.library.load(self.media):
                    about["template: " + e["name"]] = ("%s - %s" % (e.get("title") or "", e.get("description") or "")).strip(" -")
            except Exception:
                pass
        lines = "\n".join("- %s (%d nodes)%s" % (n, len(self.examples[n]),
                                                  (": " + about[n][:240]) if about.get(n) else "") for n in names)
        schema = {"type": "object", "properties": {"start": {"type": "string", "enum": names}}, "required": ["start"]}
        r = self.ask("USER REQUEST: %s\nThese working ComfyUI workflows all use the chosen model. Which one is the best "
                     "starting point for this request? Prefer one made for this general kind of job over one made for a "
                     "special job the request does not ask for (e.g. background removal, relighting, a fixed style or "
                     "effect LoRA). A learned recipe has already passed for this kind of job.\n%s\nReply with JSON {\"start\": "
                     "name}." % (self.goal, lines), schema)
        pick = (r or {}).get("start")
        return pick if pick in names else names[0]

    def _review_origin(self):
        """For the review: the graph grew from a working example, so that model's own wiring is not a mistake."""
        if not getattr(self, "start_nodes", None):
            return ""
        return ("THIS GRAPH STARTED FROM A WORKING EXAMPLE of this model, so the way it feeds the picture, latent and "
                "conditioning to the sampler is right for this model even when it differs from a plain image-to-image "
                "graph: an EDIT model's text-encode node reads the picture itself, and its latent can come from that "
                "node (or through a switch) instead of a VAEEncode. Do not ask for that wiring to be changed; judge only "
                "whether the request's own content and stages are there.\n")

    def _lora_tag(self, lname):
        mains = main_models(self.g.nodes)
        if not mains: return ""
        v, why = comfy_profile.lora_fit(comfy_profile.find_file(mains[0], self.model_dirs), comfy_profile.find_file(lname, self.lora_dirs))
        return {"ok": "   [FITS the current base model]", "no": "   [WRONG BASE MODEL - do not use]"}.get(v, "")

    def drift(self):
        """What changed from the working graph the build started from: its nodes removed or cut off from the sampler,
        and its sampler settings changed. LoRAs and prompt text are not counted (changing those is normal)."""
        start = getattr(self, "start_nodes", None)
        if not start or not self.g.nodes:
            return []
        def feeding(g):
            seen, stack = set(), [nid for nid, n in g.items() if re.search(r"Sampler|Guider", n["class_type"])]
            while stack:
                x = stack.pop()
                if x in seen or x not in g:
                    continue
                seen.add(x)
                stack += [str(v[0]) for v in g[x]["inputs"].values() if is_link(v)]
            return seen
        before, now = feeding(start), feeding(self.g.nodes)
        out = []
        for nid in sorted(before - now):
            cls = start[nid]["class_type"]
            if re.search(r"Lora|Primitive|Note", cls):
                continue
            gone = nid not in self.g.nodes or self.g.nodes[nid]["class_type"] != cls
            out.append("node %s (%s) was %s" % (nid, cls, "removed" if gone else "cut off from the sampler (nothing uses it any more)"))
        for nid in before & now:
            a, b = start[nid]["inputs"], self.g.nodes[nid]["inputs"]
            for k in ("steps", "cfg", "denoise", "sampler_name", "scheduler", "shift", "guidance"):
                if k in a and k in b and not is_link(a[k]) and a[k] != b[k]:
                    out.append("%s.%s was changed from %s to %s" % (nid, k, a[k], b[k]))
        return out[:8]

    def noisy_denoise(self):
        """Samplers whose denoise was lowered below the working graph's 1 although their latent does not come from an
        encoded picture (VAEEncode): there the start is noise, and a denoise below 1 leaves part of it in the result."""
        start = getattr(self, "start_nodes", None)
        if not start:
            return []
        out = []
        for nid, n in self.g.nodes.items():
            a, b = (start.get(nid) or {}).get("inputs") or {}, n["inputs"]
            if not (isinstance(a.get("denoise"), (int, float)) and a["denoise"] >= 0.99
                    and isinstance(b.get("denoise"), (int, float)) and b["denoise"] < 0.99):
                continue
            lat = b.get("latent_image")
            src = self.g.nodes.get(str(lat[0])) if is_link(lat) else None
            if not (src and re.search(r"VAEEncode", src["class_type"])):
                out.append(nid)
        return out

    def _examples(self, act, q):
        names = list(self.examples)
        if act == "load_example" and self.locked and not self.may_switch:
            return ("A starting graph for the chosen base model is already loaded (%s). Do NOT load another: change what the request needs "
                    "(prompt text, settings) and add stages with search_nodes + insert_node/add_node." % ", ".join(main_models(self.g.nodes)))
        if act == "list_examples":
            qt = _tokens(q)
            hits = [n for n in names if not qt or all(t in _tokens(n + " " + example_summary(n, self.examples[n])) or
                                                     t in (n + example_summary(n, self.examples[n])).lower() for t in qt)]
            return "\n".join(example_summary(n, self.examples[n]) for n in hits[:12]) or "No example matches. All: " + "; ".join(names[:30])
        name = next((n for n in names if n.lower() == q.lower()), None) or next(
            iter(difflib.get_close_matches(q, names, 1, 0.3)), None) or next((n for n in names if q.lower() in n.lower()), None)
        if not name: return "No example named %r. Use list_examples." % q
        if act == "peek_example":
            return name + ":\n" + Graph(self.examples[name]).text(self.cat, 5000)
        self.g = Graph(copy.deepcopy(self.examples[name]))
        self.added = set()
        if act == "load_example" and self.may_switch:
            self.locked = set()             # a new start: its own base model is locked from here on
        if not self.locked and act == "load_example" and (self._lock_next or self.may_switch):
            self.locked = {nid for nid, n in self.g.nodes.items() if "Loader" in n["class_type"] and not SUPPORT_RE.search(n["class_type"])
                           and self.has_files(n)}
        pos, neg = comfy_profile.prompt_nodes(self.g.nodes)
        # the workflow author's own prompt shows the layout this model was made for (sections, labels, closing exclusions)
        texts = [str(self.g.nodes[nid]["inputs"][f]) for nid, f in pos]
        if act == "load_example" and not name.startswith("starter") and texts and len(max(texts, key=len)) > 80:
            self.example_prompt = max(texts, key=len)
        elif act == "load_example" and not self.example_prompt:
            # a learned graph keeps no prompt: the format comes from an author's prompt for the same model and the same
            # job (ComfyUI's own example first, then your saved workflows). Their first lines may matter to the model
            # (a line tying the start picture to the first frame, for one)
            self.example_prompt = self.author_prompt(self.g.nodes)
        self.stale = set() if name.startswith("starter") else {
            str(self.g.nodes[nid]["inputs"][f]) for nid, f in pos + neg if len(str(self.g.nodes[nid]["inputs"][f])) > 25}
        self.stale |= {v for n in self.g.nodes.values() for k, v in n["inputs"].items()
                       if isinstance(v, str) and len(v) > 25 and re.search(r"prompt|^text$|positive|negative|caption", k)
                       and not FILE_RE.search(v) and not name.startswith("starter")}
        filled = comfy_builder.fill_defaults(self.g.nodes, self.info)   # settings the saved example left out
        if filled: self.log("  [agent] filled %d missing setting(s) with ComfyUI's defaults: %s" % (len(filled), ", ".join(filled)))
        self.baseline_errors = set(comfy_builder.validate(self.g.nodes, self.info))
        if act == "load_example": self.start_nodes = copy.deepcopy(self.g.nodes)
        return "loaded %r into the graph (%d nodes). Read it with show_graph, then change what the request needs (prompt text, models, settings, extra stages).%s" % (
            name, len(self.g.nodes), (" Note: %d problem(s) in it are known and ignored." % len(self.baseline_errors)) if self.baseline_errors else "")

    # ---- prompt
    def _prompt(self, step):
        styles = "\n".join("  %s: %s" % (k, v) for k, v in self.guides.items())
        head = SYSTEM + "\n\nPROMPT STYLES (match the model you choose):\n" + styles
        head += "\n\nINSTALLED MODEL FILES (overview; use list_models for exact names):\n" + self.overview
        body = "\n\nEXAMPLES (working workflows; use load_example with the name):\n" + "\n".join(
            "- " + example_summary(n, g)[:230] for n, g in self.ordered_examples()[:14])
        body += "\n\nUSER REQUEST: " + self.goal
        if self.media:
            body += "\nTHE RESULT MUST BE A %s." % self.media.upper()
        if self.extra: body += "\nNOTES: " + self.extra
        if self.problem:
            body += "\n" + self.problem_title + "\n" + self.problem[:2500]
        if self.avoid:
            body += "\nAlready tried and not good enough (do NOT use these base models): " + ", ".join(self.avoid)
        left = self.max_steps - step
        if self.profile:
            d = comfy_profile.describe(self.profile)
            if d: body += "\n\nWHAT THIS BASE MODEL NEEDS IN ITS PROMPTS (learned from your own working workflows):\n" + d
        if main_models(self.g.nodes):
            body += ("\n\nLoRAs that do not fit this base model are hidden. Never add a LoRA you were not shown as fitting. "
                     "If the request needs a pose or detail the current graph keeps getting wrong, look at list_examples "
                     "for a working graph of this same base model that already has an extra stage, and add that kind of stage.")
            dets = [o for g in self.cat.groups if any(t in g["label"].lower() for t in ("ultralytics", "bbox", "detector", "sam"))
                    for o in g["options"] if isinstance(o, str)]
            if dets:
                body += "\n\nDETECTOR MODEL FILES INSTALLED (a detailer can use only these, nothing else): " + ", ".join(dets[:12])
            else:
                body += "\n\nNo detector model files are installed. A face or hand detailer cannot be built."
        if self.example_prompt:
            body += ("\n\nPROMPT FORMAT: the loaded workflow's author wrote this prompt for this model. Write the prompt for the "
                     "request in the SAME layout: the same sections and labels in the same order (for example a style line, "
                     "scene, camera, and an audio/soundscape section), a similar amount of detail, and the same kind of closing "
                     "exclusions (this is how such models are told what NOT to make when the graph has no negative prompt). "
                     "Replace the subject with the user's request and put every requested sound in the audio section. "
                     "Do not copy its subject, and do not copy genre words that bring their own soundtrack or narration "
                     "(movie trailer, documentary, music video) unless the request wants music or narration. Copy its SHOT "
                     "structure only if the request asks for cuts or several shots: for one continuous scene or camera move, "
                     "write ONE continuous shot (a timeline of what happens is fine, but no 'Shot 1/Shot 2', no 'each shot a "
                     "separate scene', no cutting on musical beats).\n" + self.example_prompt[:2000])
        if self.plan: body += "\n\nYOUR PLAN (follow it):\n" + self.plan
        body += "\n\nCURRENT GRAPH:\n" + self.g.text(self.cat)
        if self.history:
            body += "\n\nYOUR LAST STEPS (newest last):\n" + "\n".join(self.history[-7:])
        body += "\n\nStep %d of at most %d%s. Take the next action." % (
            step, self.max_steps, " - FEW STEPS LEFT: finish soon" if left < 8 else "")
        return head + body

    def ordered_examples(self):
        """Examples that make the requested kind of output first (a small model reads only the top of a list)."""
        items = list(self.examples.items())
        if self.media:
            items.sort(key=lambda kv: graph_media(kv[1]) != self.media)
        return items

    def has_files(self, n):
        """Every model file the node loads is installed. A loader naming a missing file is never locked: ComfyUI
        rejects it, so a repair must be free to change it."""
        return all(file_installed(self.info, n["class_type"], f, v) for f, v in n["inputs"].items())

    def media_bases(self):
        """Base model files of the examples that make the requested kind of output."""
        have = _installed(self.info)
        return sorted({m for g in self.examples.values() if not self.media or graph_media(g) == self.media
                       for m in main_models(g) if m in have or m.replace("\\", "/") in have})

    def unwired_bases(self):
        """Installed generator files (any loader: checkpoint, diffusion model, GGUF) that no working example uses yet,
        for the requested kind of output. Their architecture comes from the file itself; files that are not a known
        picture or video generator (detectors, segmenters, 3D, audio) are left out. The builder wires these itself."""
        used = {m for g in self.examples.values() for m in main_models(g)}
        out = []
        for cls, field in (("CheckpointLoaderSimple", "ckpt_name"), ("UNETLoader", "unet_name"), ("UnetLoaderGGUF", "unet_name")):
            for name in comfy_builder.options_of(self.info, cls, field):
                if name in used or name in out:
                    continue
                try:
                    arch = comfy_models.arch_of(name, self.index.path(name))
                except Exception:
                    arch = ""
                if not arch:
                    continue
                # what it makes: from ComfyUI's templates that use it, earlier runs, else the loaded model's knowledge
                media = comfy_facts.media(name, "Its weights are laid out like a %r model." % arch)
                if media not in ("image", "video"):
                    continue                              # not a picture or video generator (3D, sound, detection...)
                if not self.media or media == self.media:
                    out.append(name)
        return out

    def same_family_example(self, base):
        """A ComfyUI example workflow for the same model as this file (even one that needs other files): its wiring
        shows how the model is connected. Returns (name, graph) or (None, None)."""
        if not self.library:
            return None, None
        want = comfy_profile.family_tokens(base)
        best, score = (None, None), 2
        for e in self.library.load(self.media):
            for m in main_models(e["graph"]):
                s = comfy_profile.same_family(want, comfy_profile.family_tokens(m))
                if s > score:
                    best, score = (e["name"], e["graph"]), s
        return best

    def picture_ready(self):
        """True if a known-good workflow for this output already starts from a picture (image-to-video, or an image edit)."""
        fits = edits_picture if self.media == "image" else takes_picture
        return any(fits(g) and (not self.media or graph_media(g) == self.media) for g in self.examples.values())

    def get_media_model(self, picture=False):
        """Nothing installed can make the requested kind of output (picture=True: nothing installed can START a video from
        a picture): ask the user to download the model files of the ComfyUI example workflow that needs the fewest
        downloads. Returns True when it can be built afterwards."""
        if not self.library or not self.on_download:
            return False
        options = self.library.needing_download(self.media, text_only=not picture)
        if picture:
            fits = edits_picture if self.media == "image" else takes_picture
            options = [o for o in options if fits(o["graph"]) and not any(
                re.search(r"^Load(Video|Audio)", n["class_type"]) for n in o["graph"].values())]
        if not options:
            return False
        pick = options[0]
        an = "an" if str(self.media).startswith(("a", "e", "i", "o", "u")) else "a"
        what = ("an edit of your picture (a model made for editing keeps its style and details)" if picture and self.media == "image"
                else "%s %s that starts from a picture" % (an, self.media) if picture else "%s %s" % (an, self.media))
        self.log("  [agent] nothing installed can make %s. ComfyUI's example %r needs: %s" % (
            what, pick["name"], ", ".join(m["name"] for m in pick["missing"])))
        for m in pick["missing"]:
            spec = {"need": m["name"], "filename": m["name"], "url": m["url"], "folder_key": m["directory"], "subfolder": "",
                    "node": m["class"], "installed": [], "installed_all": [], "key": ("media", m["name"]),
                    "why": "the request asks for %s, and no installed model can make one. ComfyUI's own example workflow %r "
                           "(%s) uses this file." % (what, pick["name"], pick.get("title") or pick["name"])}
            if self.index.installed(m["name"]):
                continue
            answer = self.on_download(spec) or {}
            if answer.get("decision") != "continue":
                self.extra = (self.extra + " " if self.extra else "") + "The user declined a download: " + str(answer.get("instructions") or "")
                return False
        return self.picture_ready() if picture else bool(self.media_bases())

    def offer_upgrade(self):
        """Every installed model for this kind of output was already tried and kept missing part of the request: offer the
        user the ComfyUI example workflow (needing a download) that best fits what kept failing. True if a model arrived."""
        if self.upgrade_asked or not self.library or not self.on_download:
            return False
        self.upgrade_asked = True
        options = [o for o in self.library.needing_download(self.media)
                   if not any(m in self.avoid for m in main_models(o["graph"]))
                   and not any(("folder", m.get("directory")) in self.denied for m in o["missing"])]
        if not options:
            self.log("  [agent] every installed %s model was tried, and no ComfyUI example workflow offers another one to download" % self.media)
            return False
        want = set(_tokens(self.goal + " " + (self.problem or ""))) - GENERIC_WORDS
        def fit(o):
            words = set(_tokens(" ".join([o.get("title", ""), o.get("description", ""), " ".join(o.get("tags") or [])])))
            return len(want & words)
        options.sort(key=lambda o: (-fit(o), len(o["missing"]), o.get("size") or 0))
        pick = options[0]
        self.log("  [agent] every installed %s model was tried; offering ComfyUI's example %r, which needs: %s" % (
            self.media, pick["name"], ", ".join(m["name"] for m in pick["missing"])))
        before = set(self.media_bases())
        for m in pick["missing"]:
            if self.index.installed(m["name"]):
                continue
            spec = {"need": m["name"], "filename": m["name"], "url": m["url"], "folder_key": m["directory"], "subfolder": "",
                    "node": m["class"], "installed": [], "installed_all": [], "key": ("upgrade", m["name"]),
                    "why": "the installed %s model(s) %s were tried and kept missing part of the request%s. ComfyUI's own example "
                           "workflow %r (%s) uses a different model and needs this file. Optional: say deny to keep using what is installed."
                           % (self.media, ", ".join(self.avoid), (": " + self.problem[:300]) if self.problem else "",
                              pick["name"], pick.get("title") or pick["name"])}
            answer = self.on_download(spec) or {}
            if answer.get("decision") != "continue":
                self.extra = (self.extra + " " if self.extra else "") + "The user declined a download: " + str(answer.get("instructions") or "")
                return False
        return bool(set(self.media_bases()) - before)

    def asked_for(self, models):
        """The models this run asks the builder to use by name ("Build the workflow around the ... base model X"),
        not every model the notes mention: your notes on earlier results name the model each was made with, and a
        model you found wrong there is no model the run asks for."""
        text = str(self.extra or "")
        asks = [text[m.end():m.end() + 300].split(":")[0]
                for m in re.finditer(r"Build the workflow around the (?:installed )?base model ", text)]
        return {b for b in models if any(os.path.basename(b.replace("\\", "/")) in a for a in asks)}

    def make_plan(self):
        ex = "\n".join("- " + example_summary(n, g)[:200] for n, g in self.ordered_examples()[:14])
        bases = self.media_bases()
        if bases and self.media and self.avoid and all(b in self.avoid for b in bases) and self.offer_upgrade():
            ex = "\n".join("- " + example_summary(n, g)[:200] for n, g in self.ordered_examples()[:14])
            bases = self.media_bases()
        if not bases and self.media and not self.unwired_bases():
            if not self.get_media_model():
                raise AgentError("the request asks for %s, but no installed model can make one%s" % ("an image" if self.media == "image" else "a " + str(self.media),
                    "" if self.library else " (ComfyUI's example workflows were not found)"))
            ex = "\n".join("- " + example_summary(n, g)[:200] for n, g in self.ordered_examples()[:14])
            bases = self.media_bases()
        if (bases and self.start_image and not self.picture_ready() and self.media == "image"
                and not any(self.is_edit_model(b) for b in self.unwired_bases())):
            # no installed edit model: offer one (it keeps the picture's style); else any image model can change the
            # picture as image-to-image
            if self.get_media_model(picture=True):
                ex = "\n".join("- " + example_summary(n, g)[:200] for n, g in self.ordered_examples()[:14])
                bases = self.media_bases()
            else:
                self.log("  [agent] no installed workflow is made for editing pictures: the picture is changed with "
                         "image-to-image (it is encoded into the sampler's starting latent), with a model that draws in "
                         "the picture's style")
        elif bases and self.start_image and not self.picture_ready():
            # installed video models only make video from text: offer one that starts from a picture
            if self.get_media_model(picture=True):
                ex = "\n".join("- " + example_summary(n, g)[:200] for n, g in self.ordered_examples()[:14])
                bases = self.media_bases()
            else:
                self.log("  [agent] no installed workflow starts a video from a picture: the builder has to connect the "
                         "picture to the video model itself")
        known = ""
        schema = copy.deepcopy(PLAN_SCHEMA)
        unwired = [b for b in self.unwired_bases() if b not in self.avoid]
        choices = ([b for b in bases if b not in self.avoid] or bases) + unwired
        if self.start_image and self.media == "image":
            # a model made for editing (a working edit example, or a file named as an edit model) beats image-to-image
            edit_bases = {m for g in self.examples.values() if edits_picture(g) and graph_media(g) == "image" for m in main_models(g)}
            edit_bases |= {b for b in unwired if self.is_edit_model(b)}
            if edit_bases & set(choices):
                choices = [b for b in choices if b in edit_bases]
        makes = {}
        if self.makes_of:
            for b in choices:
                try:
                    makes[b] = self.makes_of(b)
                except Exception:
                    makes[b] = ""
        if self.unfit_of and any(makes.values()):
            # a model whose pictures cannot look like what the request asks for is not offered
            try:
                unfit = self.unfit_of(self.goal, [b for b in choices if makes.get(b)])
            except Exception:
                unfit = {}
            # a model the run asks for by name (an installed model of another family it is trying) is kept: left
            # out, the builder is told to use a model it cannot choose, and goes round in circles
            named = self.asked_for(choices)
            for b in named & set(unfit):
                self.log("  [agent] kept %s though %s: this run asks for it" % (b, unfit.pop(b)))
            keep = [b for b in choices if b not in unfit]
            for b, why in unfit.items():
                self.log("  [agent] left out %s: %s (it makes: %s)" % (b, why, makes[b]))
            if keep:
                choices = keep
        task = ("edit a picture" if self.media == "image" else "video from a picture") if self.start_image else (self.media or "image")
        try:
            passed = comfy_recipes.passed_request(task, choices, self.goal, ask=self.ask)
        except Exception:
            passed = []
        try:
            failed = comfy_recipes.failed_request(task, choices, self.goal, ask=self.ask)
        except Exception:
            failed = {}
        named = self.asked_for(choices)
        rest = [b for b in choices if b not in failed or b in named]
        if failed and rest and len(rest) < len(choices):
            # a model that only ever failed this very request waits while another can do the job: the choice is
            # not left to the builder model, which may pick it again from an older recipe of another kind of job
            for b in choices:
                if b not in rest:
                    self.log("  [agent] left out %s: it failed this same request in %d earlier run(s), and another "
                             "installed model can do this job" % (b, failed[b]))
            choices = rest
        if passed:
            # a model that already passed this very request goes first, and the builder is told so plainly
            choices = passed + [b for b in choices if b not in passed]
            known += ("\nALREADY PASSED THIS SAME REQUEST HERE: %s. Pick it unless the request needs something it "
                      "cannot do." % ", ".join(passed))
            self.log("  [agent] already passed this same request here: %s" % ", ".join(passed))
        good = []
        if not passed:
            try:
                good = [b for b in comfy_recipes.never_missed(task, choices) if b not in failed]
            except Exception:
                good = []
            if len(good) >= len(choices) or self.asked_for(choices):
                good = []                   # nothing to put ahead, or the run asks for a model by name
            if good:
                # a model that has passed this kind of job here and never missed goes first, ahead of untried ones;
                # the others stay choices, and the run moves on to them if it keeps failing
                choices = good + [b for b in choices if b not in good]
                known += ("\nPASSED THIS KIND OF JOB HERE WITH NO MISSES: %s. Pick it unless the request needs "
                          "something it cannot do (a model never tried here has no such record)." % ", ".join(good))
                self.log("  [agent] passed this kind of job here with no misses, so it goes first: %s" % ", ".join(good))
        schema["properties"]["base_model"]["enum"] = choices or [""]
        try:
            measured = {m: s for m, s in comfy_recipes.timings(task).items() if m in choices}
        except Exception:
            measured = {}
        if measured:
            known += ("\nMEASURED ON THIS PC (seconds per output for this kind of job): "
                      + ", ".join("%s: about %d s" % (m, s) for m, s in sorted(measured.items(), key=lambda t: t[1]))
                      + ". When two models can both do the request well, pick the clearly faster one.")
        try:
            records = comfy_recipes.track_records(task, choices)
        except Exception:
            records = {}
        if records:
            known += ("\nHOW EACH MODEL HAS DONE HERE AT THIS KIND OF JOB (Conjure's own runs; a model not listed was "
                      "never tried): " + "; ".join("%s: %s" % kv for kv in records.items())
                      + ". These count every request of this kind of job, whatever it showed: judge from the requests "
                      "listed whether a model passed pictures like THIS one (the same subject, look and style)."
                      + ("" if good else " A model that passed only other subjects or another style has no record "
                                         "for this request."))
            self.log("  [agent] how each model has done here (told to the builder): "
                     + "; ".join("%s: %s" % kv for kv in records.items()))
        self.log("  [agent] base models to choose from: %s" % ", ".join(choices))
        self.choices = list(choices)         # the run tries the others when this one keeps failing
        told = ["%s: %s" % (b, makes[b]) for b in choices if makes.get(b)]
        if told:
            known += ("\nWHAT EACH MODEL'S PICTURES LOOK LIKE (from its most-liked pictures, or the web): "
                      + "; ".join(told) + ". When the request names a style, pick one whose pictures can have "
                      "it. When it names none, a model's style is no reason to pick or skip it.")
            self.log("  [agent] what each model's pictures look like (told to the builder): " + "; ".join(told))
        if unwired:
            known += ("\nINSTALLED BUT NO WORKING EXAMPLE YET (you would build the graph yourself): " + ", ".join(unwired)
                      + ".")
        r = self.ask(PLAN_TEXT.format(goal=self.goal, media=(self.media or "image or video, whichever the request needs").upper(),
                                      extra=("NOTES: " + self.extra) if self.extra else "",
                                      models=self.overview + known,
                                      examples=ex), schema)
        if not r:
            if not (self.media and choices):
                return
            r = {"base_model": choices[0], "requirements": [], "extra_stages": [], "negative_prompt_needed": False}
            self.log("  [agent] no plan from the model - starting from a %s example" % self.media)
        base = r.get("base_model", "")
        # start from a working graph that uses this base model (prefer the one with the fewest nodes: it is the cleanest)
        cands = sorted([(len(g), n) for n, g in self.examples.items() if base in main_models(g)
                        and (not self.media or graph_media(g) == self.media)],
                       key=lambda t: (bool(self.start_image) and not takes_picture(self.examples[t[1]]),
                                      bool(self.start_image) and self.media == "image" and not edits_picture(self.examples[t[1]]),
                                      not t[1].startswith("learned"), t[0]))
        try:
            book = comfy_recipes.load()
            told = comfy_recipes.advice(book, base)
            if not told and not cands and self.research_wiring:
                notes = self.research_wiring(base)      # how others wire this model, read online (kept for next time)
                if notes:
                    told = comfy_recipes.advice(comfy_recipes.load(), base)
            if told:
                self.extra = (self.extra + "\n" if self.extra else "") + told
                for line in told.splitlines():
                    self.log("  [agent] " + line)
        except Exception as e:
            self.log("  [agent] could not read the learned recipes: %s" % e)
        if base and self.speed_hint:
            try:
                fast = self.speed_hint(base)
            except Exception as e:
                fast = ""
                self.log("  [agent] could not look for speed LoRAs: %s" % e)
            if fast:
                self.extra = (self.extra + "\n" if self.extra else "") + fast
                for line in fast.splitlines():
                    self.log("  [agent] " + line)
        if not cands and base and base in unwired:
            name, ref = self.same_family_example(base)
            how = ("No working example uses %s, so build its graph yourself, step by step. Find the loader node that takes "
                   "this file with nodes_taking / search_nodes (a .gguf file loads with a GGUF loader node, a file in "
                   "diffusion_models with a diffusion-model loader, a checkpoint with a checkpoint loader). Find the text "
                   "encoder and VAE files made for this model family with list_models, and the text-encode node made for "
                   "it with search_nodes (an EDIT model has a text-encode node that also takes the picture; the user's "
                   "picture comes from a LoadImage node). Use node_info to see each node's inputs, then check_graph."
                   % base)
            if ref:
                how += (" ComfyUI's own example %r uses this model family - peek_example it and copy its wiring, with the "
                        "installed files." % name)
                self.examples.setdefault("reference: " + name, ref)
            self.extra = (self.extra + " " if self.extra else "") + how
            self.log("  [agent] %s has no working example: the builder wires it itself%s" % (
                base, (" (reference: ComfyUI's %r)" % name) if ref else ""))
        if cands and not self.g.nodes:
            def kind(n):            # same job as the best candidate: takes / edits the user's picture or not
                g = self.examples[n]
                return (bool(self.start_image) and takes_picture(g), bool(self.start_image) and edits_picture(g))
            first = self.pick_start([n for _, n in cands if kind(n) == kind(cands[0][1])])
            self._lock_next = True
            self._examples("load_example", first)
            self._lock_next = False
            self.log("  [agent] starting from the working graph %r" % first)
        self.reqs = [str(x) for x in r.get("requirements", [])][:8]
        self.stages = [str(x) for x in r.get("extra_stages", [])][:6]
        self.plan = "needs: %s\nbase model: %s\nextra stages to build: %s\nnegative prompt: %s" % (
            "; ".join(self.reqs) or "-", r.get("base_model", ""), "; ".join(self.stages) or "none",
            "yes" if r.get("negative_prompt_needed") else "no")
        self.log("  [agent] plan: %s" % self.plan.replace("\n", " | "))

    def fast_build(self):
        """Started from a working graph for this job, and the plan adds no stage: only the prompt text has to change,
        so it is written in ONE answer instead of a step-by-step build (each step of a large model takes a minute or
        more). Returns True when the graph then passes every check; otherwise the normal build carries on."""
        if not (self.g.nodes and self.locked and not self.stages and not self.problem and self.start_nodes
                and "FOLLOW THIS PLAN" not in (self.extra or "")):
            return False
        pos, neg = comfy_profile.prompt_nodes(self.g.nodes)
        if not pos:
            return False
        neg_now = str(self.g.nodes[neg[0][0]]["inputs"][neg[0][1]]) if neg else ""
        if not self.example_prompt:
            # an author's own prompt for this kind of job with this model (a template or your saved workflows): passed
            # on to the format checks after the build only - as the builder's example its subject leaks into the
            # prompt (another act, another room)
            self.author_example = self.author_prompt(self.g.nodes)
        styles = "\n".join("  %s: %s" % (k, v) for k, v in self.guides.items())
        # the format to copy: real prompts made with this exact model file (Civitai) beat the working graph's own
        # prompt, which may be one an earlier run wrote in the wrong format
        fmt = (self.example_prompt or str(self.g.nodes[pos[0][0]]["inputs"][pos[0][1]]))[:1500]
        fmt_from = "THE WORKING GRAPH'S OWN PROMPT"
        try:
            mains = main_models(self.g.nodes)
            entry = self.community(mains[0]) if self.community and mains else None
            prof = comfy_profile.community_profile(mains[0], entry) if entry else None
            if prof:
                ex = comfy_civitai.examples(entry, 2, keep=comfy_profile.typical(prof))
                if ex:
                    fmt = "\n---\n".join(ex)[:1500]
                    fmt_from = ("PROMPTS OTHER USERS WROTE FOR THIS EXACT MODEL FILE (its real prompt format: %s)"
                                % {"tags": "short tags", "sentences": "full descriptive sentences"}.get(prof.get("style"), "as shown"))
        except Exception:
            pass
        prof = self.profile or {}
        # the model's own documentation decides the format (its fields, markers and syntax such as dialogue tags);
        # the example prompts then only show what people write about, and may be in a looser format
        doc = prof.get("notes", "") if "web research" in prof.get("sources", []) else ""
        if doc:
            fmt_from += (" - an example only: where it differs from HOW TO PROMPT THIS MODEL above, follow the "
                         "documentation's format and syntax, not this example's")
        # the user's picture, as the vision model saw it: right under the request, not lost among the notes
        pic = re.search(r"THE USER'S PICTURE[^:\n]*\(as the vision model saw it\): [^\n]*", str(self.extra or ""))
        text = ("Write the prompt text for this request. The workflow is already built and works; only its prompt text "
                "changes.\nUSER REQUEST: %s\n%sMODEL: %s\n%sPROMPT STYLES (use the one for this model):\n%s\n"
                "%s (copy its FORMAT - layout, length, tags or sentences, sections - never its subject; "
                "tags for who or how many are in the picture, such as 1girl, 1boy, solo or 2girls, are subject, not "
                "format: write the ones THIS request's subjects need):\n%s\n"
                "%s%s%s\n"
                "Reply with JSON: positive = the prompt for THIS request in that format; negative = %s." % (
                    self.goal,
                    ("%s\nDescribe THIS picture's subject and place in the prompt (the same person, the same room), "
                     "never another one.\n" % pic.group(0).strip()) if pic else "",
                    ", ".join(main_models(self.g.nodes)),
                    ("HOW TO PROMPT THIS MODEL (its documentation) - write the prompt in exactly this format, using "
                     "its fields and markers for everything the request asks for (for example spoken words in its "
                     "dialogue syntax):\n%s\n" % comfy_profile.cut_guide(doc)) if doc else "",
                    styles, fmt_from, fmt,
                    ("Terms this model's prompt always needs at the start: %s\n" % ", ".join(prof["positive_required"]))
                    if prof.get("positive_required") else "",
                    ("Its current negative prompt: %s\n" % neg_now[:600]) if neg else "",
                    ("NOTES: " + self.extra[:3000]) if self.extra else "",
                    "a SHORT list (at most about 20 terms) of generic quality and defect terms only - no subject "
                    "words, no art styles (the request decides the style), nothing the request does not risk - or empty"
                    if neg else "an empty string (this graph has "
                    "no negative prompt)"))
        schema = {"type": "object", "additionalProperties": False, "required": ["positive", "negative"],
                  "properties": {"positive": {"type": "string", "maxLength": 3000},
                                 "negative": {"type": "string", "maxLength": 400}}}
        t0 = time.time()
        r = self.ask(text, schema)
        if not r or len(str(r.get("positive", "")).strip()) < 3:
            return False
        before = copy.deepcopy(self.g.nodes)
        for nid, f in pos:
            self.g.nodes[nid]["inputs"][f] = str(r["positive"]).strip()
        for nid, f in neg:
            self.g.nodes[nid]["inputs"][f] = str(r.get("negative") or "").strip()
        for note in comfy_profile.enforce(self.g.nodes, self.profile):
            self.log("  [agent] " + note)
        p = self.problems() + ["denoise lowered: " + n for n in self.noisy_denoise()]
        if p:
            self.g = Graph(before)
            self.log("  [agent] quick build (prompt only) did not pass its checks - building step by step: %s" % _short("; ".join(p), 0))
            return False
        self.done = True
        self.final_thought = "started from a working graph for this job; only the prompt text was written"
        self.log("  [agent] quick build: the working graph needed only its prompt text (%d s)" % (time.time() - t0))
        return True

    def run(self):
        fails, last = 0, None
        if not self.g.nodes: self.make_plan()
        try:
            self.load_profile()
            if self.profile and self.g.nodes:
                for note in comfy_profile.enforce(self.g.nodes, self.profile):
                    self.log("  [agent] " + note)
        except Exception as e:
            self.log("  [agent] could not build a prompting profile: %s" % e)
        try:
            quick = self.fast_build()
        except Exception as e:
            quick = False
            self.log("  [agent] quick build failed (%s) - building step by step" % e)
        for step in range(1, 0 if quick else self.max_steps + 1):
            self.step = step
            t_step = time.time()
            res = self.ask(self._prompt(step), STEP_SCHEMA)
            if not res or res.get("action") not in ACTIONS:
                fails += 1
                self.log("  [agent] %02d no usable answer from the model (%d)" % (step, fails))
                if fails >= 3:
                    if self.snapshot:
                        self.log("  [agent] model stopped answering - keeping the last graph that passed every check")
                        self.g = Graph(self.snapshot)
                        break
                    raise AgentError("the model stopped giving usable answers")
                continue
            fails = 0
            for k in ("class_type", "query", "node_id"):
                v = str(res.get(k) or "").strip()
                if v.startswith("{"):
                    # the whole step written into one field: take its parts from there
                    try:
                        inner = json.loads(v)
                    except ValueError:
                        inner = None
                    if isinstance(inner, dict):
                        res[k] = ""
                        for kk, vv in inner.items():
                            if kk in STEP_SCHEMA["properties"] and kk != "action" and not res.get(kk):
                                res[kk] = vv
            for k in ("class_type", "node_id", "query"):
                # a model that ran out of room in "thought" may go on thinking inside the next field
                # ('WeVisOneDetect"}I need to...'): keep only what comes before the spill
                v = str(res.get(k) or "")
                cut = re.split(r'"\s*[}\],]|\}\s*[A-Z]|\n', v)[0].strip().strip('"').strip()
                if cut != v.strip():
                    res[k] = cut
            if res.get("action") in ("add_node", "insert_node", "set_inputs", "delete_node", "load_example", "add_hires_pass"):
                self.edits += 1
            self.last_thought = str(res.get("thought") or "")
            key = json.dumps({k: res.get(k) for k in ("action", "query", "class_type", "node_id", "entries")}, sort_keys=True)
            try:
                obs = self._do(res)
            except Exception as e:      # a bug or odd input in one step must not end the whole build
                obs = "That step failed (%s: %s). Try a different action." % (type(e).__name__, e)
            if key == last: obs += "\n(You just did exactly this. Do something different.)"
            if self.pending:
                obs += "\nAUTO-FIXED by the system (do not redo these, they were wrong): " + "; ".join(dict.fromkeys(self.pending))
                self.pending = []
            last = key
            self.final_thought = str(res.get("thought", ""))
            detail = res.get("class_type") or res.get("query") or res.get("node_id") or ""
            lines = (obs or "").splitlines() or [""]
            head = lines[0] + (" " + lines[1].lstrip("- ") if lines[0].rstrip().endswith(":") and len(lines) > 1 else "")
            self.log("  [agent] %02d %s %s -> %s  (%d s)" % (step, res["action"], _short(detail, 0), _short(head, 0), time.time() - t_step))
            self.history.append("%d. %s(%s)\n   result: %s" % (step, res["action"], _short(
                json.dumps({k: v for k, v in res.items() if k not in ("thought", "action") and v not in ("", [], 0)}), 300), _short(obs, 1800)))
            if not self.done and self.g.nodes and not self.problems(final=False):
                self.snapshot = copy.deepcopy(self.g.nodes)
            if self.done: break
        if not self.done:
            p = self.problems()
            if p:
                if self.snapshot:
                    self.log("  [agent] out of steps with problems left - keeping the last graph that passed every check")
                    self.g = Graph(self.snapshot)
                else:
                    raise AgentError("ran out of steps with problems left: " + "; ".join(p[:4]))
        models = main_models(self.g.nodes)
        return {"workflow": self.g.nodes, "models": models, "option": " + ".join(models) or "custom",
                "why": self.final_thought, "steps": len(self.history), "example_prompt": self.example_prompt or getattr(self, "author_example", "")}
