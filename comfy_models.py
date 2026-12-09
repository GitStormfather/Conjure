#!/usr/bin/env python3
"""
comfy_models.py - what model files are installed, where, and what they are.

Every file ComfyUI can load shows up in /object_info as an option of some loader input, with its path relative to
that model folder (for example "Some Family\\my_style_lora.safetensors" for a LoRA in a subfolder). This module
indexes all of them, so a file is never reported missing just because it sits in a subfolder, was written with the
other kind of slash, or was put in the wrong loader by the builder.

It also reads a model file's own header (safetensors / GGUF, a few KB, never the weights) to tell what architecture it
is and whether a checkpoint really contains its own text encoder and VAE. File names are only a fallback.
"""
import json, os, re, struct

FILE_RE = re.compile(r"\.(safetensors|ckpt|pt|pth|gguf|bin|onnx|sft|pkl)$", re.I)

# model folders ComfyUI knows (set by the judge loop from /internal/folder_paths): {"loras": [paths], ...}
FOLDERS = {}


def norm(name):
    """Comparable spelling of a model file name: forward slashes, lower case."""
    return re.sub(r"[\\/]+", "/", str(name or "")).strip().strip("/").lower()


def base(name):
    return norm(name).rsplit("/", 1)[-1]


def _spec_options(spec):
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    if len(spec) > 1 and isinstance(spec[1], dict) and isinstance(spec[1].get("options"), list):
        return spec[1]["options"]
    return None


def file_fields(info):
    """{(class, field): [file options]} for every loader input whose options are model files."""
    out = {}
    for cls, meta in (info or {}).items():
        for sec in ("required", "optional"):
            for field, spec in ((meta.get("input") or {}).get(sec) or {}).items():
                opts = _spec_options(spec)
                if opts and any(isinstance(o, str) and FILE_RE.search(o) for o in opts):
                    out[(cls, field)] = [o for o in opts if isinstance(o, str)]
                elif opts == [] and EMPTY_FILE_FIELD.search(field) and re.search(r"Load|Model|Lora|Checkpoint", cls):
                    out[(cls, field)] = []          # a model folder with nothing in it yet (a new computer)
    return out


# loader inputs that list model files, recognised by name when their folder is still empty
EMPTY_FILE_FIELD = re.compile(r"(^|_)(ckpt|unet|vae|clip|lora|model|control_net|upscale_model|style_model|gligen|"
                              r"audio_encoder|text_encoder)(_name)?(\d*)$|_name$", re.I)


class Index:
    """Every installed model file: which loader inputs list it, and the exact spelling each one expects."""

    def __init__(self, info, folders=None):
        self.fields = file_fields(info)
        self.by_base = {}
        for (cls, field), opts in self.fields.items():
            for o in opts:
                self.by_base.setdefault(base(o), []).append((cls, field, o))
        # files on disk in ComfyUI's model folders that no loaded node lists (still installed: never ask to download them)
        self.on_disk = {}
        for key, paths in (folders if folders is not None else FOLDERS).items():
            for root in paths or []:
                if not os.path.isdir(root):
                    continue
                for dp, dirs, files in os.walk(root):
                    dirs[:] = [d for d in dirs if not d.startswith(".")]
                    if dp.count(os.sep) - root.count(os.sep) > 4:
                        dirs[:] = []
                    for f in files:
                        if FILE_RE.search(f):
                            rel = os.path.relpath(os.path.join(dp, f), root)
                            self.on_disk.setdefault(base(f), []).append((key, rel, os.path.join(dp, f)))

    def resolve(self, name, options):
        """The spelling in options that is this file: exact, same path with other slashes/case, or the same file name in a
        subfolder (only when exactly one option has that file name). None if it is not one of the options."""
        if name in options:
            return name
        n = norm(name)
        for o in options:
            if isinstance(o, str) and norm(o) == n:
                return o
        b = base(name)
        hits = [o for o in options if isinstance(o, str) and base(o) == b]
        if len(hits) == 1:
            return hits[0]
        # the extension left off
        if not FILE_RE.search(b):
            hits = [o for o in options if isinstance(o, str) and re.sub(FILE_RE, "", base(o)) == b]
            if len(hits) == 1:
                return hits[0]
        return None

    def where(self, name):
        """[(class, field, spelling)] of every loader input that lists this file (any subfolder)."""
        return list(self.by_base.get(base(name), []))

    def disk(self, name):
        """[(folder key, relative path, full path)] of copies on disk, listed by a node or not."""
        return list(self.on_disk.get(base(name), []))

    def installed(self, name):
        return bool(self.where(name) or self.disk(name))

    def similar(self, name, cutoff=0.6):
        """[(installed file, [(class, field), ...])] whose names are close to a file that is NOT installed: a small
        model often half-remembers a real file name, and asking the user to download a made-up one helps nobody."""
        import difflib
        want = re.sub(FILE_RE, "", base(name)).lower()
        words = set(re.findall(r"[a-z]{3,}", want))
        out = []
        for b, hits in list(self.by_base.items()) + [(k, []) for k in self.on_disk if k not in self.by_base]:
            stem = re.sub(FILE_RE, "", b).lower()
            ratio = difflib.SequenceMatcher(None, want, stem).ratio()
            shared = words & set(re.findall(r"[a-z]{3,}", stem))
            if ratio >= cutoff or len(shared) >= 3:
                spelled = hits[0][2] if hits else b
                out.append((ratio + 0.1 * len(shared), spelled, sorted({(c, f) for c, f, _ in hits})))
        return [(s, where) for _, s, where in sorted(out, reverse=True)[:3]]

    def path(self, name, folder_keys=()):
        """Full path of an installed file, or None."""
        hits = self.disk(name)
        for key, rel, full in hits:
            if (not folder_keys or key in folder_keys) and norm(rel) == norm(name):
                return full
        for key, rel, full in hits:
            if not folder_keys or key in folder_keys:
                return full
        return hits[0][2] if hits else None


# ----------------------------- what a file is --------------------------------
_HDR = {}


def _safetensors_keys(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 200_000_000:
            return None
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {}) or {}
    return meta, {k: (v.get("shape") or []) for k, v in h.items() if isinstance(v, dict)}


def _gguf_arch(path):
    """general.architecture from a GGUF header, or ''."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return ""
        version = struct.unpack("<I", f.read(4))[0]
        if version < 2:
            return ""
        tensors = struct.unpack("<Q", f.read(8))[0]
        kv = struct.unpack("<Q", f.read(8))[0]

        def rstr():
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", "replace")
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t in sizes:
                f.read(sizes[t])
            elif t == 8:
                rstr()
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                for _ in range(cnt):
                    skip(et)
        for _ in range(min(kv, 256)):
            key = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            if key == "general.architecture" and t == 8:
                return rstr()
            skip(t)
        if kv > 256:
            return ""
        # no architecture written (many picture-model GGUFs): tell it from the tensor names, as for .safetensors
        names = []
        for _ in range(min(tensors, 4000)):
            names.append(_PREFIX.sub("", rstr()))
            dims = struct.unpack("<I", f.read(4))[0]
            f.read(8 * dims + 4 + 8)                # shape, type, offset
        for arch, pats in ARCH_KEYS:
            if all(any(re.search(p, k) for k in names) for p in pats):
                return arch
        if any(k.startswith(("blk.", "token_embd", "enc.blk.")) for k in names):
            return "llama"                          # a language (text encoder) model
    return ""


# header key patterns -> architecture (prefixes such as model.diffusion_model. are removed first)
ARCH_KEYS = [
    ("wan", (r"^patch_embedding\.", r"^blocks\.\d+\.cross_attn\.")),
    ("hunyuan_video", (r"^txt_in\.individual_token_refiner", r"^double_blocks\.")),
    ("ltxv", (r"^adaln_single\.", r"^patchify_proj\.")),
    ("chroma", (r"^distilled_guidance_layer\.",)),
    ("flux", (r"^double_blocks\.\d+\.img_attn", r"^single_blocks\.")),
    ("qwen_image", (r"^transformer_blocks\.\d+\.img_mod", r"^txt_norm\.")),
    ("qwen_image", (r"^txt_in\.text_norm\.", r"^transformer_blocks\.\d+\.img_mlp\.")),     # Qwen Image 2.x
    ("zimage", (r"^context_refiner\.", r"^noise_refiner\.")),
    ("sd3", (r"^joint_blocks\.\d+\.",)),
    ("sdxl", (r"^label_emb\.", r"^input_blocks\.")),
    ("sd15", (r"^input_blocks\.",)),
]
# file-name fallbacks (also used for files that are not installed, e.g. a template's model)
ARCH_NAMES = [
    ("minimax_h3", r"minimax.?h3|\bmm.?h3\b|(^|[^a-z])h3[_\-. ]|pika.?h3"),
    ("wan", r"wan[\d_.\- ]?2|wan.?video|\bwan\b"),
    ("hunyuan_video", r"hunyuan.?video"),
    ("ltxv", r"\bltx"),
    ("chroma", r"chroma"),
    ("qwen_image", r"qwen.?image"),
    ("zimage", r"z.?image|(^|[^a-z])zit([^a-z]|$)"),
    ("flux", r"flux"),
    ("sdxl", r"sd.?xl|pony|illustrious|noob|animagine"),
    ("sd15", r"sd.?1[._]?5|v1-5"),
]
VIDEO_ARCHES = {"wan", "hunyuan_video", "ltxv", "minimax_h3"}
_PREFIX = re.compile(r"^(model\.diffusion_model\.|diffusion_model\.|model\.|transformer\.|net\.)")


def arch_from_name(name):
    n = base(name)
    for arch, pat in ARCH_NAMES:
        if re.search(pat, n, re.I):
            return arch
    return ""


def inspect(path):
    """{"arch": str, "has_clip": bool|None, "has_vae": bool|None, "kind": "diffusion"|"text_encoder"|"vae"|"lora"|""}
    from the file's header. Values are None/"" where the header does not say (unreadable files fall back to the name)."""
    if not path or not os.path.isfile(path):
        return {"arch": "", "has_clip": None, "has_vae": None, "kind": ""}
    key = (path, os.path.getmtime(path))
    if key in _HDR:
        return _HDR[key]
    out = {"arch": "", "has_clip": None, "has_vae": None, "kind": ""}
    try:
        low = path.lower()
        if low.endswith(".gguf"):
            a = _gguf_arch(path)
            out["arch"] = {"lumina2": "zimage", "hyvid": "hunyuan_video", "sd1": "sd15"}.get(a, a)
            out["kind"] = "" if not out["arch"] else "diffusion" if out["arch"] not in (
                "t5", "t5encoder", "llama", "qwen2", "qwen3", "qwen2vl", "qwen3vl", "gemma2", "gemma3", "umt5") else "text_encoder"
            out["has_clip"] = out["has_vae"] = False
        elif low.endswith((".safetensors", ".sft")):
            got = _safetensors_keys(path)
            if got:
                _meta, shapes = got
                keys = list(shapes)
                out["has_clip"] = any(k.startswith(("cond_stage_model.", "conditioner.", "text_encoders.", "text_encoder.")) for k in keys)
                out["has_vae"] = any(k.startswith(("first_stage_model.", "vae.")) for k in keys)
                if any("lora_down" in k or "lora_A" in k or ".lora." in k for k in keys[:400]):
                    out["kind"] = "lora"
                stripped = [_PREFIX.sub("", k) for k in keys]
                for arch, pats in ARCH_KEYS:
                    if all(any(re.search(p, k) for k in stripped) for p in pats):
                        out["arch"] = arch
                        break
                if not out["kind"]:
                    if out["arch"]:
                        out["kind"] = "diffusion"
                    elif any(k.startswith(("encoder.block.", "model.layers.", "text_model.encoder.", "language_model.", "model.language_model.")) for k in keys):
                        out["kind"] = "text_encoder"
                    elif any(k.startswith(("decoder.conv_in", "decoder.up", "encoder.conv_in", "decoder.head")) for k in keys):
                        out["kind"] = "vae"
    except Exception:
        pass
    _HDR[key] = out
    return out


def arch_of(name, path=None):
    """Architecture of a model file: from its header when readable, else from its name."""
    a = inspect(path).get("arch") if path else ""
    return a or arch_from_name(name)


def is_video_arch(arch):
    return arch in VIDEO_ARCHES
