#!/usr/bin/env python3
"""
comfy_fit.py - will a model file run on this computer, at full speed, before it is downloaded?

A base model (checkpoint, diffusion model, GGUF) must fit in the graphics card's memory with room to spare for the
picture being made: a model that spills over into system memory runs many times slower, so it is left out. A LoRA is
merged into the model it is used with and needs no room of its own. Formats this setup cannot load are left out (Apple
MLX / Core ML, ONNX, OpenVINO, TensorRT, a model split into several parts, GGUF without the ComfyUI-GGUF nodes, NVFP4
on a card older than RTX 50). There must also be room on the disk.

Standard library only. The card is read with nvidia-smi, or else from ComfyUI's own /system_stats (any card ComfyUI
runs on), and the memory a model can use from ComfyUI's own reports (its log file, or its /internal/logs page).
"""
import json, os, re, shutil, struct, subprocess, tempfile, time, urllib.parse, urllib.request

_LOG_CACHE = {}

HEADROOM_MB = 3072          # only used before ComfyUI has reported what it can use (see learned_budget)
SERVER_LOG = ""             # ComfyUI's output, where it reports the memory it can use for model weights
SERVER_URL = ""             # a running ComfyUI (e.g. http://127.0.0.1:8188): its card and its log, for any setup
DISK_SPARE_MB = 2048        # disk space left over after a download

FOREIGN = re.compile(r"(^|[^a-z])(mlx|mflux|coreml|onnx|openvino|tensorrt|trt|engine|ncnn|tflite|mnn)([^a-z]|$)", re.I)
SHARD = re.compile(r"-\d{4,5}-of-\d{4,5}\.", re.I)
NOT_A_MODEL = re.compile(r"(^|[^a-z])(vae|clip|t5|t5xxl|umt5|text_?encoder|mmproj|tokenizer|vision)([^a-z]|$)", re.I)
BASE_KINDS = {"Checkpoint", "DiffusionModel"}
BASE_FOLDERS = {"checkpoints", "diffusion_models", "unet"}

# Tensor-name endings plain ComfyUI loads (its own fp8/int8/nvfp4 formats included). A model whose tensors mostly end
# in something else (DFloat11 split_positions, W4A8 codebooks, SVDQuant qweight...) needs extra nodes to load.
KNOWN_TENSORS = {"weight", "bias", "weight_scale", "weight_scale_2", "input_scale", "scale_weight", "scale_input",
                 "comfy_quant", "alpha", "gamma", "beta", "in_proj_bias", "in_proj_weight", "modulation", "A_log",
                 "dt_bias", "scale_shift_table", "freqs_cis", "running_mean", "running_var", "num_batches_tracked",
                 "pos_embed", "inv_freq", "scale", "scale1", "scale2", "lambda1", "filter", "embedding", "norm"}

_HW = {}


def hardware(refresh=False):
    """{"gpu", "vram_mb", "cc" (compute capability, e.g. 12.0)}; empty values when nvidia-smi cannot be read."""
    if _HW and not refresh:
        return dict(_HW)
    hw = {"gpu": "", "vram_mb": None, "cc": None}
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            name, mem, cc = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")][:3]
            hw = {"gpu": name, "vram_mb": int(float(mem)), "cc": float(cc)}
        except Exception:
            pass
    if not hw["vram_mb"] and SERVER_URL:
        try:                                            # AMD, Intel, Apple...: ask ComfyUI which device it uses
            with urllib.request.urlopen(SERVER_URL.rstrip("/") + "/system_stats", timeout=10) as r:
                dev = (json.loads(r.read()).get("devices") or [{}])[0]
            if dev.get("vram_total") and dev.get("type") != "cpu":
                hw.update(gpu=str(dev.get("name") or ""), vram_mb=int(dev["vram_total"] / 1048576))
        except Exception:
            pass
    if not hw["vram_mb"]:
        return hw                                       # not cached: ComfyUI may be up next time
    _HW.clear()
    _HW.update(hw)
    return dict(hw)


def learned_budget(log_path=None, last=40):
    """The memory ComfyUI itself says it can use for model weights on this computer, from its own reports
    ("loaded completely; 13158.87 MB usable ..."): the middle value of its most recent reports, or None.
    ComfyUI works this out from the card's free memory minus what it needs to make the picture, so it is the real
    room a model has before it spills over into system memory."""
    path = log_path or SERVER_LOG
    text = ""
    if path and os.path.isfile(path):
        try:
            with open(path, "rb") as f:
                f.seek(max(0, os.path.getsize(path) - (8 << 20)))          # the last 8 MB are plenty
                text = f.read().decode("utf-8", "replace")
        except OSError:
            pass
    pat = re.compile(r"loaded (?:completely|partially); ([\d.]+) MB usable")
    vals = [float(v) for v in pat.findall(text)]
    if len(vals) < 3 and SERVER_URL and not log_path:
        # a ComfyUI started by someone else (ComfyUI Desktop, a portable install...): its log over its own web address
        if time.time() - _LOG_CACHE.get("t", 0) > 60:
            _LOG_CACHE.update(t=time.time(), vals=[])
            try:
                with urllib.request.urlopen(SERVER_URL.rstrip("/") + "/internal/logs/raw", timeout=10) as r:
                    entries = json.loads(r.read()).get("entries") or []
                _LOG_CACHE["vals"] = [float(v) for e in entries for v in pat.findall(str(e.get("m", "")))]
            except Exception:
                pass
        vals += _LOG_CACHE.get("vals", [])
    vals = sorted(vals[-last:])
    return int(vals[len(vals) // 2]) if len(vals) >= 3 else None


def budget_mb(hw=None, headroom=None):
    """The largest base model that runs entirely in the card's memory (None when the card is unknown):
    what ComfyUI reported it can use, or else the card's memory minus a fixed allowance for the picture."""
    if headroom is None:
        seen = learned_budget()
        if seen:
            return seen
    hw = hw or hardware()
    if not hw.get("vram_mb"):
        return None
    return hw["vram_mb"] - (HEADROOM_MB if headroom is None else headroom)


SPILL_SHARE = 0.5          # at most this share of a base model may run from system memory instead of the card
SPILL_SPARE_MB = 16384     # system memory left over after the spilled part (the system, LM Studio, the rest of ComfyUI)


def system_memory_mb():
    """The computer's total memory in MB, or None."""
    try:
        if os.name == "nt":
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _Mem()
            m.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.ullTotalPhys // 1048576)
            return None
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 1048576)
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10).stdout
        return int(out.strip()) // 1048576 if out.strip().isdigit() else None
    except Exception:
        return None


def spill_mb(size_mb, hw=None, headroom=None):
    """How much of a base model of this size would run from system memory instead of the card (0 when it fits, None
    when the card is unknown). ComfyUI keeps such a part in system memory and moves it in for each step: slower (on
    the order of 1.5 to 3 times per step), but it runs - unlike a part that does not fit in system memory either."""
    room = budget_mb(hw, headroom)
    if not room:
        return None
    return max(0, int(size_mb or 0) - room)


def spill_note(size_mb, hw=None, headroom=None):
    """A note for a model that will partly run from system memory, or ""."""
    over = spill_mb(size_mb, hw, headroom)
    if not over:
        return ""
    return ("about %.1f GB of it will not fit on the graphics card and runs from system memory: each step is slower "
            "(roughly 1.5 to 3 times), though a model made for fewer steps can still be quick" % (over / 1024.0))


def disk_free_mb(folder):
    """Free space on the drive a folder is on (its nearest existing parent), or None."""
    p = os.path.abspath(folder or ".")
    while p and not os.path.isdir(p):
        parent = os.path.dirname(p)
        if parent == p:
            return None
        p = parent
    try:
        return shutil.disk_usage(p).free // 1048576
    except OSError:
        return None


def format_problem(name, loaders=()):
    """Why this file's format cannot be loaded here, or "" when it can."""
    n = os.path.basename(str(name or ""))
    low = n.lower()
    if FOREIGN.search(str(name or "")):
        return "%s is in a format for other software (Apple MLX/Core ML, ONNX, TensorRT...), not ComfyUI" % n
    if SHARD.search(low):
        return "%s is one part of a model split into several files" % n
    if not low.endswith((".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".sft")):
        return "%s is not a model file ComfyUI loads" % n
    if re.search(r"nunchaku|svdq", str(name or ""), re.I):
        return "%s is a Nunchaku (SVDQuant) file, which needs the Nunchaku nodes and its own loader" % n
    if low.endswith(".gguf") and loaders and not any("gguf" in str(c).lower() for c in loaders):
        return "%s is a GGUF file and the ComfyUI-GGUF nodes are not installed" % n
    if "nvfp4" in low or re.search(r"(^|[^a-z])fp4([^a-z]|$)", low):
        cc = hardware().get("cc")
        if cc is not None and cc < 10.0:
            return "%s uses NVFP4, which needs an RTX 50-series (Blackwell) card" % n
    return ""


def problem(name, size_mb, kind, folder="", loaders=(), hw=None, headroom=None):
    """Why a model file would not run well here (format, too big for the card's memory, no room on the disk),
    or "" when it fits. kind: "LORA", "Checkpoint" or "DiffusionModel" (others are only checked for format/disk)."""
    why = format_problem(name, loaders)
    if why:
        return why
    size = int(size_mb or 0)
    room = budget_mb(hw, headroom)
    if kind in BASE_KINDS and room and size > room:
        total = (hw or hardware()).get("vram_mb")
        ram = system_memory_mb()
        over = size - room
        if not (ram and over <= SPILL_SHARE * size and over + SPILL_SPARE_MB <= ram):
            return "%s needs about %d MB of graphics memory and ComfyUI can use %d MB%s for a model, and %s - " \
                   "it would spill into system memory and run very slowly" % (
                       os.path.basename(str(name)), size, room, (" of this card's %d MB" % total) if total else "",
                       "the computer's memory could not be read" if not ram else
                       "more than half of it would have to run from system memory" if over > SPILL_SHARE * size else
                       "the %d MB left over would not fit in the computer's %d MB of memory" % (over, ram))
    if folder and size:
        free = disk_free_mb(folder)
        if free is not None and size + DISK_SPARE_MB > free:
            return "%s is %d MB and the drive has only %d MB free" % (os.path.basename(str(name)), size, free)
    return ""


def kind_of_folder(folder):
    """"DiffusionModel"/"Checkpoint" for a base-model folder, "" otherwise."""
    last = os.path.basename(os.path.normpath(str(folder or ""))).lower()
    if last == "checkpoints":
        return "Checkpoint"
    return "DiffusionModel" if last in ("diffusion_models", "unet") else ""


LAST_ERROR = {"code": None}


class _SignInStaysOnSite(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but send a sign-in key only to the site it is for. Civitai answers a download with a
    redirect to its file storage at a signed address: a key sent along there too is refused ("Bad Request: only one
    auth mechanism allowed"), and the storage has no business seeing it anyway."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).netloc.lower() != \
                urllib.parse.urlparse(req.full_url).netloc.lower():
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_SignInStaysOnSite)


def open_url(req, timeout=60):
    """urllib.request.urlopen, but a sign-in key never follows a redirect to another site."""
    return _OPENER.open(req, timeout=timeout)


def header_problem(url, name, want_arch=""):
    """Why a model file on the web is not a base model plain ComfyUI loads (from its header only), or ""."""
    if re.search(r"control.?net|ip.?adapter", str(name), re.I):
        return "%s is a ControlNet / IP-Adapter, not a model that makes pictures" % name
    head = remote_header(url, name)
    if not head and LAST_ERROR.get("code") in (401, 403) and signed_in(url):
        return ("the site refused %s even with your sign-in (on Civitai: early access, unlocked with Buzz, or the "
                "creator allows only online use)" % name)
    if not head and LAST_ERROR.get("code") in (401, 403):
        return ("the site only lets signed-in accounts download %s (add a Civitai API key or Hugging Face token in "
                "the window's Settings > Downloads, or set a CIVITAI_TOKEN or HF_TOKEN environment variable, to include "
                "such files)" % name)
    if not head:
        return "could not read %s's header to confirm what it is" % name
    if head.get("svdq"):
        return "%s is a Nunchaku file, which needs its own loader" % name
    if head.get("unusual"):
        return "%s stores its weights in a way plain ComfyUI does not load (%s)" % (name, ", ".join(head["unusual"][:3]))
    if head.get("kind") != "diffusion":
        return "%s is %s, not a model that makes pictures" % (name, {"vae": "a VAE", "text_encoder": "a text encoder",
                                                                      "lora": "a LoRA"}.get(head.get("kind"), "a file of an unknown kind"))
    if want_arch and head.get("arch") != want_arch:
        return "%s is %s, not %s" % (name, head.get("arch") or "an unknown kind", want_arch)
    return ""


def signed_in(url):
    """Whether a sign-in key is known for this site (one the downloads send along)."""
    host = urllib.parse.urlparse(url).netloc.lower()
    if host.endswith("huggingface.co"):
        return bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if host.endswith("civitai.com"):
        return bool(os.environ.get("CIVITAI_TOKEN") or os.environ.get("CIVITAI_API_KEY"))
    return False


def _fetch(url, start, end, out):
    headers = {"User-Agent": "Conjure/1.0 (model check)", "Range": "bytes=%d-%d" % (start, end)}
    host = urllib.parse.urlparse(url).netloc.lower()
    # the same sign-ins the downloader uses, each sent only to its own site
    hf = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    civ = os.environ.get("CIVITAI_TOKEN") or os.environ.get("CIVITAI_API_KEY")
    if hf and host.endswith("huggingface.co"):
        headers["Authorization"] = "Bearer " + hf
    elif civ and host.endswith("civitai.com"):
        headers["Authorization"] = "Bearer " + civ
    req = urllib.request.Request(url, headers=headers)
    with open_url(req, timeout=60) as r:
        data = r.read(end - start + 1)
    out.write(data)
    return len(data)


def remote_header(url, name):
    """What a model file on the web is, read from its header only (a few MB, never the whole file):
    {"arch", "kind", "svdq"} as comfy_models.inspect gives them, or None when it cannot be read."""
    import comfy_models
    ext = os.path.splitext(name)[1].lower()
    if ext not in (".safetensors", ".gguf", ".sft"):
        return None
    LAST_ERROR["code"] = None
    fd, tmp = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as out:
            got = _fetch(url, 0, (8 << 20) - 1, out)
        if ext != ".gguf":
            with open(tmp, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
            if n > 100_000_000:
                return None
            if 8 + n > got:                              # a header larger than the first 8 MB: fetch the rest of it
                with open(tmp, "ab") as out:
                    _fetch(url, got, 8 + n - 1, out)
        info = dict(comfy_models.inspect(tmp, remember=False))
        info["svdq"] = False
        if ext != ".gguf":
            with open(tmp, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                keys = list(json.loads(f.read(n)))
            info["svdq"] = any(k.endswith((".qweight", ".wscales", ".smooth_factor", ".wtscale")) for k in keys)
            ends = {}
            for k in keys:
                if "." in k and ".comfy_" not in k:          # ComfyUI's own entries (comfy_quant, comfy_attention)
                    e = k.rsplit(".", 1)[1]
                    ends[e] = ends.get(e, 0) + 1
            info["unusual"] = sorted(e for e, c in ends.items() if c >= 20 and e not in KNOWN_TENSORS)
        return info
    except Exception as e:
        LAST_ERROR["code"] = getattr(e, "code", None)
        return None
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
