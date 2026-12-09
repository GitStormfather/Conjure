#!/usr/bin/env python3
"""
comfy_hf.py - LoRAs on Hugging Face, and the safety check every model download goes through.

Hugging Face scans every file it hosts (Protect AI, JFrog, a virus scanner and a pickle-import scanner) and marks it
"safe", "caution" or "unsafe". This module only ever offers or allows a file that Hugging Face marks "safe", from a
repository whose scans are finished and where NO file has any finding. A file marked caution or unsafe, one not scanned
yet, a gated or private repository: all are left out. The SHA-256 of the scanned file is passed on, so the downloader
can prove the file it got is the one that was scanned.

safe_to_download(url) applies the same idea to any address: Hugging Face (scan must say safe), Civitai (its pickle and
virus scans must both say Success), anywhere else only formats that cannot run code when loaded (.safetensors, .gguf).

Only search words and base-model names are sent. Standard library only.
"""
import json, os, re, urllib.parse, urllib.request
import comfy_fit

API = "https://huggingface.co/api"
SAFE_FORMATS = (".safetensors", ".gguf")          # formats that hold numbers only and cannot run code when loaded
GENERIC = {"pytorch_lora_weights", "adapter_model", "lora", "model", "diffusion_pytorch_model", "lora_weights"}

# Civitai's base-model name -> the Hugging Face repositories LoRAs for it name as their base model.
# Add your own in the settings as "hf_bases": {"Civitai name": ["owner/repo", ...]}.
HF_BASES = {
    "Qwen 2.1": ["Qwen/Qwen-Image-2.1"],
    "Qwen 2": ["Qwen/Qwen-Image-2.1"],                  # Civitai's name for the Qwen Image 2.1 file itself
    "Qwen": ["Qwen/Qwen-Image", "Qwen/Qwen-Image-2512", "Qwen/Qwen-Image-Edit-2511", "Qwen/Qwen-Image-Edit-2509",
             "Qwen/Qwen-Image-Edit"],
    "Flux.1 D": ["black-forest-labs/FLUX.1-dev"],
    "Flux.1 Kontext": ["black-forest-labs/FLUX.1-Kontext-dev"],
    "Flux.2 D": ["black-forest-labs/FLUX.2-dev"],
    "SDXL 1.0": ["stabilityai/stable-diffusion-xl-base-1.0"],
    "SD 1.5": ["stable-diffusion-v1-5/stable-diffusion-v1-5", "runwayml/stable-diffusion-v1-5"],
    "Chroma": ["lodestones/Chroma", "lodestones/Chroma1-HD"],
    "ZImageTurbo": ["Tongyi-MAI/Z-Image-Turbo"],
    "ZImageBase": ["Tongyi-MAI/Z-Image"],
    "Illustrious": ["OnomaAIResearch/Illustrious-xl-early-release-v0"],
    "Wan Video": ["Wan-AI/Wan2.1-T2V-14B"],
    "Wan Video 2.2 T2V-A14B": ["Wan-AI/Wan2.2-T2V-A14B"],
    "MiniMax H3": ["MiniMaxAI/MiniMax-H3", "Comfy-Org/MiniMax-H3"],
}


def _get(url, data=None):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "Conjure/1.0 (model search)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def bases_for(base_model, extra=None):
    """Hugging Face base repositories for a Civitai base-model name ([] when unknown)."""
    table = dict(HF_BASES, **(extra or {}))
    if base_model in table:
        return list(table[base_model])
    for k, v in table.items():                      # "Wan Video 14B t2v" -> "Wan Video"
        if base_model and base_model.lower().startswith(k.lower()):
            return list(v)
    return []


def repo_status(repo):
    """(ok, reason): the repository is public, not gated, fully scanned, and no file in it has any finding."""
    try:
        d = _get("%s/models/%s?securityStatus=true" % (API, repo))
    except Exception as e:
        return False, "could not read its security scan (%s)" % e
    if d.get("private") or d.get("disabled"):
        return False, "private or disabled"
    if d.get("gated"):
        return False, "gated (needs a sign-in)"
    s = d.get("securityRepoStatus") or {}
    if not s.get("scansDone"):
        return False, "Hugging Face has not finished scanning it"
    bad = s.get("filesWithIssues") or []
    if bad:
        return False, "Hugging Face flags %d file(s) in it (%s)" % (
            len(bad), ", ".join("%s: %s" % (b.get("path"), b.get("level")) for b in bad[:3]))
    return True, ""


def files_status(repo, paths, rev="main"):
    """{path: {"status", "sha256", "size"}} for files of a repository, as Hugging Face's scanners see them."""
    body = urllib.parse.urlencode([("paths", p) for p in paths] + [("expand", "true")]).encode()
    out = {}
    for f in _get("%s/models/%s/paths-info/%s" % (API, repo, urllib.parse.quote(rev, safe="")), body):
        sec = f.get("securityFileStatus") or {}
        out[f.get("path")] = {"status": sec.get("status") or "unscanned", "sha256": (f.get("lfs") or {}).get("oid"),
                              "size": (f.get("lfs") or {}).get("size") or f.get("size") or 0}
    return out


def _about(repo):
    """The first lines of the model card, as plain text."""
    try:
        req = urllib.request.Request("https://huggingface.co/%s/raw/main/README.md" % repo,
                                     headers={"User-Agent": "Conjure/1.0 (model search)"})
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read(20000).decode("utf-8", "replace")
    except Exception:
        return ""
    text = re.sub(r"^---.*?\n---\s*", "", text, flags=re.S)                  # the metadata block
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)|<[^>]+>|```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return " ".join(re.sub(r"[#*_>|`-]+", " ", text).split())[:400]


def _save_name(repo, path):
    base = os.path.basename(path)
    stem = os.path.splitext(base)[0]
    if stem.lower() in GENERIC:                      # pytorch_lora_weights.safetensors says nothing - name it by repo
        return re.sub(r"[^\w.-]+", "_", repo.split("/")[-1]) + os.path.splitext(base)[1]
    return base


def search(query, base_model, limit=6, extra_bases=None, log=print):
    """LoRAs on Hugging Face for one Civitai base-model name, in the same shape as comfy_civitai.search, plus
    "sha256" and "source". Only files Hugging Face marks safe, from fully scanned repositories with no findings."""
    repos = bases_for(base_model, extra_bases)
    if not repos:
        return []
    found, seen = [], set()
    for base in repos:
        params = [("search", query), ("filter", "base_model:adapter:" + base), ("sort", "downloads"),
                  ("limit", str(limit)), ("full", "true")]
        try:
            items = _get("%s/models?%s" % (API, urllib.parse.urlencode(params)))
        except Exception as e:
            log("  Hugging Face search failed (%s): %s" % (query, e))
            continue
        for m in items:
            if m["id"] not in seen:
                seen.add(m["id"])
                found.append(m)
    found.sort(key=lambda m: -(m.get("downloads") or 0))
    out, skipped, shas = [], [], set()
    for m in found[:limit]:
        repo = m["id"]
        ok, why = repo_status(repo)
        if not ok:
            skipped.append("%s (%s)" % (repo, why))
            continue
        files = [s["rfilename"] for s in m.get("siblings") or [] if s["rfilename"].lower().endswith(".safetensors")
                 and not comfy_fit.format_problem(s["rfilename"])]
        if not files:
            continue
        try:
            st = files_status(repo, files[:20], m.get("sha") or "main")
        except Exception as e:
            skipped.append("%s (could not read its file scans: %s)" % (repo, e))
            continue
        safe = [p for p in files if (st.get(p) or {}).get("status") == "safe" and (st.get(p) or {}).get("sha256")]
        if not safe:
            skipped.append("%s (no file marked safe)" % repo)
            continue
        # one file per repository: top level before subfolders, a ComfyUI-format file before others
        path = sorted(safe, key=lambda p: ("/" in p, "comfy" not in p.lower(), len(p)))[0]
        card = m.get("cardData") or {}
        trig = card.get("instance_prompt") or []
        trig = [trig] if isinstance(trig, str) else [t for t in trig if isinstance(t, str)]
        rev = m.get("sha") or "main"
        if st[path]["sha256"] in shas:              # the same file re-uploaded under another name
            continue
        shas.add(st[path]["sha256"])
        out.append({"name": repo, "kind": "LORA", "base_model": base_model, "file": _save_name(repo, path),
                    "size_mb": round(st[path]["size"] / 1048576),
                    "url": "https://huggingface.co/" + repo,
                    "download": "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, urllib.parse.quote(path)),
                    "downloads": m.get("downloads") or 0,
                    "tags": [t for t in m.get("tags") or [] if ":" not in t][:8],
                    "about": _about(repo), "trigger_words": trig[:6],
                    "sha256": st[path]["sha256"], "source": "Hugging Face"})
    if skipped:
        log("  Hugging Face: left out %d repo(s) that are not clearly safe: %s" % (len(skipped), "; ".join(skipped[:4])))
    return out


# Model families Civitai knows that have no Hugging Face base listed above (only searched on Civitai).
CIVITAI_ONLY = ["Pony", "NoobAI"]


def families(kind, extra_bases=None):
    """The model families that can make this kind of result ("image", "edit" or "video"), by their Civitai names, one
    name per family. Video families are recognised from their name's architecture. Which picture families can edit is
    left to the planner that chooses among them (several make and edit pictures with the same model)."""
    import comfy_civitai, comfy_models
    table = dict(HF_BASES, **(extra_bases or {}))
    out = []
    for name, repos in table.items():
        video = comfy_models.arch_from_name(name) in comfy_models.VIDEO_ARCHES or \
            any(comfy_models.arch_from_name(r) in comfy_models.VIDEO_ARCHES for r in repos)
        if (kind == "video") == video and not any(name in comfy_civitai.family(o) for o in out):
            out.append(name)
    if kind == "image":
        out += CIVITAI_ONLY
    return out


def _versions(name):
    """Release numbers in a model or repository name: {"2511"} for Qwen-Image-Edit-2511, {"2.1"} for Qwen-Image-2.1."""
    return set(re.findall(r"(?<![\d.])(\d{4}|\d+\.\d+)(?![\d.])", os.path.basename(str(name or "")).replace("_", "-")))


def tree(repo, rev="main"):
    """Every file of a repository: [{"path", "size", "sha256", "status"}] (status = Hugging Face's scan verdict)."""
    out = []
    for f in _get("%s/models/%s/tree/%s?recursive=true&expand=true" % (API, repo, urllib.parse.quote(rev, safe=""))):
        if f.get("type") != "file":
            continue
        sec = f.get("securityFileStatus") or {}
        out.append({"path": f.get("path"), "size": (f.get("lfs") or {}).get("size") or f.get("size") or 0,
                    "sha256": (f.get("lfs") or {}).get("oid"), "status": sec.get("status") or "unscanned"})
    return out


def search_models(base_model, current_file, loaders=(), extra_bases=None, limit=8, folder="", log=print,
                  want_arch="", current_mb=0, edit=None, same_release=True):
    """Single-file base models on Hugging Face (quantized versions and fine-tunes) of the model family in use, in the
    shape of search(), kind "DiffusionModel". From each repository the best-quality file that runs entirely in this
    graphics card's memory is offered (the largest that fits); only files marked safe, as in search(). Its header is
    read (a few MB) to confirm it is a model of the same architecture (want_arch) in a format ComfyUI loads. A quantized
    version is only offered when it is clearly more precise (larger) than the current file (current_mb)."""
    repos = bases_for(base_model, extra_bases)
    edit = ("edit" in str(current_file).lower()) if edit is None else edit
    version = _versions(current_file)
    found, seen = [], set()
    for base in repos:
        if ("edit" in base.lower()) != edit:            # an editing model only swaps for an editing model
            continue
        if same_release and _versions(base) != version:
            continue                                     # another release (Edit-2509 or the first Edit is not Edit-2511)
        for rel in ("quantized", "finetune"):
            params = [("filter", "base_model:%s:%s" % (rel, base)), ("sort", "downloads"), ("limit", str(limit)),
                      ("full", "true")]
            try:
                items = _get("%s/models?%s" % (API, urllib.parse.urlencode(params)))
            except Exception as e:
                log("  Hugging Face model search failed (%s): %s" % (base, e))
                continue
            for m in items:
                if m["id"] not in seen and not comfy_fit.format_problem(m["id"] + ".safetensors"):
                    seen.add(m["id"])
                    found.append(dict(m, _base=base))
    found.sort(key=lambda m: -(m.get("downloads") or 0))
    out, skipped, shas = [], [], set()
    for m in found[:limit]:
        repo = m["id"]
        ok, why = repo_status(repo)
        if not ok:
            skipped.append("%s (%s)" % (repo, why))
            continue
        try:
            files = tree(repo, m.get("sha") or "main")
        except Exception as e:
            skipped.append("%s (could not list its files: %s)" % (repo, e))
            continue
        usable, why_not = [], ""
        for f in files:
            low = f["path"].lower()
            if not low.endswith((".safetensors", ".gguf")) or comfy_fit.NOT_A_MODEL.search(os.path.basename(low)):
                continue
            if re.search(r"(^|/)(transformer|unet|text_encoder\w*|vae|scheduler|tokenizer\w*)/", low):
                continue                                 # a diffusers folder layout, not a single ComfyUI file
            if f["status"] != "safe" or not f["sha256"]:
                continue
            p = comfy_fit.problem(f["path"], f["size"] / 1048576.0, "DiffusionModel", folder, loaders)
            if p:
                why_not = why_not or p
                continue
            usable.append(f)
        if not usable:
            skipped.append("%s (%s)" % (repo, why_not or "no single model file marked safe"))
            continue
        # the most precise quantization that still fits (among files of nearly the same size a K-quant is better),
        # whose header shows a picture-making model in a format plain ComfyUI loads; at most 3 headers are read
        rev = m.get("sha") or "main"
        step = 0.03 * max(y["size"] for y in usable)
        usable.sort(key=lambda x: (-round(x["size"] / step), "_k" not in x["path"].lower()))
        f, link, why_not = None, "", ""
        for cand in usable[:3]:
            url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, urllib.parse.quote(cand["path"]))
            why_not = comfy_fit.header_problem(url, cand["path"], want_arch)
            if not why_not:
                f, link = cand, url
                break
        if not f:
            skipped.append("%s (%s)" % (repo, why_not))
            continue
        quant = "base_model:finetune:" not in json.dumps(m.get("tags"))   # anything but a fine-tune is the same model
        if quant and current_mb and f["size"] / 1048576.0 < current_mb * 1.1:
            skipped.append("%s (its best file that fits, %s, is no more precise than yours)" % (repo, f["path"]))
            continue
        if f["sha256"] in shas:
            continue
        shas.add(f["sha256"])
        out.append({"name": repo, "kind": "DiffusionModel", "base_model": base_model,
                    "file": _save_name(repo, f["path"]), "size_mb": round(f["size"] / 1048576),
                    "url": "https://huggingface.co/" + repo,
                    "download": link,
                    "downloads": m.get("downloads") or 0,
                    "tags": [t for t in m.get("tags") or [] if ":" not in t][:8],
                    "about": ("%s of %s. " % ("a quantized version" if quant else
                                              "a fine-tune", m["_base"])) + _about(repo),
                    "trigger_words": [], "sha256": f["sha256"], "source": "Hugging Face"})
    if skipped:
        log("  Hugging Face models left out: %s" % "; ".join(skipped[:5]))
    return out


def _civitai_check(url):
    """Civitai download address -> (ok, reason, sha256), from the version's file scans."""
    m = re.search(r"/api/download/models/(\d+)", url)
    if not m:
        return False, "not a Civitai file address this can check", None
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    v = _get("https://civitai.com/api/v1/model-versions/%s" % m.group(1))
    files = v.get("files") or []
    want_type = (q.get("type") or [None])[0]
    f = next((x for x in files if want_type and x.get("type") == want_type), None) \
        or next((x for x in files if x.get("primary")), files[0] if files else None)
    if not f:
        return False, "Civitai lists no file for it", None
    scans = (f.get("pickleScanResult"), f.get("virusScanResult"))
    if scans != ("Success", "Success"):
        return False, "Civitai's scans did not pass (pickle scan: %s, virus scan: %s)" % scans, None
    return True, "", ((f.get("hashes") or {}).get("SHA256") or "").lower() or None


def _hf_check(url):
    """Hugging Face file address -> (ok, reason, sha256)."""
    p = urllib.parse.urlparse(url)
    m = re.match(r"^/(?:(datasets|spaces)/)?([^/]+/[^/]+)/(?:resolve|blob)/([^/]+)/(.+)$", p.path)
    if not m or m.group(1):
        return False, "not a Hugging Face model file address this can check", None
    repo, rev, path = m.group(2), urllib.parse.unquote(m.group(3)), urllib.parse.unquote(m.group(4))
    ok, why = repo_status(repo)
    if not ok:
        return False, "Hugging Face repository %s: %s" % (repo, why), None
    st = (files_status(repo, [path], rev).get(path)) or {}
    if st.get("status") != "safe":
        return False, "Hugging Face marks %s as %s" % (path, st.get("status") or "unknown"), None
    return True, "", st.get("sha256")


def safe_to_download(url, filename=""):
    """(ok, reason, sha256 or None) for downloading `url` automatically. Never raises."""
    host = urllib.parse.urlparse(url or "").netloc.lower()
    try:
        if host == "huggingface.co" or host.endswith(".huggingface.co") or host == "hf.co":
            return _hf_check(url)
        if host == "civitai.com" or host.endswith(".civitai.com"):
            return _civitai_check(url)
    except Exception as e:
        return False, "could not check the file's security scan (%s)" % e, None
    name = (filename or urllib.parse.unquote(urllib.parse.urlparse(url or "").path.rsplit("/", 1)[-1])).lower()
    if name.endswith(SAFE_FORMATS):
        return True, "", None
    return False, ("%s is a format that can run code when it is loaded, and %s publishes no security scan for it"
                   % (os.path.basename(name) or "this file", host or "this site")), None
