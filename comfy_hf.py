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

def _get(url, data=None):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "Conjure/1.0 (model search)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


MAKERS = ("text-to-image", "image-to-image", "text-to-video", "image-to-video", "any-to-any", "image-text-to-image")


def bases_for(base_model, extra=None):
    """Hugging Face repositories of a Civitai base-model name's original release(s) ([] when none is found): the
    user's own "hf_bases" setting, else found by a Hugging Face search, the loaded LM Studio model picking the
    originals among the results (comfy_facts.hf_bases; remembered)."""
    table = dict(extra or {})
    if base_model in table:
        return list(table[base_model])
    if not base_model:
        return []
    import comfy_facts
    known = comfy_facts._load()["families"].get("hf_bases", {})
    if base_model in known:
        return list(known[base_model])
    words = re.sub(r"[^A-Za-z0-9.]+", " ", base_model).strip()
    cands, seen = [], set()
    for q in dict.fromkeys([words, words.split(" ")[0]]):
        try:
            items = _get("%s/models?%s" % (API, urllib.parse.urlencode(
                [("search", q), ("sort", "downloads"), ("limit", "30"), ("full", "true")])))
        except Exception:
            continue
        for m in items:
            tags = m.get("tags") or []
            if m["id"] in seen or m.get("pipeline_tag") not in MAKERS or any(t.startswith("base_model:") for t in tags):
                continue                                 # not a picture or video model, or itself built on another
            seen.add(m["id"])
            cands.append((m["id"], "%s, %s downloads" % (m.get("pipeline_tag"), m.get("downloads") or 0)))
        if cands:
            break
    return comfy_facts.hf_bases(base_model, cands[:20])


def is_edit_repo(repo):
    """True when a Hugging Face repository is a model that changes a given picture (its own pipeline tag says so)."""
    try:
        return _get("%s/models/%s" % (API, repo)).get("pipeline_tag") in ("image-to-image", "image-text-to-image")
    except Exception:
        return False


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
        log("  Hugging Face: left out %d repo(s) that are not clearly safe: %s" % (len(skipped), "; ".join(skipped)))
    return out


def families(extra_bases=None, log=print):
    """Model families to consider instead of the one in use: {Civitai family name: a few of its well-known models
    with a few words on each}. Taken from what is popular on Civitai now (so it keeps up with new models), plus the
    families this module can also search on Hugging Face. Which of them suit the request is left to the planner."""
    import comfy_civitai
    import comfy_facts
    out = comfy_civitai.popular_families(log=log)
    for name in comfy_facts.families() + list(extra_bases or {}):
        if name not in out:
            out[name] = ""
    return out


def _versions(name):
    """Release numbers in a model or repository name: {"2511"} for Qwen-Image-Edit-2511, {"2.1"} for Qwen-Image-2.1."""
    return set(re.findall(r"(?<![\d.])(\d{4}|\d+\.\d+)(?![\d.])", os.path.basename(str(name or "")).replace("_", "-")))


def open_vision_judges(model_name, limit=4, log=print):
    return open_models(model_name, limit, log, vision=True)


def open_models(model_name, limit=4, log=print, vision=False):
    """Models on Hugging Face that are the given LM Studio model with its refusals removed ("abliterated" /
    "heretic" / "uncensored" copies), as GGUF with the vision projector (mmproj) file LM Studio needs to read
    pictures: [{"repo", "file", "mmproj", "size_gb", "downloads"}], most downloaded first. Searched by the model's
    own name (google/gemma-4-12b-qat -> gemma-4-12b), so it fits whichever judge is set. vision=False: any GGUF copy
    (a text model, such as the builder, needs no mmproj file), in the quantisation the model in use has (its
    "@q3_k_xl"), else Q4_K_M."""
    want = (re.search(r"@(\w+)$", str(model_name)) or [None, "q4_k_m"])[1].lower()
    base = re.sub(r"(?i)[-_.](qat|it|instruct|gguf|q\d\w*|\d+bit|mlx)\b.*$", "",
                  str(model_name).split("/")[-1].split("@")[0])
    found, seen = [], set()
    for word in ("abliterated", "heretic", "uncensored"):
        try:
            hits = _get("%s/models?search=%s&sort=downloads&direction=-1&limit=20" % (
                API, urllib.parse.quote("%s %s" % (base, word))))
        except Exception as e:
            log("  could not search Hugging Face: %s" % e)
            return found
        for h in hits:
            repo = h.get("id") or h.get("modelId")
            if not repo or repo in seen or "gguf" not in repo.lower() and "gguf" not in (h.get("tags") or []):
                continue
            seen.add(repo)
            try:
                files = tree(repo)
            except Exception:
                continue
            mm = [f for f in files if re.search(r"(?i)mmproj.*\.gguf$", f["path"])]
            ggufs = [f for f in files if f["path"].lower().endswith(".gguf") and "mmproj" not in f["path"].lower()]
            main = ([f for f in ggufs if re.search(r"(?i)%s\.gguf$" % re.escape(want), f["path"])]
                    or [f for f in ggufs if re.search(r"(?i)q4_k_m\.gguf$", f["path"])])
            if main and (mm or not vision):
                extra = mm[0] if vision else None
                found.append({"repo": repo, "file": main[0]["path"], "mmproj": extra["path"] if extra else "",
                              "size_gb": round((main[0]["size"] + (extra["size"] if extra else 0)) / 1e9, 1),
                              "downloads": h.get("downloads", 0)})
            if len(found) >= limit:
                return found
    return found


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
    if edit is None:
        import comfy_facts
        edit = comfy_facts.get(current_file).get("edits") is True
    version = _versions(current_file)
    found, seen = [], set()
    for base in repos:
        if is_edit_repo(base) != edit:                   # an editing model only swaps for an editing model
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
        log("  Hugging Face models left out: %s" % "; ".join(skipped))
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
