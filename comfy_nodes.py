#!/usr/bin/env python3
"""
comfy_nodes.py - custom node packs that may help, from ComfyUI's own registry, installed through ComfyUI-Manager.

A node pack is Python code that runs inside ComfyUI, so it is held to stricter rules than a model file:
  - it must come from the Comfy Registry (registry.comfy.org), whose review marks every version Active, Flagged or
    Banned: only a pack whose newest version is Active (not deprecated, publisher and pack active, nothing banned)
    is offered - and ComfyUI-Manager checks the flag again before it downloads anything;
  - its Python requirements are read (from the registry, else the pack's requirements.txt): a pack that would change
    the packages ComfyUI itself runs on (a pinned or upgraded torch, numpy pinned below 2, tensorflow, jax...) is
    left out, as is one whose requirements cannot be read;
  - nothing is installed until the user presses Install; after a restart, a pack that fails to load is disabled.

Standard library only.
"""
import json, os, re, time, urllib.error, urllib.parse, urllib.request, uuid

REGISTRY = "https://api.comfy.org"
UA = {"User-Agent": "Conjure/1.0 (node search)"}
# packages ComfyUI itself runs on: any version demand on these could replace the build it works with
CORE = re.compile(r"^(torch|torchvision|torchaudio|xformers|triton|triton-windows|nvidia-[\w-]+)$", re.I)
# packages whose upper or exact pins break other nodes (numpy below 2, an old transformers...)
PINNED = re.compile(r"^(numpy|transformers|safetensors|pillow|aiohttp|pydantic|av|einops|tokenizers|accelerate)$", re.I)
HEAVY = re.compile(r"^(tensorflow[\w-]*|jax|jaxlib|paddlepaddle[\w-]*|mxnet[\w-]*)$", re.I)


def _get(url, timeout=30):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def requirement_problem(reqs):
    """Why a pack's Python requirements could break ComfyUI, or ""."""
    for line in reqs or []:
        line = str(line).split("#")[0].strip()
        if not line or line.startswith(("-", "git+", "http")):
            if line.startswith(("git+", "http")):
                return "it installs a package straight from a web address (%s)" % line[:80]
            continue
        m = re.match(r"([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*(.*)$", line)
        if not m:
            continue
        name, spec = m.group(1), m.group(3).split(";")[0].strip()
        if HEAVY.match(name):
            return "it needs %s, a second large machine-learning framework" % name
        if CORE.match(name) and spec:
            return "it asks for a particular %s (%s), which could replace the one ComfyUI runs on" % (name, spec)
        if PINNED.match(name) and re.search(r"==|<|~=|!=", spec):
            return "it pins %s (%s), which other nodes need newer" % (name, spec)
    return ""


def _requirements(node):
    """The pack's Python requirements: from the registry, else its requirements.txt on GitHub; None if unknown."""
    deps = (node.get("latest_version") or {}).get("dependencies")
    if deps is not None:
        return deps
    repo = str(node.get("repository") or "")
    m = re.match(r"https?://github\.com/([^/]+)/([^/#?]+?)(?:\.git)?/?$", repo)
    if not m:
        return None
    url = "https://raw.githubusercontent.com/%s/%s/HEAD/requirements.txt" % (m.group(1), m.group(2))
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
            return r.read().decode("utf-8", "replace").splitlines()
    except urllib.error.HTTPError as e:
        return [] if e.code == 404 else None             # no requirements.txt: nothing to install
    except Exception:
        return None


def _platform_ok(meta, gpu_vendor="nvidia"):
    oses = [str(x).lower() for x in meta.get("supported_os") or []]
    if oses and not any(o in ("windows", "win", "os independent", "any") or "windows" in o for o in oses) and os.name == "nt":
        return False
    accs = [str(x).lower() for x in meta.get("supported_accelerators") or []]
    want = {"nvidia": "cuda", "amd": "rocm", "apple": "metal"}.get(gpu_vendor, "")
    return not accs or not want or any(want in a or a in ("cpu", "any") for a in accs)


def node_classes(pack_id, version):
    """The node types a pack version adds, as the registry lists them ([] when it has not listed them)."""
    try:
        got = _get("%s/nodes/%s/versions/%s/comfy-nodes" % (REGISTRY, urllib.parse.quote(pack_id), urllib.parse.quote(version)))
    except Exception:
        return []
    return [str(n.get("comfy_node_name") or n.get("name") or "") for n in (got.get("comfy_nodes") or []) if isinstance(n, dict)]


def search(query, installed=(), limit=8, log=print):
    """Node packs on the Comfy Registry matching a few words that pass the checks above:
    [{"id", "name", "about", "version", "repository", "downloads", "stars", "nodes", "page"}], best known first."""
    try:
        got = _get("%s/nodes/search?%s" % (REGISTRY, urllib.parse.urlencode({"search": query, "limit": 25})))
    except Exception as e:
        log("  node registry search failed (%s): %s" % (query, e))
        return []
    have = {str(x).lower() for x in installed}
    out, skipped = [], []
    for n in got.get("nodes") or []:
        pid, v = str(n.get("id") or ""), n.get("latest_version") or {}
        if not pid or pid.lower() in have:
            continue
        if n.get("status") != "NodeStatusActive" or n.get("banned_info") or \
                (n.get("publisher") or {}).get("status", "PublisherStatusActive") != "PublisherStatusActive":
            skipped.append("%s (not active on the registry)" % pid); continue
        if v.get("status") != "NodeVersionStatusActive" or v.get("deprecated"):
            skipped.append("%s (its newest version is %s)" % (pid, "deprecated" if v.get("deprecated") else
                                                            str(v.get("status") or "unreviewed").replace("NodeVersionStatus", "").lower()))
            continue
        if not _platform_ok(n) or not _platform_ok(v):
            skipped.append("%s (not made for this system)" % pid); continue
        out.append(n)
    out.sort(key=lambda n: -((n.get("downloads") or 0) + 50 * (n.get("github_stars") or 0)))
    picked = []
    for n in out:
        if len(picked) >= limit:
            break
        reqs = _requirements(n)
        if reqs is None:
            skipped.append("%s (its Python requirements could not be read)" % n["id"]); continue
        why = requirement_problem(reqs)
        if why:
            skipped.append("%s (%s)" % (n["id"], why)); continue
        ver = n["latest_version"]["version"]
        picked.append({"id": n["id"], "name": n.get("name") or n["id"], "about": str(n.get("description") or "")[:400],
                       "version": ver, "repository": n.get("repository") or "", "downloads": n.get("downloads") or 0,
                       "stars": n.get("github_stars") or 0, "nodes": node_classes(n["id"], ver)[:30],
                       "page": "https://registry.comfy.org/nodes/%s" % n["id"], "requirements": [str(r) for r in reqs][:20]})
    if skipped:
        log("  node packs left out: %s" % "; ".join(skipped[:6]))
    return picked


# ----------------------------- ComfyUI-Manager -----------------------------
def _req(base, path, data=None, method=None, timeout=30):
    body = None if data is None else json.dumps(data).encode("utf-8")
    r = urllib.request.Request(base.rstrip("/") + path, data=body, method=method or ("POST" if data is not None else "GET"),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        raw = resp.read()
        try:
            return resp.status, json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            return resp.status, raw.decode("utf-8", "replace")


def manager(base):
    """"v2" (ComfyUI-Manager 4), "legacy" (Manager 3) or "" when the running ComfyUI has no Manager."""
    for kind, path in (("v2", "/v2/manager/version"), ("legacy", "/manager/version")):
        try:
            if _req(base, path, timeout=10)[0] == 200:
                return kind
        except Exception:
            pass
    return ""


def installed(base):
    """Registry ids (and folder names) of the node packs ComfyUI-Manager knows are installed."""
    kind = manager(base)
    try:
        st, got = _req(base, "/v2/customnode/installed" if kind == "v2" else "/customnode/installed", timeout=30)
    except Exception:
        return set()
    out = set()
    for key, meta in (got or {}).items():
        out.add(str(key))
        if isinstance(meta, dict) and meta.get("cnr_id"):
            out.add(str(meta["cnr_id"]))
    return out


def _run_task(base, kind, params, log, wait_s=1200):
    """Queue one Manager task and wait for its result: (ok, message)."""
    api = manager(base)
    if not api:
        return False, "this ComfyUI has no ComfyUI-Manager to install with"
    ui_id = "conjure-" + uuid.uuid4().hex[:12]
    try:
        if api == "v2":
            _req(base, "/v2/manager/queue/task", {"ui_id": ui_id, "client_id": "conjure", "kind": kind, "params": params})
            _req(base, "/v2/manager/queue/start", {})
        else:
            legacy = {"install": "/manager/queue/install", "disable": "/manager/queue/disable",
                      "uninstall": "/manager/queue/uninstall"}[kind]
            _req(base, legacy, dict(params, ui_id=ui_id))
            _req(base, "/manager/queue/start", {})
    except urllib.error.HTTPError as e:
        return False, "ComfyUI-Manager refused it (%s%s)" % (e.code, ": its security setting does not allow this"
                                                             if e.code == 403 else "")
    except Exception as e:
        return False, "could not reach ComfyUI-Manager: %s" % e
    t0 = time.time()
    while time.time() - t0 < wait_s:
        time.sleep(3)
        try:
            if api == "v2":
                st, got = _req(base, "/v2/manager/queue/history?" + urllib.parse.urlencode({"ui_id": ui_id}))
                item = (got or {}).get("history")
                if isinstance(item, dict) and ui_id in item:
                    item = item[ui_id]
                if isinstance(item, dict) and item.get("result"):
                    status = item.get("status") or {}
                    ok = str(item["result"]).lower() in ("success", "skip", "skipped")
                    return ok, "; ".join(status.get("messages") or []) or str(item["result"])
            else:
                st, got = _req(base, "/manager/queue/status")
                if isinstance(got, dict) and not got.get("is_processing") and got.get("done_count", 0) >= got.get("total_count", 1):
                    return True, "done"
        except Exception:
            pass
    return False, "ComfyUI-Manager did not finish within %d minutes" % (wait_s // 60)


def install(base, pack, log=print):
    """Install one registry pack version through ComfyUI-Manager: (ok, message). ComfyUI must restart to load it."""
    params = {"id": pack["id"], "version": pack["version"], "selected_version": pack["version"],
              "mode": "remote", "channel": "default"}
    ok, msg = _run_task(base, "install", params, log)
    if ok and pack["id"] not in installed(base):
        ok, msg = False, "ComfyUI-Manager reported %r but the pack is not listed as installed" % msg
    return ok, msg


def disable(base, pack_id, log=print):
    """Disable an installed pack (kept on disk, not loaded): (ok, message)."""
    return _run_task(base, "disable", {"node_name": pack_id}, log, wait_s=300)


def load_error(base, pack_id):
    """Why ComfyUI could not load a pack at its last start, or ""."""
    path = "/v2/customnode/import_fail_info" if manager(base) == "v2" else "/customnode/import_fail_info"
    try:
        st, got = _req(base, path, {"cnr_id": pack_id})
    except Exception:
        return ""
    if isinstance(got, dict):
        return str(got.get("msg") or got.get("error") or got.get("traceback") or "")[-600:]
    return str(got or "")[-600:]


def uninstall(base, pack_id, log=print):
    """Remove an installed pack from disk through ComfyUI-Manager: (ok, message). ComfyUI must restart to unload it."""
    ok, msg = _run_task(base, "uninstall", {"node_name": pack_id, "id": pack_id}, log, wait_s=300)
    if ok and pack_id in installed(base):
        ok, msg = False, "ComfyUI-Manager reported %r but the pack is still listed as installed" % msg
    return ok, msg
