"""Updates of Conjure itself, from its releases on GitHub.

Nothing is ever downloaded or changed without the user agreeing first: check() only reads which release is the latest;
install() is called only after the user said yes. Before files are replaced, every file the update changes or adds is
recorded and the old ones are copied to updates/backup, so revert() puts the previous version back exactly.

Only Conjure's own program files are replaced (those in the release's source archive). Your settings, runs, learned
data, the program's Python environment (venv) and Conjure.exe are not in that archive, so they are never touched.
A copy made with git (it has a .git folder) is not updated here: git pull does that.
"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "GitStormfather/Conjure"
API = "https://api.github.com/repos/%s/releases/latest" % REPO
ARCHIVE = "https://github.com/%s/archive/refs/tags/%s.zip"
UA = {"User-Agent": "Conjure-update", "Accept": "application/vnd.github+json"}
VERSION_FILE = os.path.join(HERE, "VERSION")
UPDATES = os.path.join(HERE, "updates")
BACKUP = os.path.join(UPDATES, "backup")
BACKUP_INFO = os.path.join(BACKUP, "backup.json")
MANIFEST = os.path.join(HERE, "install_manifest.json")      # {file: sha256} of what the last update installed
NEVER = {".git", "venv", "updates", "runs", "dist", "tools", "__pycache__"}  # never written by an update


def current_version():
    try:
        with open(VERSION_FILE, encoding="utf-8") as fh:
            return fh.read().strip() or "0"
    except OSError:
        return "0"


def _parts(v):
    return tuple(int(x) for x in re.findall(r"\d+", str(v or ""))[:4]) or (0,)


def newer(a, b):
    """True when version a is newer than version b ("v1.3" > "1.2", "1.10" > "1.9")."""
    pa, pb = _parts(a), _parts(b)
    n = max(len(pa), len(pb))
    return pa + (0,) * (n - len(pa)) > pb + (0,) * (n - len(pb))


def is_git_copy():
    return os.path.isdir(os.path.join(HERE, ".git"))


def check(timeout=15):
    """The latest release: {"version", "tag", "name", "notes", "page", "newer"} (newer: than this copy). Only reads."""
    req = urllib.request.Request(API, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    tag = d.get("tag_name") or ""
    return {"version": tag.lstrip("vV"), "tag": tag, "name": d.get("name") or tag, "notes": d.get("body") or "",
            "page": d.get("html_url") or "https://github.com/%s/releases" % REPO,
            "newer": bool(tag) and newer(tag, current_version())}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(root):
    """{relative path with /: absolute path} of every file under root, without the folders an update never writes."""
    out = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if not (os.path.relpath(os.path.join(d, x), root) in NEVER or x == "__pycache__")]
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root).replace(os.sep, "/")] = p
    return out


def edited_files():
    """Conjure's own files changed on this computer since the last update installed them ([] when not known)."""
    try:
        with open(MANIFEST, encoding="utf-8") as fh:
            known = json.load(fh)
    except (OSError, ValueError):
        return []
    out = []
    for rel, sha in known.items():
        p = os.path.join(HERE, rel)
        if os.path.isfile(p) and _sha(p) != sha:
            out.append(rel)
    return sorted(out)


def download(info, report=None, url=None):
    """Download and unpack the release's program files into a temporary folder. Returns that folder (its files are
    the new version's). Changes nothing in Conjure's own folder."""
    url = url or ARCHIVE % (REPO, info["tag"])
    tmp = tempfile.mkdtemp(prefix="conjure_update_")
    z = os.path.join(tmp, "release.zip")
    req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
    with urllib.request.urlopen(req, timeout=60) as r, open(z, "wb") as out:
        total, got = int(r.headers.get("Content-Length") or 0), 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
            got += len(chunk)
            if report:
                report(got, total)
    dest = os.path.join(tmp, "new")
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            target = os.path.realpath(os.path.join(dest, m.filename))
            if not target.startswith(os.path.realpath(dest) + os.sep):
                raise ValueError("the download holds a file outside its folder: %s" % m.filename)
        zf.extractall(dest)
    tops = [os.path.join(dest, x) for x in os.listdir(dest)]
    root = tops[0] if len(tops) == 1 and os.path.isdir(tops[0]) else dest
    if not os.path.isfile(os.path.join(root, "comfy_judge_gui.py")):
        raise ValueError("the download does not look like Conjure")
    return root


def install(new_root, python=None, log=print):
    """Replace Conjure's program files with those in new_root (from download), keeping a backup for revert().
    Returns what was done: {"from", "to", "changed": [...], "added": [...], "libraries": bool}."""
    if is_git_copy():
        raise RuntimeError("this copy of Conjure was made with git - update it with git pull instead")
    new = _files(new_root)
    old_version = current_version()
    try:
        with open(os.path.join(new_root, "VERSION"), encoding="utf-8") as fh:
            new_version = fh.read().strip()
    except OSError:
        new_version = "?"
    changed, added = [], []
    for rel, src in new.items():
        dst = os.path.join(HERE, rel)
        if not os.path.isfile(dst):
            added.append(rel)
        elif _sha(dst) != _sha(src):
            changed.append(rel)
    # the backup first: the files about to be replaced, as they are now
    if os.path.isdir(BACKUP):
        shutil.rmtree(BACKUP)
    os.makedirs(BACKUP)
    for rel in changed:
        b = os.path.join(BACKUP, "files", rel)
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copy2(os.path.join(HERE, rel), b)
    old_manifest = None
    if os.path.isfile(MANIFEST):
        old_manifest = os.path.join(BACKUP, "install_manifest.json")
        shutil.copy2(MANIFEST, old_manifest)
    record = {"from": old_version, "to": new_version, "changed": changed, "added": added, "time": time.time(),
              "manifest": bool(old_manifest), "done": False}
    with open(BACKUP_INFO, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    req_before = _sha(os.path.join(HERE, "requirements.txt")) if os.path.isfile(os.path.join(HERE, "requirements.txt")) else ""
    for rel in changed + added:
        dst = os.path.join(HERE, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(new[rel], dst)
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump({rel: _sha(p) for rel, p in new.items()}, fh, indent=0)
    record["done"] = True
    with open(BACKUP_INFO, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    record["libraries"] = False
    req = os.path.join(HERE, "requirements.txt")
    if python and os.path.isfile(req) and _sha(req) != req_before:
        log("Installing the Python libraries the new version needs...")
        r = subprocess.run([python, "-m", "pip", "install", "-r", req], cwd=HERE, capture_output=True, text=True,
                           creationflags=0x08000000 if os.name == "nt" else 0)
        record["libraries"] = r.returncode == 0
        if r.returncode != 0:
            log("Could not install the new libraries: %s" % (r.stdout + r.stderr)[-500:])
    log("Updated Conjure from %s to %s (%d file(s) changed, %d added)." % (old_version, new_version, len(changed), len(added)))
    return record


def backup_info():
    """The update revert() would undo: {"from", "to", "time", ...}, or None."""
    try:
        with open(BACKUP_INFO, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def revert(log=print):
    """Put back the version from before the last update: restore the files it changed, remove the ones it added."""
    info = backup_info()
    if not info:
        raise RuntimeError("there is no earlier version to go back to")
    for rel in info.get("changed") or []:
        b = os.path.join(BACKUP, "files", rel)
        if os.path.isfile(b):
            os.makedirs(os.path.dirname(os.path.join(HERE, rel)), exist_ok=True)
            shutil.copy2(b, os.path.join(HERE, rel))
    for rel in info.get("added") or []:
        p = os.path.join(HERE, rel)
        try:
            os.remove(p)
        except OSError:
            pass
    old = os.path.join(BACKUP, "install_manifest.json")
    if info.get("manifest") and os.path.isfile(old):
        shutil.copy2(old, MANIFEST)
    elif os.path.isfile(MANIFEST):
        os.remove(MANIFEST)
    shutil.rmtree(BACKUP, ignore_errors=True)
    log("Went back from Conjure %s to %s." % (info.get("to"), info.get("from")))
    return info
