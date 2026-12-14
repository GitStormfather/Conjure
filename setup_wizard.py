"""Conjure - setup window.

Asks whether ComfyUI and LM Studio are already installed. If they are, it looks for them (and asks you to point at
them if it cannot find them); if not, it downloads and installs them into folders you choose. Python libraries the
computer already has are used as they are; only missing ones are installed. At the end it writes your settings file.
Started by Setup.bat on Windows, or setup.sh on Linux (each makes the program's Python environment first). Uses only
Python's standard library. The Linux parts are not tested yet."""
import json, os, queue, re, runpy, shutil, subprocess, sys, tempfile, threading, time, urllib.request, webbrowser, zipfile
import importlib.util
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SETTINGS = os.path.join(HERE, "comfy_judge_settings.py")
WIN = os.name == "nt"
LINUX = sys.platform.startswith("linux")


def venv_python(folder, windowless=False):
    """The Python of a virtual environment folder (Windows: Scripts\\python.exe or pythonw.exe; Linux: bin/python)."""
    if WIN:
        return os.path.join(folder, "Scripts", "pythonw.exe" if windowless else "python.exe")
    return os.path.join(folder, "bin", "python")


VENV_PY = venv_python(os.path.join(HERE, "venv"))
NO_WINDOW = 0x08000000 if WIN else 0
UA = {"User-Agent": "AutomatedJudge-setup/1.0"}

COMFY_RELEASES = "https://api.github.com/repos/comfyanonymous/ComfyUI/releases/latest"
SEVEN_ZIP = "https://www.7-zip.org/a/7zr.exe"
LMSTUDIO_INSTALLER = "https://lmstudio.ai/download/latest/win32/x64"
LMSTUDIO_APPIMAGE = "https://lmstudio.ai/download/latest/linux/x64"
COMFY_SOURCE = "https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.zip"
ROCM_INDEX = "rocm6.4"                                 # PyTorch's build for AMD cards on Linux
LMSTUDIO_PAGE = "https://lmstudio.ai/download"
FFMPEG_ZIP = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
TORCH_INDEXES = ["cu130", "cu128", "cu126"]          # newest CUDA build first (RTX 50-series needs 12.8 or newer)

BG, PANEL, CARD, CARD_HI, LINE = "#0b0b0c", "#141416", "#1c1c1f", "#26262a", "#2a2a2e"
TEXT, MUTED, FAINT, WHITE, GOOD, BAD, WARN = "#ececec", "#a0a0a6", "#6c6c72", "#ffffff", "#3ecf6b", "#ef5350", "#f5b942"
FONT = "Segoe UI" if WIN else "DejaVu Sans"
SKIP_DIRS = {"windows", "program files", "program files (x86)", "programdata", "$recycle.bin", "system volume information",
             "appdata", "node_modules", ".git", "__pycache__", "venv", ".venv", "site-packages", "models", "output", "input",
             "temp", "tmp", "recovery", "msocache", "perflogs"}


# ----------------------------------------------------------------------------- small helpers
def run(cmd, timeout=120, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                           cwd=cwd, creationflags=NO_WINDOW)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, str(e)


def download(url, dest, report=None, cancel=None):
    """Fetch url into dest (via dest.part). report(got, total)."""
    req = urllib.request.Request(url, headers=UA)
    part = dest + ".part"
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        got, last = 0, 0
        while True:
            if cancel and cancel.is_set():
                raise RuntimeError("cancelled")
            buf = r.read(1 << 20)
            if not buf:
                break
            fh.write(buf)
            got += len(buf)
            if report and time.time() - last > 0.3:
                last = time.time()
                report(got, total)
    if total and got < total:
        raise RuntimeError("the download stopped early (%d of %d bytes)" % (got, total))
    os.replace(part, dest)
    return dest


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return ("%.0f %s" if unit in ("B", "KB") else "%.1f %s") % (n, unit)
        n /= 1024.0


def gpu_vendor():
    """'nvidia', 'amd', 'intel' or ''."""
    smi = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if WIN else "")
    if smi and os.path.isfile(smi) and run([smi, "-L"], 30)[0] == 0:
        return "nvidia"
    if not WIN:                              # Linux: the PCI vendor of each graphics device
        ids = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
        found = []
        for f in sorted(os.listdir("/sys/class/drm")) if os.path.isdir("/sys/class/drm") else []:
            try:
                with open(os.path.join("/sys/class/drm", f, "device", "vendor")) as fh:
                    found.append(ids.get(fh.read().strip(), ""))
            except OSError:
                pass
        for name in ("nvidia", "amd", "intel"):
            if name in found:
                return name
        return ""
    code, out = run(["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_VideoController).Name -join ';'"], 60)
    low = out.lower()
    for name in ("nvidia", "amd", "radeon", "intel"):
        if name in low:
            return "amd" if name == "radeon" else name
    return ""


def graphics_memory():
    """(name, GB of graphics memory) of the computer's biggest graphics card, or ("", 0) when it cannot be told."""
    smi = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if WIN else "")
    if smi and os.path.isfile(smi):
        code, out = run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], 30)
        cards = []
        for line in out.splitlines() if code == 0 else []:
            m = re.match(r"\s*(.+?),\s*(\d+)", line)
            if m:
                cards.append((m.group(1).strip(), int(m.group(2)) / 1024.0))
        if cards:
            return max(cards, key=lambda c: c[1])
    best = ("", 0.0)
    if not WIN:                              # Linux, AMD (and some Intel) cards: the driver reports the card's memory
        for f in sorted(os.listdir("/sys/class/drm")) if os.path.isdir("/sys/class/drm") else []:
            try:
                with open(os.path.join("/sys/class/drm", f, "device", "mem_info_vram_total")) as fh:
                    gb = int(fh.read().strip()) / 1024.0 ** 3
            except (OSError, ValueError):
                continue
            if gb > best[1]:
                best = ({"amd": "AMD graphics card", "intel": "Intel graphics card"}.get(gpu_vendor(), "Graphics card"), gb)
        return best
    try:                                     # other cards: Windows keeps the 64-bit memory size in the driver's key
        import winreg
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base)
        for i in range(winreg.QueryInfoKey(key)[0]):
            try:
                sub = winreg.OpenKey(key, winreg.EnumKey(key, i))
                size = winreg.QueryValueEx(sub, "HardwareInformation.qwMemorySize")[0]
                name = str(winreg.QueryValueEx(sub, "DriverDesc")[0])
            except OSError:
                continue
            if isinstance(size, bytes):
                size = int.from_bytes(size, "little")
            gb = int(size) / 1024.0 ** 3
            if gb > best[1]:
                best = (name, gb)
    except Exception:
        pass
    return best


def system_ram_gb():
    if not WIN:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024.0 ** 3
        except (ValueError, OSError, AttributeError):
            return 0.0
    try:
        import ctypes
        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("pt", ctypes.c_ulonglong), ("pa", ctypes.c_ulonglong),
                        ("vt", ctypes.c_ulonglong), ("va", ctypes.c_ulonglong), ("ve", ctypes.c_ulonglong)]
        m = MS()
        m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.total / 1024.0 ** 3
    except Exception:
        return 0.0


WHY_TWO_MODELS = 'Why two models: the judge looks at every picture several times each round (the score, close-ups of possible flaws, a second look at the best), so it must see images and fit wholly in graphics memory to stay quick. The builder writes the ComfyUI workflow and plans each next round - fewer calls, but harder thinking - so a bigger model does it better, and it may run partly from RAM. Only one of them is loaded at a time, and when no bigger builder fits, the judge does both.'
SUGGESTIONS = os.path.join(HERE, "setup", "model_suggestions.json")
CATALOG_PAGE = "https://lmstudio.ai/models/%s"


def load_suggestions():
    try:
        with open(SUGGESTIONS, encoding="utf-8") as fh:
            d = json.load(fh)
        return {k: [dict(e) for e in d.get(k) or [] if e.get("name") and e.get("gb")] for k in ("judge", "builder")}
    except (OSError, ValueError):
        return {"judge": [], "builder": []}


def check_catalog(sug, log=print):
    """Read each suggested model's LM Studio catalog page again: a model no longer listed there is dropped and the size
    shown there is used. Pages that cannot be read leave the list as it is."""
    pages = {}
    for e in sug["judge"] + sug["builder"]:
        page = e.get("page")
        if not page or page in pages:
            continue
        try:
            with urllib.request.urlopen(urllib.request.Request(CATALOG_PAGE % page, headers=UA), timeout=15) as r:
                t = r.read().decode("utf-8", "replace")
            t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
            t = re.sub(r"\s*\n\s*", "\n", re.sub(r"<[^>]+>", "\n", t))
            pages[page] = {n: float(g) for n, g in re.findall(r"\n([a-z0-9_.-]+/[a-z0-9_.@-]+)\n([\d.]+) GB\n", t)}
        except Exception:
            pages[page] = None
    for k in ("judge", "builder"):
        keep = []
        for e in sug[k]:
            listed = pages.get(e.get("page"))
            if listed is None or not listed:     # the page could not be read (or changed shape): keep what we have
                keep.append(e)
            elif e["name"] in listed:
                e["gb"] = listed[e["name"]]
                keep.append(e)
            else:
                log("Suggested model %s is no longer in LM Studio's catalog - skipped." % e["name"])
        sug[k] = keep
    return sug


def fits(e, vram, ram, room, spill=False):
    """Whether a model of this download size runs well here: in graphics memory with room to spare, or (spill) - for a
    mixture-of-experts model, of which only a small part works at a time - partly in the computer's RAM."""
    if e["gb"] + room <= vram:
        return True
    return spill and bool(e.get("moe")) and vram >= 4 and e["gb"] <= vram * 0.9 + max(0.0, ram - 16) * 0.5


def pick_models(sug, vram, ram):
    """(judge, builder) suggestions for this much graphics memory and RAM (GB). builder is None when the judge is as
    good a builder as fits (it then builds too, and nothing more is downloaded)."""
    if vram <= 0:                            # no graphics card could be read: size by the computer's RAM
        vram = min(ram / 4.0, 4.0)
    judge = next((e for e in sug["judge"] if fits(e, vram, ram, 1.5)), None) or \
        (min(sug["judge"], key=lambda e: e["gb"]) if sug["judge"] else None)
    # the judge looks at every picture several times, so it stays wholly in graphics memory; the builder is asked far
    # less often, so a mixture-of-experts model may run partly from RAM
    builder = next((e for e in sug["builder"] if fits(e, vram, ram, 1.0, spill=True)), None)
    if builder and judge and (builder["name"] == judge["name"] or builder["gb"] <= judge["gb"]):
        builder = None
    return judge, builder


def comfy_models_dir(c):
    if not c:
        return None
    if c.get("kind") == "portable":
        return os.path.join(c["root"], "ComfyUI", "models")
    if c.get("kind") == "desktop":
        return os.path.join(os.path.expanduser("~"), "Documents", "ComfyUI", "models")
    return os.path.join(c.get("root") or "", "models")


def extra_model_dirs(c):
    """Model folders ComfyUI is told about in an extra_model_paths.yaml (its own, or the Desktop app's)."""
    files = [os.path.join(c.get("root") or "", n, "extra_model_paths.yaml") for n in ("", "ComfyUI")]
    if c.get("kind") == "desktop":
        files.append(os.path.join(os.environ.get("APPDATA", "") if WIN else os.path.expanduser("~/.config"), "ComfyUI",
                                  "extra_models_config.yaml"))
    out = []
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    m = re.match(r"\s*base_path\s*:\s*['\"]?(.+?)['\"]?\s*$", line)
                    if m and os.path.isdir(m.group(1)):
                        out += [m.group(1), os.path.join(m.group(1), "models")]
        except OSError:
            pass
    return out


def has_picture_model(c):
    """Whether this ComfyUI already has a main picture or video model (a file of 1.5 GB or more where those go)."""
    if not c:
        return False
    for d in [comfy_models_dir(c)] + extra_model_dirs(c):
        if d and _big_model_in(d):
            return True
    return False


def _big_model_in(d):
    for sub in ("checkpoints", "diffusion_models", "unet"):
        for root, _, files in os.walk(os.path.join(d, sub)):
            for n in files:
                try:
                    if n.lower().endswith((".safetensors", ".gguf", ".ckpt", ".pt")) and \
                            os.path.getsize(os.path.join(root, n)) >= 1.5 * 1024 ** 3:
                        return True
                except OSError:
                    pass
    return False


# rough sizes (GB) on disk once installed, for the space estimate; the README lists the same
SIZE_COMFY_PORTABLE = 8.0        # the download is about 2 GB, unpacked with its own Python and PyTorch
SIZE_LMSTUDIO = 1.5
SIZE_LIBS = 0.3
SIZE_AUDIO = 4.0                 # PyTorch, speech and sound recognition, and their models
SIZE_FFMPEG = 0.2
SIZE_PICTURE_MODEL = (5, 25)     # the first picture model, asked for in the first run when ComfyUI has none


def lmstudio_models_dir():
    """Where LM Studio keeps downloaded models: the folder picked in its My Models page, or its default."""
    home = os.path.join(os.path.expanduser("~"), ".lmstudio")
    try:
        with open(os.path.join(home, "settings.json"), encoding="utf-8") as fh:
            d = json.load(fh).get("downloadsFolder")
        if d:
            return d
    except (OSError, ValueError, AttributeError):
        pass
    return os.path.join(home, "models")


def lmstudio_settings_file():
    return os.path.join(os.path.expanduser("~"), ".lmstudio", "settings.json")


def lmstudio_running():
    """True while the LM Studio app (or its background service) is running: it keeps its settings in memory and
    writes them back, so its models folder can only be changed while it is closed."""
    if not WIN:
        code, out = run(["ps", "-eo", "args"], 30)
        return code == 0 and bool(re.search(r"(?im)lm[ -_]?studio|llmster", out))
    try:
        out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, errors="replace",
                             creationflags=NO_WINDOW, timeout=30).stdout.lower()
    except Exception:
        return False
    return '"lm studio.exe"' in out or '"llmster.exe"' in out


def set_lmstudio_models_dir(folder):
    """Set the folder LM Studio downloads its models into (and lists them from) - the same setting as its My Models
    page. Every other setting is kept as it is; the old file is kept as settings.json.bak."""
    path = lmstudio_settings_file()
    d = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        if not isinstance(d, dict):
            raise ValueError("LM Studio's settings file is not in the expected form")
        shutil.copy2(path, path + ".bak")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.makedirs(folder, exist_ok=True)
    d["downloadsFolder"] = os.path.normpath(folder)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=2)
    os.replace(tmp, path)


def free_gb(path):
    while path and not os.path.exists(path):
        path = os.path.dirname(path)
    try:
        return shutil.disk_usage(path or HERE).free / 1024.0 ** 3
    except OSError:
        return None


def uninstall_entries(pattern):
    """(display name, install folder, icon/exe path) of installed programs whose name matches pattern."""
    out = []
    try:
        import winreg
    except ImportError:
        return out
    roots = [(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
             (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
             (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall")]
    for hive, path in roots:
        try:
            key = winreg.OpenKey(hive, path)
        except OSError:
            continue
        for i in range(winreg.QueryInfoKey(key)[0]):
            try:
                sub = winreg.OpenKey(key, winreg.EnumKey(key, i))
                name = winreg.QueryValueEx(sub, "DisplayName")[0]
            except OSError:
                continue
            if not re.search(pattern, str(name), re.I):
                continue
            def val(k):
                try:
                    return str(winreg.QueryValueEx(sub, k)[0])
                except OSError:
                    return ""
            icon = val("DisplayIcon").split(",")[0].strip().strip('"')
            out.append((name, val("InstallLocation").strip().strip('"'), icon))
    return out


def start_menu_targets(pattern):
    """Targets of Start-menu and desktop shortcuts whose name matches pattern (Windows; Linux: the programs its
    application menu entries start)."""
    if not WIN:
        out = []
        for d in (os.path.expanduser("~/.local/share/applications"), "/usr/share/applications", os.path.expanduser("~/Desktop")):
            for n in os.listdir(d) if os.path.isdir(d) else []:
                if n.endswith(".desktop") and re.search(pattern, n, re.I):
                    try:
                        with open(os.path.join(d, n), encoding="utf-8", errors="replace") as fh:
                            m = re.search(r"(?m)^Exec=\"?([^\"\n]+?)\"?(?:\s+%\w)*\s*$", fh.read())
                    except OSError:
                        continue
                    exe = m.group(1).split(" --")[0] if m else ""
                    if exe and os.path.isfile(exe):
                        out.append(exe)
        return out
    folders = [os.path.join(os.environ.get("APPDATA", ""), r"Microsoft\Windows\Start Menu\Programs"),
               os.path.join(os.environ.get("PROGRAMDATA", ""), r"Microsoft\Windows\Start Menu\Programs"),
               os.path.join(os.path.expanduser("~"), "Desktop")]
    links = []
    for f in folders:
        for root, dirs, files in os.walk(f):
            links += [os.path.join(root, n) for n in files if n.lower().endswith(".lnk") and re.search(pattern, n, re.I)]
    if not links:
        return []
    script = "$s = New-Object -ComObject WScript.Shell; " + "; ".join(
        "$s.CreateShortcut('%s').TargetPath" % l.replace("'", "''") for l in links)
    code, out = run(["powershell", "-NoProfile", "-Command", script], 60)
    return [l.strip() for l in out.splitlines() if l.strip().lower().endswith(".exe") and os.path.isfile(l.strip())]


def scan_roots():
    roots = []
    home = os.path.expanduser("~")
    for d in ("Desktop", "Downloads", "Documents", ""):
        roots.append((os.path.join(home, d) if d else home, 3))
    if not WIN:                              # Linux: the usual places for programs, and other mounted drives
        for d in ["/opt"] + [os.path.join(m, x) for m in ("/mnt", "/media/" + os.path.basename(home), "/run/media/" +
                                                            os.path.basename(home)) if os.path.isdir(m) for x in os.listdir(m)]:
            if os.path.isdir(d):
                roots.append((d, 3))
        return roots
    for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
        r = letter + ":\\"
        if os.path.isdir(r):
            roots.append((r, 3))
    return roots


def walk_limited(root, depth, stop_at=None):
    """Folders under root down to depth, skipping system and bulky folders."""
    stack = [(root, 0)]
    while stack:
        d, lv = stack.pop()
        yield d
        if lv >= depth or (stop_at and stop_at(d)):
            continue
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False) and e.name.lower() not in SKIP_DIRS and not e.name.startswith("."):
                        stack.append((e.path, lv + 1))
        except OSError:
            pass


# ----------------------------------------------------------------------------- ComfyUI
def comfy_from_path(path):
    """A ComfyUI install from something the user picked (the app's .exe, a portable folder or its .bat, main.py, a folder)."""
    path = os.path.abspath(path.strip().strip('"'))
    if WIN and os.path.isfile(path) and path.lower().endswith(".exe"):
        return {"kind": "desktop", "label": "ComfyUI Desktop app: " + path, "launch": path, "url": "http://127.0.0.1:8000",
                "root": os.path.dirname(path)}
    folder = os.path.dirname(path) if os.path.isfile(path) else path
    for root in (folder, os.path.dirname(folder)):
        emb = os.path.join(root, "python_embeded", "python.exe")
        main = os.path.join(root, "ComfyUI", "main.py")
        if os.path.isfile(emb) and os.path.isfile(main):
            return {"kind": "portable", "label": "ComfyUI Portable: " + root, "root": root, "python": emb, "url": "http://127.0.0.1:8188",
                    "launch": [emb, "-s", main, "--windows-standalone-build", "--disable-auto-launch", "--port", "8188"]}
        main = os.path.join(root, "main.py")
        if os.path.isfile(main) and os.path.isdir(os.path.join(root, "comfy")):
            py = next((p for p in (venv_python(os.path.join(root, v)) for v in ("venv", ".venv", "env"))
                       if os.path.isfile(p)), None)
            if py:
                return {"kind": "manual", "label": "ComfyUI (own install): " + root, "root": root, "python": py,
                        "url": "http://127.0.0.1:8188", "launch": [py, main, "--disable-auto-launch", "--port", "8188"]}
            return {"kind": "manual-nopy", "label": "ComfyUI folder without its Python environment: " + root, "root": root}
    return None


def find_comfy(log=print):
    found, seen = [], set()
    def add(c):
        if c and c.get("launch") and str(c["launch"]).lower() not in seen:
            seen.add(str(c["launch"]).lower())
            found.append(c)
    log("Looking in the list of installed programs...")
    for name, loc, icon in uninstall_entries(r"comfy"):
        exe = icon if icon.lower().endswith(".exe") and os.path.isfile(icon) and "uninstall" not in icon.lower() else None
        if not exe and loc and os.path.isdir(loc):
            exes = [os.path.join(loc, f) for f in os.listdir(loc) if f.lower().endswith(".exe") and "uninst" not in f.lower()]
            exe = next((e for e in exes if "comfy" in os.path.basename(e).lower()), exes[0] if exes else None)
        if exe:
            add(comfy_from_path(exe))
    log("Looking at Start-menu and desktop shortcuts...")
    for exe in start_menu_targets(r"comfy"):
        add(comfy_from_path(exe))
    for pat in ((os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"),) if WIN else ()):
        if os.path.isdir(pat):
            for d in os.listdir(pat):
                if "comfy" in d.lower():
                    for f in os.listdir(os.path.join(pat, d)):
                        if f.lower().endswith(".exe") and "uninst" not in f.lower():
                            add(comfy_from_path(os.path.join(pat, d, f)))
    log("Looking for ComfyUI Portable and own installs in your folders and drives (this can take a minute)...")
    def is_comfy(d):
        return os.path.isfile(os.path.join(d, "ComfyUI", "main.py")) or (
            os.path.isfile(os.path.join(d, "main.py")) and os.path.isdir(os.path.join(d, "comfy")))
    for root, depth in scan_roots():
        for d in walk_limited(root, depth, stop_at=is_comfy):
            if is_comfy(d):
                c = comfy_from_path(d)
                if c and c.get("launch"):
                    add(c)
    return found


def comfy_portable_asset(vendor, log=print):
    """(name, url, size) of the ComfyUI Portable download that suits this graphics card."""
    with urllib.request.urlopen(urllib.request.Request(COMFY_RELEASES, headers=UA), timeout=60) as r:
        rel = json.loads(r.read().decode())
    assets = [a for a in rel.get("assets") or [] if a.get("name", "").lower().endswith(".7z") and "portable" in a["name"].lower()]
    if not assets:
        raise RuntimeError("no ComfyUI Portable download was found in the latest release")
    want = {"nvidia": "nvidia", "amd": "amd", "intel": "intel"}.get(vendor, "nvidia")
    pick = [a for a in assets if want in a["name"].lower()] or [a for a in assets if "nvidia" in a["name"].lower()] or assets
    pick.sort(key=lambda a: (len(a["name"]), a["name"]))     # the plain build before special variants
    a = pick[0]
    log("ComfyUI %s: %s (%s)" % (rel.get("tag_name", ""), a["name"], human(a.get("size") or 0)))
    return a["name"], a["browser_download_url"], a.get("size") or 0


# ----------------------------------------------------------------------------- LM Studio
def lms_ok(path):
    return bool(path) and os.path.isfile(path) and run([path, "version"], 60)[0] == 0


LMS_NAME = "lms.exe" if WIN else "lms"
LMS_HOME = os.path.join(os.path.expanduser("~"), ".lmstudio", "bin", LMS_NAME)


def lms_near(app_path):
    """The lms command line that comes with an LM Studio install (folder or its program). On Linux LM Studio (an
    AppImage) puts it in ~/.lmstudio/bin the first time it is opened."""
    if not app_path:
        return None
    if not WIN:
        return LMS_HOME if os.path.isfile(LMS_HOME) else None
    folder = os.path.dirname(app_path) if os.path.isfile(app_path) else app_path
    for rel in (r"resources\app\.webpack\lms.exe", r"resources\app\.webpack\bin\lms.exe", "lms.exe", r"bin\lms.exe"):
        p = os.path.join(folder, rel)
        if os.path.isfile(p):
            return p
    return None


def find_lmstudio(log=print):
    """[(label, lms.exe)] of LM Studio installs that answer."""
    out, seen = [], set()
    def add(label, p):
        if p and p.lower() not in seen and lms_ok(p):
            seen.add(p.lower())
            out.append((label, p))
    add("LM Studio command line in your user folder", LMS_HOME)
    for name, loc, icon in uninstall_entries(r"lm studio"):
        add("LM Studio (installed program): " + (loc or os.path.dirname(icon)), lms_near(loc or icon))
    for exe in start_menu_targets(r"lm studio"):
        add("LM Studio: " + os.path.dirname(exe), lms_near(exe))
    for d in ((os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "LM Studio"),
               os.path.join(os.environ.get("ProgramFiles", ""), "LM Studio")) if WIN else ()):
        add("LM Studio: " + d, lms_near(d))
    w = shutil.which("lms")
    if w:
        add("lms on PATH", w)
    return out


def lms_models(lms, tries=3):
    """[(key, vision)] of the models LM Studio has downloaded (language models only), or None when LM Studio did not
    answer (its service can take a while to start, so it is asked again a few times first)."""
    items = None
    for i in range(tries):
        code, out = run([lms, "ls", "--json"], 180)
        if code == 0 and "[" in out:
            try:
                items = json.loads(out[out.index("["):])
                break
            except ValueError:
                pass
        if i + 1 < tries:
            time.sleep(5)
    if not isinstance(items, list):
        return None
    res = []
    for m in items:
        if isinstance(m, dict) and m.get("type") != "embedding" and m.get("modelKey"):
            res.append((m["modelKey"], bool(m.get("vision"))))
    return res


# ----------------------------------------------------------------------------- Python libraries and ffmpeg
CORE_MODULES = {"PIL": "pillow", "numpy": "numpy", "ddgs": "ddgs"}
AUDIO_MODULES = {"torch": "torch", "transformers": "transformers", "faster_whisper": "faster-whisper", "av": "av"}


def missing_modules(mods):
    """Which of these the program's Python cannot import yet (checked in a fresh process, so new .pth files count)."""
    code = "import importlib.util as u, json; print(json.dumps([m for m in %r if u.find_spec(m) is None]))" % list(mods)
    rc, out = run([VENV_PY if os.path.isfile(VENV_PY) else sys.executable, "-c", code], 120)
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return list(mods)


def site_packages_of(python):
    rc, out = run([python, "-c", "import sys, site, json; print(json.dumps([sys.version_info[:2], "
                   "[p for p in sys.path if p.endswith('site-packages')]]))"], 60)
    try:
        ver, paths = json.loads(out.strip().splitlines()[-1])
        return tuple(ver), paths
    except (ValueError, IndexError):
        return None, []


def ffmpeg_candidates(extra_pythons=()):
    out = []
    w = shutil.which("ffmpeg")
    if w:
        out.append(w)
    local = os.path.join(HERE, "tools", "ffmpeg", "ffmpeg.exe" if WIN else "ffmpeg")
    if os.path.isfile(local):
        out.append(local)
    brew = "/home/linuxbrew/.linuxbrew/bin/ffmpeg"     # Homebrew on Linux (not on PATH when opened from the menu)
    if not WIN and os.path.isfile(brew):
        out.append(brew)
    # imageio-ffmpeg (often installed with ComfyUI) carries its own ffmpeg.exe
    for py in extra_pythons:
        ver, paths = site_packages_of(py)
        for sp in paths:
            d = os.path.join(sp, "imageio_ffmpeg", "binaries")
            if os.path.isdir(d):
                out += [os.path.join(d, f) for f in os.listdir(d) if f.lower().startswith("ffmpeg") and
                        (f.lower().endswith(".exe") if WIN else not f.endswith((".txt", ".md")))]
    return [p for i, p in enumerate(out) if p not in out[:i]]


# ----------------------------------------------------------------------------- the window
class Pill(tk.Label):
    def __init__(self, master, text, command, primary=False):
        super().__init__(master, text=text, bg=WHITE if primary else CARD_HI, fg="#111" if primary else TEXT,
                         font=(FONT, 10, "bold" if primary else "normal"), padx=14, pady=6, cursor="hand2")
        self.command, self.primary, self.enabled = command, primary, True
        self.bind("<Button-1>", lambda e: self.enabled and self.command())

    def set_enabled(self, on):
        self.enabled = on
        self.configure(fg=("#111" if self.primary else TEXT) if on else FAINT)


class Wizard:
    def __init__(self, root):
        self.root = root
        self.q = queue.Queue()
        self.busy = False
        self.waiting = []                  # steps asked for while another one was running
        self.cancel = threading.Event()
        self.vendor = None
        self.comfy = None                  # chosen ComfyUI install (dict)
        self.lms = None                    # chosen lms.exe
        self.ffmpeg = None
        self.models = None                 # [(key, vision)] LM Studio has, once read
        self.libs_missing = None           # Python libraries still to install, once checked
        self.hw = None                     # (graphics card, its memory GB, RAM GB)
        self.suggested = (None, None)      # (judge, builder) suggestions for this computer
        self.picture_model = None          # whether the chosen ComfyUI already has a picture model
        self.old = {}
        if os.path.isfile(SETTINGS):
            try:
                self.old = runpy.run_path(SETTINGS).get("SETTINGS", {})
            except Exception:
                self.old = {}
        root.title("Conjure - setup")
        root.configure(bg=BG)
        root.geometry("980x900")
        root.minsize(860, 700)
        self.build()
        self.root.after(100, self.pump)
        self.prefill()
        threading.Thread(target=self.read_hardware, daemon=True).start()
        self.update_disk()

    # ---------------------------------------------------------------- layout
    def card(self, parent, title, question):
        c = tk.Frame(parent, bg=CARD, padx=16, pady=12)
        c.pack(fill="x", pady=(0, 10))
        top = tk.Frame(c, bg=CARD)
        top.pack(fill="x")
        tk.Label(top, text=title, bg=CARD, fg=TEXT, font=(FONT, 12, "bold")).pack(side="left")
        st = tk.Label(top, text="", bg=CARD, fg=MUTED, font=(FONT, 9, "bold"))
        st.pack(side="right")
        tk.Label(c, text=question, bg=CARD, fg=MUTED, font=(FONT, 10), justify="left", anchor="w", wraplength=880).pack(fill="x", pady=(4, 8))
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x")
        detail = tk.Label(c, text="", bg=CARD, fg=TEXT, font=(FONT, 9), justify="left", anchor="w", wraplength=880)
        detail.pack(fill="x", pady=(8, 0))
        return c, row, st, detail

    def build(self):
        head = tk.Frame(self.root, bg=BG)
        head.pack(fill="x", padx=20, pady=(16, 6))
        tk.Label(head, text="Conjure setup", bg=BG, fg=TEXT, font=(FONT, 16, "bold")).pack(side="left")
        tk.Label(self.root, text="Anything already on this computer is used as it is. Only what is missing is downloaded, "
                 "and only after you say so.", bg=BG, fg=MUTED, font=(FONT, 10), anchor="w").pack(fill="x", padx=20)
        self.disk_lbl = tk.Label(self.root, text="", bg=BG, fg=TEXT, font=(FONT, 10, "bold"), anchor="w", justify="left",
                                 wraplength=920)
        self.disk_lbl.pack(fill="x", padx=20, pady=(6, 0))
        # the bottom part (progress, log, save button) stays in view; the steps above it scroll
        bottom = tk.Frame(self.root, bg=BG)
        bottom.pack(side="bottom", fill="x", padx=20, pady=(0, 14))
        holder = tk.Frame(self.root, bg=BG)
        holder.pack(fill="both", expand=True, padx=(20, 8), pady=10)
        canvas = tk.Canvas(holder, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(canvas, bg=BG)
        win = canvas.create_window(0, 0, window=body, anchor="nw")
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width - 4))
        self.root.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units")
                           if str(e.widget).startswith(str(canvas)) else None)

        c, row, self.c_st, self.c_detail = self.card(body, "1. ComfyUI (makes the images and videos)",
                                                     "Do you already have ComfyUI installed (the Desktop app, the Portable version, or your own install)?" if WIN else
                                                     "Do you already have ComfyUI installed (a folder with its main.py and its own Python environment)?")
        self.c_yes = Pill(row, "Yes - find it", self.comfy_find)
        self.c_yes.pack(side="left", padx=(0, 6))
        self.c_browse = Pill(row, "Yes - I'll show you where", self.comfy_browse)
        self.c_browse.pack(side="left", padx=6)
        self.c_no = Pill(row, "No - install ComfyUI Portable for me" if WIN else "No - install ComfyUI for me", self.comfy_install)
        self.c_no.pack(side="left", padx=6)
        self.c_pick = ttk.Combobox(c, state="readonly", width=110)
        self.c_pick.bind("<<ComboboxSelected>>", lambda e: self.comfy_choose(self.c_pick.current()))
        self.c_found = []

        c, row, self.l_st, self.l_detail = self.card(body, "2. LM Studio (runs the judge and the workflow builder)",
                                                     "Do you already have LM Studio installed?")
        self.l_yes = Pill(row, "Yes - find it", self.lms_find)
        self.l_yes.pack(side="left", padx=(0, 6))
        self.l_browse = Pill(row, "Yes - I'll show you where", self.lms_browse)
        self.l_browse.pack(side="left", padx=6)
        self.l_no = Pill(row, "No - install LM Studio for me", self.lms_install)
        self.l_no.pack(side="left", padx=6)
        frow_ = tk.Frame(c, bg=CARD)
        frow_.pack(fill="x", pady=(10, 0))
        tk.Label(frow_, text="LM Studio's models folder:", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(side="left")
        self.lm_dir_lbl = tk.Label(frow_, text=lmstudio_models_dir(), bg=CARD, fg=TEXT, font=(FONT, 9))
        self.lm_dir_lbl.pack(side="left", padx=6)
        Pill(frow_, "Change...", self.lms_pick_models_dir).pack(side="left", padx=6)
        tk.Label(frow_, text="the judge and builder models are downloaded here (it needs room for them)", bg=CARD,
                 fg=FAINT, font=(FONT, 8)).pack(side="left")
        mrow = tk.Frame(c, bg=CARD)
        mrow.pack(fill="x", pady=(10, 0))
        tk.Label(mrow, text="Judge model (must see images):", bg=CARD, fg=MUTED, font=(FONT, 9)).grid(row=0, column=0, sticky="w")
        self.judge_box = ttk.Combobox(mrow, width=48)
        self.judge_box.grid(row=0, column=1, padx=6, sticky="w")
        tk.Label(mrow, text="Builder model (optional, bigger is better):", bg=CARD, fg=MUTED, font=(FONT, 9)).grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.builder_box = ttk.Combobox(mrow, width=48)
        self.builder_box.grid(row=1, column=1, padx=6, sticky="w", pady=(6, 0))
        brow = tk.Frame(c, bg=CARD)
        brow.pack(fill="x", pady=(8, 0))
        self.get_model = Pill(brow, "Download a vision model for the judge", self.lms_get_model)
        self.get_model.pack(side="left")
        self.model_term = tk.Entry(brow, width=28, bg=CARD_HI, fg=TEXT, insertbackground=TEXT, relief="flat", font=(FONT, 10))
        self.model_term.pack(side="left", padx=8, ipady=4)
        tk.Label(brow, text="type the name of any model LM Studio marks as Vision (the eye icon) that fits your "
                 "graphics card", bg=CARD, fg=FAINT, font=(FONT, 8), wraplength=260, justify="left").pack(side="left")
        Pill(brow, "Refresh the model list", self.lms_refresh_models).pack(side="left", padx=6)
        srow = tk.Frame(c, bg=CARD)
        srow.pack(fill="x", pady=(10, 0))
        self.get_suggested = Pill(srow, "Download the suggested models", self.lms_get_suggested, primary=True)
        self.get_suggested.pack(side="left")
        self.sug_lbl = tk.Label(srow, text="Reading your graphics card...", bg=CARD, fg=TEXT, font=(FONT, 9),
                                justify="left", anchor="w", wraplength=640)
        self.sug_lbl.pack(side="left", padx=10, fill="x")
        tk.Label(c, text=WHY_TWO_MODELS, bg=CARD, fg=MUTED, font=(FONT, 9), justify="left", anchor="w",
                 wraplength=880).pack(fill="x", pady=(8, 0))

        c, row, self.p_st, self.p_detail = self.card(body, "3. Python libraries and ffmpeg",
                                                     "Libraries your Python (or ComfyUI's Python) already has are used; only missing ones are installed.")
        self.audio_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row, text="Let the judge hear the sound of videos (PyTorch and speech/sound recognition: about 3 GB, "
                       "less if already installed)", variable=self.audio_var, command=self.update_disk, bg=CARD, fg=TEXT, selectcolor=CARD_HI,
                       activebackground=CARD, activeforeground=TEXT, font=(FONT, 9)).pack(side="left")
        row2 = tk.Frame(c, bg=CARD)
        row2.pack(fill="x", pady=(8, 0))
        self.p_check = Pill(row2, "Check what is missing", self.libs_check)
        self.p_check.pack(side="left")
        self.p_install = Pill(row2, "Install what is missing", self.libs_install)
        self.p_install.pack(side="left", padx=6)

        frow = tk.Frame(bottom, bg=BG)
        frow.pack(fill="x", pady=(0, 8))
        self.shortcut_var = tk.BooleanVar(value=True)
        self.startmenu_var = tk.BooleanVar(value=True)
        for text, var in (("Create a desktop shortcut", self.shortcut_var),
                          ("Add Conjure to the Start menu" if WIN else "Add Conjure to the application menu", self.startmenu_var)):
            tk.Checkbutton(frow, text=text, variable=var, bg=BG, fg=TEXT, selectcolor=CARD_HI, activebackground=BG,
                           activeforeground=TEXT, font=(FONT, 9)).pack(side="left", padx=(0, 10))
        self.f_st = tk.Label(frow, text="", bg=BG, fg=MUTED, font=(FONT, 9, "bold"))
        self.f_st.pack(side="left", padx=12)
        self.finish_btn = Pill(frow, "Save settings and open Conjure", self.finish, primary=True)
        self.finish_btn.pack(side="right")
        prow = tk.Frame(bottom, bg=BG)
        prow.pack(fill="x")
        self.stage = tk.Label(prow, text="Ready", bg=BG, fg=TEXT, font=(FONT, 10, "bold"))
        self.stage.pack(side="left")
        self.cancel_btn = Pill(prow, "Cancel", self.do_cancel)
        self.bar = ttk.Progressbar(bottom, maximum=1000)
        self.bar.pack(fill="x", pady=(4, 6))
        self.log = tk.Text(bottom, height=7, bg=PANEL, fg=MUTED, insertbackground=TEXT, relief="flat", font=("Consolas", 9),
                           wrap="word", highlightthickness=0)
        self.log.pack(fill="both", expand=True)

    # ---------------------------------------------------------------- threading / ui queue
    def ui(self, fn, *a):
        self.q.put((fn, a))

    def pump(self):
        try:
            while True:
                fn, a = self.q.get_nowait()
                fn(*a)
        except queue.Empty:
            pass
        self.root.after(80, self.pump)

    def say(self, text):
        self.ui(self._say, text)

    def _say(self, text):
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")

    def progress(self, got, total, what=""):
        self.ui(self._progress, got, total, what)

    def _progress(self, got, total, what):
        self.bar["value"] = int(1000 * got / total) if total else 0
        if what:
            self.stage.configure(text="%s: %s%s" % (what, human(got), (" of " + human(total)) if total else ""))

    def task(self, title, fn):
        """Run fn in the background (one at a time)."""
        if self.busy:                      # one step at a time: this one starts when the current one ends
            self.waiting.append((title, fn))
            return
        self.busy = True
        self.cancel.clear()
        self.stage.configure(text=title)
        self.cancel_btn.pack(side="right")
        self.bar["value"] = 0
        def go():
            try:
                fn()
            except Exception as e:
                self.say("PROBLEM: %s" % e)
                self.ui(lambda msg=str(e): messagebox.showerror("Setup", "%s\n\n%s" % (title, msg)))
            finally:
                self.ui(self._done)
        threading.Thread(target=go, daemon=True).start()

    def _done(self):
        self.busy = False
        self.cancel_btn.pack_forget()
        self.stage.configure(text="Ready")
        if self.waiting:
            self.task(*self.waiting.pop(0))

    def do_cancel(self):
        self.cancel.set()
        self.say("Cancelling...")

    def ask_folder(self, title, default):
        return filedialog.askdirectory(title=title, initialdir=default, mustexist=False) or None

    def status(self, label, ok, text):
        label.configure(text=("OK  " if ok else "") + text, fg=GOOD if ok else WARN)

    # ---------------------------------------------------------------- what is set already
    def prefill(self):
        launch = self.old.get("comfyui_launch")
        if launch and not str(launch).startswith(r"C:\path\to"):
            if isinstance(launch, list):
                where = next((x for x in launch if str(x).lower().endswith("main.py")), launch[0])
            else:
                where = str(launch).strip('"')
            c = comfy_from_path(where) if where and os.path.exists(where) else None
            if c:
                c["url"] = self.old.get("comfy_base_url") or c.get("url")
                if isinstance(launch, list):
                    c["launch"] = launch
                self.comfy_choose_item(c, note="(from your current settings)")
        lms = self.old.get("lms_bin")
        p = lms[0] if isinstance(lms, list) and lms else lms
        if p and not os.path.isfile(str(p)):
            p = shutil.which(str(p)) or p        # a bare "lms" found on PATH
        if p and os.path.isfile(str(p)):
            self.lms_choose(str(p), note="(from your current settings)")
        for box, key in ((self.judge_box, "judge_model"), (self.builder_box, "builder_model")):
            if self.old.get(key):
                box.set(self.old[key])
        if self.old.get("judge_audio") is False:
            self.audio_var.set(False)

    # ---------------------------------------------------------------- ComfyUI
    def comfy_find(self):
        def work():
            found = find_comfy(self.say)
            self.ui(self._comfy_found, found)
        self.task("Looking for ComfyUI", work)

    def _comfy_found(self, found):
        found = [c for c in found if c.get("launch")]
        self.c_found = found
        if not found:
            self.say("No ComfyUI install was found.")
            if messagebox.askyesno("ComfyUI", "No ComfyUI install was found on this computer.\n\nShow where it is now?"):
                self.comfy_browse()
            return
        self.say("Found %d ComfyUI install(s)." % len(found))
        self.c_pick["values"] = [c["label"] for c in found]
        self.c_pick.pack(fill="x", pady=(8, 0), before=self.c_detail)
        self.c_pick.current(0)
        self.comfy_choose(0)

    def comfy_choose(self, i):
        if 0 <= i < len(self.c_found):
            self.comfy_choose_item(self.c_found[i])

    def comfy_choose_item(self, c, note=""):
        self.comfy = c
        self.status(self.c_st, True, {"desktop": "ComfyUI Desktop", "portable": "ComfyUI Portable", "manual": "ComfyUI"}.get(c["kind"], "ComfyUI"))
        self.c_detail.configure(text="Using: %s %s\nAddress: %s" % (c["label"], note, c.get("url")))
        self.picture_model = None
        def look(c=c):
            found = has_picture_model(c)
            self.ui(self._picture_known, c, found)
        threading.Thread(target=look, daemon=True).start()
        self.update_disk()

    def _picture_known(self, c, found):
        if c is self.comfy:
            self.picture_model = found
            self.update_disk()

    def comfy_browse(self):
        if WIN:
            path = filedialog.askopenfilename(title="Pick ComfyUI: the Desktop app's .exe, the Portable's run_nvidia_gpu.bat, or main.py",
                                              filetypes=[("ComfyUI", "*.exe *.bat *.py"), ("All files", "*.*")])
        else:
            path = filedialog.askopenfilename(title="Pick ComfyUI's main.py", filetypes=[("ComfyUI", "main.py"), ("All files", "*")])
        if not path:
            path = filedialog.askdirectory(title="...or pick the ComfyUI folder")
        if not path:
            return
        c = comfy_from_path(path)
        if not c or not c.get("launch"):
            messagebox.showwarning("ComfyUI", "That does not look like a ComfyUI install%s." % (
                " (its Python environment, venv, was not found next to it)" if c else ""))
            return
        self.comfy_choose_item(c)

    def comfy_install(self):
        if not WIN:
            return self.comfy_install_linux()
        if self.comfy and not messagebox.askyesno("ComfyUI", "ComfyUI is already set:\n%s\n\nInstall a new ComfyUI Portable anyway?" % self.comfy["label"]):
            return
        def work():
            vendor = self.vendor or gpu_vendor()
            self.vendor = vendor
            self.say("Graphics card: %s" % (vendor or "unknown"))
            name, url, size = comfy_portable_asset(vendor, self.say)
            self.ui(self._comfy_install_ask, name, url, size)
        self.task("Finding the latest ComfyUI Portable", work)

    def _comfy_install_ask(self, name, url, size):
        folder = self.ask_folder("Folder to install ComfyUI Portable into (a 'ComfyUI_windows_portable' folder is made inside)",
                                 os.path.splitdrive(HERE)[0] + "\\")
        if not folder:
            return
        need = size * 2.2
        free = shutil.disk_usage(folder if os.path.isdir(folder) else os.path.splitdrive(folder)[0] + "\\").free
        if free < need and not messagebox.askyesno("ComfyUI", "That drive has %s free; ComfyUI needs about %s while installing "
                                                   "(plus room for models). Continue?" % (human(free), human(need))):
            return
        if not messagebox.askyesno("ComfyUI", "Download %s (%s) from github.com/comfyanonymous/ComfyUI and unpack it into\n%s ?"
                                   % (name, human(size), folder)):
            return
        def work():
            os.makedirs(folder, exist_ok=True)
            tmp = tempfile.mkdtemp(prefix="judge_setup_")
            try:
                seven = os.path.join(tmp, "7zr.exe")
                self.say("Downloading the 7-Zip unpacker (7zr.exe, from 7-zip.org)...")
                download(SEVEN_ZIP, seven, cancel=self.cancel)
                arch = os.path.join(tmp, name)
                self.say("Downloading %s ..." % name)
                download(url, arch, lambda g, t: self.progress(g, t, "Downloading ComfyUI"), self.cancel)
                self.say("Unpacking into %s (a few minutes)..." % folder)
                self.ui(lambda: self.stage.configure(text="Unpacking ComfyUI..."))
                code, out = run([seven, "x", arch, "-o" + folder, "-y"], timeout=3600)
                if code != 0:
                    raise RuntimeError("unpacking failed: %s" % out[-500:])
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            root = next((os.path.join(folder, d) for d in os.listdir(folder)
                         if os.path.isfile(os.path.join(folder, d, "ComfyUI", "main.py"))), folder)
            c = comfy_from_path(root)
            if not c:
                raise RuntimeError("ComfyUI was unpacked, but its main.py was not found in %s" % folder)
            self.say("ComfyUI Portable is installed in %s" % root)
            self.ui(self.comfy_choose_item, c, "(just installed)")
        self.task("Installing ComfyUI Portable", work)

    def comfy_install_linux(self):
        """Linux has no ComfyUI Portable: ComfyUI's own way is its source, a Python environment of its own, PyTorch for
        the graphics card (CUDA for NVIDIA, ROCm for AMD, else the CPU build) and its requirements."""
        if self.comfy and not messagebox.askyesno("ComfyUI", "ComfyUI is already set:\n%s\n\nInstall a new ComfyUI anyway?" % self.comfy["label"]):
            return
        folder = self.ask_folder("Folder to install ComfyUI into (a 'ComfyUI' folder is made inside)", os.path.expanduser("~"))
        if not folder:
            return
        root = os.path.join(folder, "ComfyUI")
        if os.path.exists(root):
            messagebox.showwarning("ComfyUI", "%s already exists. Pick another folder, or choose it with 'Yes - I'll show you "
                                   "where'." % root)
            return
        need = SIZE_COMFY_PORTABLE * 1024 ** 3
        free = shutil.disk_usage(folder if os.path.isdir(folder) else os.path.expanduser("~")).free
        if free < need and not messagebox.askyesno("ComfyUI", "That drive has %s free; ComfyUI needs about %s (plus room for "
                                                   "models). Continue?" % (human(free), human(need))):
            return
        if not messagebox.askyesno("ComfyUI", "Download ComfyUI from github.com/comfyanonymous/ComfyUI into\n%s\n\nand install "
                                   "PyTorch and ComfyUI's other libraries for it (about %s in all)?" % (root, human(need))):
            return
        base = getattr(sys, "_base_executable", None) or sys.executable

        def work():
            vendor = self.vendor or gpu_vendor()
            self.vendor = vendor
            self.say("Graphics card: %s" % (vendor or "unknown"))
            tmp = tempfile.mkdtemp(prefix="judge_setup_")
            try:
                z = os.path.join(tmp, "comfyui.zip")
                self.say("Downloading ComfyUI...")
                download(COMFY_SOURCE, z, lambda g, t: self.progress(g, t, "Downloading ComfyUI"), self.cancel)
                with zipfile.ZipFile(z) as zf:
                    top = zf.namelist()[0].split("/")[0]
                    zf.extractall(tmp)
                shutil.move(os.path.join(tmp, top), root)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            self.say("Making ComfyUI's Python environment in %s ..." % os.path.join(root, "venv"))
            code, out = run([base, "-m", "venv", os.path.join(root, "venv")], 600)
            py = venv_python(os.path.join(root, "venv"))
            if code != 0 or not os.path.isfile(py):
                raise RuntimeError("could not make ComfyUI's Python environment: %s" % out[-300:])
            def pip(args, what):
                self.say("pip install %s" % " ".join(args))
                p = subprocess.Popen([py, "-m", "pip", "install", "--disable-pip-version-check"] + args,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace")
                for line in p.stdout:
                    if self.cancel.is_set():
                        p.kill()
                        raise RuntimeError("cancelled")
                    line = line.rstrip()
                    if line and not line.startswith("  ") and "Requirement already satisfied" not in line:
                        self.ui(lambda l=line: self.stage.configure(text=what + ": " + l[:90]))
                if p.wait() != 0:
                    raise RuntimeError("pip could not install %s" % what)
            torch = ["torch", "torchvision", "torchaudio"]
            if vendor == "nvidia":
                for tag in TORCH_INDEXES:
                    try:
                        pip(torch + ["--index-url", "https://download.pytorch.org/whl/" + tag], "PyTorch (%s)" % tag)
                        break
                    except RuntimeError as e:
                        if "cancelled" in str(e):
                            raise
                        self.say("PyTorch %s did not install, trying the next one..." % tag)
                else:
                    raise RuntimeError("PyTorch could not be installed")
            elif vendor == "amd":
                pip(torch + ["--index-url", "https://download.pytorch.org/whl/" + ROCM_INDEX], "PyTorch (ROCm)")
            else:
                self.say("No NVIDIA or AMD card was found: installing PyTorch for the CPU (pictures will be slow).")
                pip(torch + ["--index-url", "https://download.pytorch.org/whl/cpu"], "PyTorch (CPU)")
            pip(["-r", os.path.join(root, "requirements.txt")], "ComfyUI's libraries")
            c = comfy_from_path(root)
            if not c:
                raise RuntimeError("ComfyUI was installed, but its main.py was not found in %s" % root)
            self.say("ComfyUI is installed in %s" % root)
            self.ui(self.comfy_choose_item, c, "(just installed)")
        self.task("Installing ComfyUI", work)

    # ---------------------------------------------------------------- LM Studio
    def lms_find(self):
        def work():
            found = find_lmstudio(self.say)
            self.ui(self._lms_found, found)
        self.task("Looking for LM Studio", work)

    def _lms_found(self, found):
        if not found:
            self.say("LM Studio was not found.")
            if messagebox.askyesno("LM Studio", "LM Studio was not found on this computer.\n\nShow where it is now?"):
                self.lms_browse()
            return
        self.say("Found LM Studio: %s" % found[0][1])
        self.lms_choose(found[0][1])

    def lms_choose(self, path, note=""):
        self.lms = path
        self.status(self.l_st, True, "LM Studio")
        self.l_detail.configure(text="Using: %s %s" % (path, note))
        self.update_disk()
        self.lms_refresh_models()

    def lms_browse(self):
        if WIN:
            path = filedialog.askopenfilename(title="Pick 'LM Studio.exe' (or lms.exe)", filetypes=[("Programs", "*.exe"), ("All files", "*.*")])
        else:
            path = filedialog.askopenfilename(title="Pick LM Studio (its .AppImage) or its 'lms' command line")
        if not path and WIN:
            path = filedialog.askdirectory(title="...or pick the LM Studio folder")
        if not path:
            return
        cand = path if os.path.basename(path).lower() == LMS_NAME else lms_near(path)
        if not cand:
            cand = LMS_HOME if os.path.isfile(LMS_HOME) else None
        if not lms_ok(cand):
            messagebox.showwarning("LM Studio", "LM Studio's command line (%s) was not found there or does not answer.\n"
                                   "Open LM Studio once, then try again." % LMS_NAME)
            return
        self.lms_choose(cand)

    def lms_install(self):
        if self.lms and not messagebox.askyesno("LM Studio", "LM Studio is already set:\n%s\n\nInstall it again anyway?" % self.lms):
            return
        if not WIN:
            return self.lms_install_linux()
        folder = self.ask_folder("Folder to install LM Studio into", os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"))
        if not folder:
            return
        folder = folder if os.path.basename(folder).lower() == "lm studio" else os.path.join(folder, "LM Studio")
        if not messagebox.askyesno("LM Studio", "Download the LM Studio installer from lmstudio.ai (about 500 MB) and install it into\n%s ?\n\n"
                                   "By installing it you accept LM Studio's terms of use (lmstudio.ai)." % folder):
            return
        def work():
            tmp = tempfile.mkdtemp(prefix="judge_setup_")
            try:
                inst = os.path.join(tmp, "LM-Studio-Setup.exe")
                self.say("Downloading LM Studio...")
                download(LMSTUDIO_INSTALLER, inst, lambda g, t: self.progress(g, t, "Downloading LM Studio"), self.cancel)
                self.say("Installing LM Studio into %s ..." % folder)
                self.ui(lambda: self.stage.configure(text="Installing LM Studio..."))
                subprocess.run([inst, "/S", "/D=" + folder], timeout=1800)     # /D must be last and unquoted (NSIS)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            lms = lms_near(folder)
            if lms:
                self.say("Setting up LM Studio's command line (lms bootstrap)...")
                code, out = run([lms, "bootstrap"], 300)
                self.say(out.strip()[-400:])
            for cand in (LMS_HOME, lms):
                if lms_ok(cand):
                    self.ui(self.lms_choose, cand, "(just installed)")
                    return
            self.say("LM Studio is installed, but its command line does not answer yet. Open LM Studio once, close it, "
                     "then press 'Yes - find it'.")
            app = os.path.join(folder, "LM Studio.exe")
            if os.path.isfile(app):
                subprocess.Popen([app])
        self.task("Installing LM Studio", work)

    def lms_install_linux(self):
        """LM Studio for Linux is one AppImage file: downloaded into a folder you pick and made runnable. Opened once,
        it puts its command line (lms) in ~/.lmstudio/bin."""
        folder = self.ask_folder("Folder to put LM Studio in", os.path.expanduser("~/Applications"))
        if not folder:
            return
        app = os.path.join(folder, "LM-Studio.AppImage")
        if not messagebox.askyesno("LM Studio", "Download LM Studio for Linux from lmstudio.ai (about 1 GB) into\n%s ?\n\n"
                                   "By installing it you accept LM Studio's terms of use (lmstudio.ai)." % app):
            return
        def work():
            os.makedirs(folder, exist_ok=True)
            self.say("Downloading LM Studio...")
            download(LMSTUDIO_APPIMAGE, app, lambda g, t: self.progress(g, t, "Downloading LM Studio"), self.cancel)
            os.chmod(app, 0o755)
            self.say("Opening LM Studio once, so it sets up its command line...")
            try:
                subprocess.Popen([app], start_new_session=True)
            except OSError as e:
                self.say("LM Studio could not be opened (%s). AppImages need FUSE: on Ubuntu, 'sudo apt install libfuse2'." % e)
            for _ in range(60):
                if lms_ok(LMS_HOME):
                    self.say("LM Studio's command line is ready.")
                    self.ui(self.lms_choose, LMS_HOME, "(just installed)")
                    return
                time.sleep(5)
            self.say("LM Studio is downloaded to %s, but its command line is not there yet. Open LM Studio, wait until its "
                     "window is up, then press 'Yes - find it'." % app)
        self.task("Installing LM Studio", work)

    def lms_refresh_models(self):
        if not self.lms:
            return
        lms = self.lms
        def work():
            models = lms_models(lms)
            self.ui(self._lms_models, models)
        self.task("Reading LM Studio's models", work)

    def _lms_models(self, models):
        if models is None:
            self.say("LM Studio did not answer when asked for its models. Press 'Refresh the model list' to ask again "
                     "(if LM Studio is starting or updating, wait for it first).")
            self.status(self.l_st, False, "could not read the models")
            return
        self.models = models
        self.show_suggestions()
        self.update_disk()
        vision = [k for k, v in models if v]
        allm = [k for k, v in models]
        self.judge_box["values"] = vision
        self.builder_box["values"] = ["(same as the judge)"] + allm
        if vision and self.judge_box.get() not in vision:
            self.judge_box.set(vision[0])
        if not self.builder_box.get():
            self.builder_box.set("(same as the judge)")
        if vision:
            self.say("LM Studio has %d model(s), %d can see images: %s" % (len(allm), len(vision), ", ".join(vision)))
            self.status(self.l_st, True, "LM Studio")
        else:
            self.say("LM Studio has no model that can see images. The judge needs one: press 'Download a vision model'.")
            self.status(self.l_st, False, "needs a vision model")

    def lms_get_model(self):
        if not self.lms:
            messagebox.showinfo("LM Studio", "Set up LM Studio first.")
            return
        term = self.model_term.get().strip()
        if not term:
            messagebox.showinfo("LM Studio", "Type the name of a vision model first: in LM Studio's model search, the ones "
                                "that can see pictures carry the Vision (eye) icon. Pick one that fits your graphics "
                                "card's memory.")
            return
        if not messagebox.askyesno("LM Studio", "Download the model '%s' with LM Studio (usually 5-10 GB)?" % term):
            return
        lms = self.lms
        def work():
            self._lms_get(lms, term)
            models = lms_models(lms)
            self.ui(self._lms_models, models)
        self.task("Downloading a model for the judge", work)

    def lms_pick_models_dir(self):
        old = lmstudio_models_dir()
        folder = filedialog.askdirectory(title="Folder for LM Studio's models", initialdir=old if os.path.isdir(old) else None,
                                         mustexist=False)
        folder = os.path.normpath(folder) if folder else folder
        if not folder or os.path.normcase(os.path.normpath(folder)) == os.path.normcase(os.path.normpath(old)):
            return
        while lmstudio_running():
            if not messagebox.askretrycancel("LM Studio", "LM Studio is open. It keeps its settings while it runs, so the "
                                             "models folder can only be changed while it is closed.\n\nQuit LM Studio "
                                             "(also from its icon by the clock, if it has one there), then press Retry."):
                return
        try:
            set_lmstudio_models_dir(folder)
        except Exception as e:
            messagebox.showerror("LM Studio", "Could not change LM Studio's models folder: %s" % e)
            return
        self.say("LM Studio's models folder is now %s (it was %s)." % (folder, old))
        if os.path.isdir(old) and any(os.scandir(old)):
            self.say("Models already in %s stay there, and LM Studio no longer lists them. To keep using them, move "
                     "their folders into %s." % (old, folder))
        self.lm_dir_lbl.configure(text=lmstudio_models_dir())
        self.update_disk()
        if self.lms:
            self.lms_refresh_models()

    def _lms_get(self, lms, term):
        """Download one model with LM Studio's command line. True when it worked."""
        self.say("lms get %s ..." % term)
        p = subprocess.Popen([lms, "get", term, "--yes"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        for line in p.stdout:
            if self.cancel.is_set():
                p.kill()
                break
            line = line.strip()
            if line and not re.search(r"^\W*\d+(\.\d+)?%", line):
                self.say(line[:300])
            m = re.search(r"(\d+(?:\.\d+)?)%", line)
            if m:
                self.progress(float(m.group(1)) * 10, 1000, "Downloading %s" % term)
        p.wait()
        if p.returncode != 0:
            self.say("That did not work. You can also download a model in LM Studio itself (Discover tab), then press "
                     "'Refresh the model list'.")
            return False
        return True

    # ---------------------------------------------------------------- suggested models
    def read_hardware(self):
        name, vram = graphics_memory()
        ram = system_ram_gb()
        sug = check_catalog(load_suggestions(), self.say)
        self.ui(self._hardware_known, name, vram, ram, sug)

    def _hardware_known(self, name, vram, ram, sug):
        self.hw = (name, vram, ram)
        self.suggested = pick_models(sug, vram, ram)
        self.say("Graphics card: %s (%s graphics memory), %.0f GB RAM" % (
            name or "not found", ("%.0f GB" % vram) if vram else "unknown", ram))
        self.show_suggestions()
        self.update_disk()

    def _have(self, name):
        return bool(self.models) and any(k == name or k.split("@")[0] == name for k, _ in self.models)

    def show_suggestions(self):
        if not self.hw:
            return
        name, vram, ram = self.hw
        judge, builder = self.suggested
        if not judge:
            self.sug_lbl.configure(text="No suggestion (setup/model_suggestions.json is missing or empty).")
            self.get_suggested.set_enabled(False)
            return
        card = "%s, %.0f GB graphics memory" % (name, vram) if vram else "graphics memory unknown, sized by your RAM"
        mark = lambda e: " - already downloaded" if self._have(e["name"]) else ""
        lines = ["Suggested for your computer (%s; %.0f GB RAM):" % (card, ram),
                 "Judge: %s (about %.1f GB)%s" % (judge["name"], judge["gb"], mark(judge)),
                 ("Builder: %s (about %.1f GB)%s" % (builder["name"], builder["gb"], mark(builder))) if builder else
                 "Builder: the judge builds too (no bigger model fits well)"]
        self.sug_lbl.configure(text="\n".join(lines))
        self.model_term.delete(0, "end")
        self.model_term.insert(0, judge["name"])
        self.get_suggested.set_enabled(True)

    def lms_get_suggested(self):
        if not self.lms:
            messagebox.showinfo("LM Studio", "Set up LM Studio first.")
            return
        judge, builder = self.suggested
        if not judge:
            return
        want = [e for e in (judge, builder) if e and not self._have(e["name"])]
        if not want:
            self._use_suggested()
            self.say("The suggested models are already downloaded - they are chosen.")
            return
        if not messagebox.askyesno("LM Studio", "Download with LM Studio:\n\n%s\n\nAbout %.1f GB in all, into LM Studio's models "
                                   "folder." % ("\n".join("%s (about %.1f GB)" % (e["name"], e["gb"]) for e in want),
                                                sum(e["gb"] for e in want))):
            return
        lms = self.lms
        def work():
            for e in want:
                if self.cancel.is_set() or not self._lms_get(lms, e["name"]):
                    break
            models = lms_models(lms)
            self.ui(self._lms_models, models)
            self.ui(self._use_suggested)
        self.task("Downloading the suggested models", work)

    def _use_suggested(self):
        judge, builder = self.suggested
        keys = [k for k, _ in self.models or []]
        def key(e):
            return next((k for k in keys if k == e["name"] or k.split("@")[0] == e["name"]), None)
        if judge and key(judge):
            self.judge_box.set(key(judge))
            self.status(self.l_st, True, "LM Studio")
        if builder and key(builder):
            self.builder_box.set(key(builder))
        elif not builder:
            self.builder_box.set("(same as the judge)")

    # ---------------------------------------------------------------- disk space
    def update_disk(self):
        """The space still needed for what is missing (rough), against the free space where it goes."""
        need, parts = 0.0, []
        def add(gb, what):
            nonlocal need
            need += gb
            parts.append("%s %s" % (what, ("%.1f GB" % gb) if gb < 10 else ("%.0f GB" % gb)))
        if not self.comfy:
            add(SIZE_COMFY_PORTABLE, "ComfyUI Portable")
        if not self.lms:
            add(SIZE_LMSTUDIO, "LM Studio")
        judge, builder = self.suggested
        vision = [k for k, v in self.models or [] if v]
        if self.models is None or not vision:
            add(judge["gb"] if judge else 7.0, "judge model")
        if builder and not self._have(builder["name"]) and not (self.models and self.builder_box.get() in
                                                                [k for k, _ in self.models]):
            add(builder["gb"], "builder model")
        miss = self.libs_missing
        audio = bool(self.audio_var.get()) if hasattr(self, "audio_var") else False
        if miss is None or any(m in CORE_MODULES for m in miss):
            add(SIZE_LIBS, "Python libraries")
        if audio and (miss is None or any(m in AUDIO_MODULES for m in miss)):
            add(SIZE_AUDIO, "sound judging")
        if not self.ffmpeg:
            add(SIZE_FFMPEG, "ffmpeg")
        later = "" if self.picture_model else (
            " Your first run also asks to download a picture model if ComfyUI has none: about %d-%d GB more." % SIZE_PICTURE_MODEL)
        frees = []
        for label, path in (("this folder", HERE), ("LM Studio's models", lmstudio_models_dir()),
                            ("ComfyUI", (self.comfy or {}).get("root"))):
            gb = free_gb(path) if path else None
            if gb is not None:
                drive = os.path.splitdrive(os.path.abspath(path))[0] or path
                if not any(f.startswith(drive) for f in frees):
                    frees.append("%s %.0f GB free" % (drive, gb))
        text = ("Disk space still needed: about %.0f GB (%s)." % (need, ", ".join(parts)) if parts else
                "Nothing more to download for the setup.") + later + ("  Free: " + ", ".join(frees) if frees else "")
        # LM Studio keeps its models in the user folder unless told otherwise: say so when they would not fit there
        lm_need = sum(e["gb"] for e in (judge, builder) if e and not self._have(e["name"]))
        lm_dir = lmstudio_models_dir()
        home = free_gb(lm_dir)
        short = home is not None and lm_need and lm_need + 2 > home
        if short:
            text += ("\nLM Studio keeps its models in %s, whose drive has only %.0f GB free for about %.0f GB of models: free "
                     "up space there, or press Change... next to LM Studio's models folder before downloading them."
                     % (lm_dir, home, lm_need))
        self.disk_lbl.configure(text=text, fg=WARN if short or (need > (free_gb(HERE) or 1e9)) else TEXT)

    # ---------------------------------------------------------------- libraries
    def comfy_python(self):
        c = self.comfy or {}
        if c.get("python") and os.path.isfile(c["python"]):
            return c["python"]
        if c.get("kind") == "desktop":
            p = venv_python(os.path.join(os.path.expanduser("~"), "Documents", "ComfyUI", ".venv"))
            if os.path.isfile(p):
                return p
        return None

    def libs_check(self):
        audio = self.audio_var.get()          # read here: tkinter values cannot be read from the helper thread
        def work():
            mods = dict(CORE_MODULES, **(AUDIO_MODULES if audio else {}))
            miss = missing_modules(mods)
            self.say("Already available: %s" % (", ".join(m for m in mods if m not in miss) or "none"))
            self.say("Missing: %s" % (", ".join(mods[m] for m in miss) or "nothing"))
            self.ui(lambda: self.status(self.p_st, not miss, "libraries ready" if not miss else "%d to install" % len(miss)))
            self.ui(self._libs_known, miss)
        self.task("Checking Python libraries", work)

    def _libs_known(self, miss):
        self.libs_missing = miss
        self.update_disk()

    def link_comfy_libs(self):
        """Let the program use libraries from ComfyUI's own Python (same Python version only); they come last, so the
        program's own copies win. Kept only if the result imports cleanly."""
        py = self.comfy_python()
        if not py:
            return False
        ver, paths = site_packages_of(py)
        mine, _ = site_packages_of(VENV_PY)
        if not ver or ver != mine or not paths:
            self.say("ComfyUI's Python is version %s and this program's is %s, so its libraries cannot be shared." % (
                ".".join(map(str, ver or ())), ".".join(map(str, mine or ()))))
            return False
        venv_sp = [p for p in site_packages_of(VENV_PY)[1] if os.path.abspath(p).lower().startswith(os.path.join(HERE, "venv").lower())]
        if not venv_sp:
            return False
        pth = os.path.join(venv_sp[0], "zz_comfyui_libraries.pth")
        with open(pth, "w", encoding="utf-8") as fh:
            fh.write("\n".join(paths) + "\n")
        rc, out = run([VENV_PY, "-c", "import torch, numpy; print(torch.__version__)"], 300)
        if rc != 0:
            os.remove(pth)
            self.say("ComfyUI's libraries do not load together with this program's, so they are not shared.")
            return False
        self.say("Using the libraries ComfyUI already has (PyTorch %s) - no need to download them again." % out.strip().splitlines()[-1])
        return True

    def libs_install(self):
        audio = self.audio_var.get()
        def pip(args, what):
            self.say("pip install %s" % " ".join(args))
            p = subprocess.Popen([VENV_PY, "-m", "pip", "install", "--disable-pip-version-check"] + args, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
            for line in p.stdout:
                if self.cancel.is_set():
                    p.kill()
                    raise RuntimeError("cancelled")
                line = line.rstrip()
                if line and not line.startswith("  ") and "Requirement already satisfied" not in line:
                    self.say(line[:200])
                    self.ui(lambda l=line: self.stage.configure(text=what + ": " + l[:90]))
            if p.wait() != 0:
                raise RuntimeError("pip could not install %s" % what)

        def work():
            mods = dict(CORE_MODULES, **(AUDIO_MODULES if audio else {}))
            miss = missing_modules(mods)
            if audio and "torch" in miss and self.link_comfy_libs():
                miss = missing_modules(mods)
            if not miss:
                self.say("Every library is already installed - nothing to download.")
            core = [CORE_MODULES[m] for m in miss if m in CORE_MODULES]
            if core:
                pip(core, "Installing libraries")
            if audio and "torch" in miss:
                vendor = self.vendor or gpu_vendor()
                self.vendor = vendor
                if vendor == "nvidia":
                    for tag in TORCH_INDEXES:
                        try:
                            pip(["torch", "--index-url", "https://download.pytorch.org/whl/" + tag], "Installing PyTorch (%s)" % tag)
                            break
                        except RuntimeError as e:
                            if "cancelled" in str(e):
                                raise
                            self.say("PyTorch %s did not install, trying the next one..." % tag)
                    else:
                        raise RuntimeError("PyTorch could not be installed")
                else:
                    pip(["torch"], "Installing PyTorch")
            rest = [AUDIO_MODULES[m] for m in miss if m in AUDIO_MODULES and m != "torch"] if audio else []
            if rest:
                pip(rest, "Installing sound recognition")
            if audio:
                done = os.path.isdir(os.path.join(HERE, "audio_models")) and os.listdir(os.path.join(HERE, "audio_models"))
                if not done:
                    self.say("Downloading the sound-recognition models (about 1 GB, once)...")
                    self.ui(lambda: self.stage.configure(text="Downloading the sound-recognition models..."))
                    settings = SETTINGS
                    if not os.path.isfile(settings):          # not saved yet: an empty one, so the script does not stop to make one
                        settings = os.path.join(tempfile.gettempdir(), "judge_setup_settings.py")
                        with open(settings, "w", encoding="utf-8") as fh:
                            fh.write("SETTINGS = {}\n")
                    rc, out = run([VENV_PY, os.path.join(HERE, "comfy_judge_loop.py"), "--setup-audio", "--settings", settings],
                                  3600, cwd=HERE)
                    self.say(out.strip()[-500:])
            left = missing_modules(mods)
            self.ui(lambda: self.status(self.p_st, not left, "libraries ready" if not left else "still missing: " + ", ".join(left)))
            self.find_ffmpeg()
        self.task("Installing Python libraries", work)

    def find_ffmpeg(self):
        extra = [p for p in (self.comfy_python(), VENV_PY) if p]
        c = ffmpeg_candidates(extra)
        if c:
            self.ffmpeg = c[0]
            self.say("ffmpeg (needed to look at videos): %s" % c[0])
            self.ui(lambda: self.p_detail.configure(text="ffmpeg: %s" % c[0]))
            self.ui(self.update_disk)
            return
        self.ui(self._ffmpeg_ask)

    def _ffmpeg_ask(self):
        if not WIN:                      # Linux: ffmpeg comes from the system's own packages
            # atomic Fedora (Silverblue, Bluefin, Bazzite...) cannot use dnf on the system: Homebrew is the usual way
            managers = (("apt-get", "sudo apt install ffmpeg"), ("dnf", "sudo dnf install ffmpeg"),
                        ("pacman", "sudo pacman -S ffmpeg"), ("zypper", "sudo zypper install ffmpeg"))
            if os.path.exists("/run/ostree-booted"):
                managers = (("brew", "brew install ffmpeg"),)
            pm = next(((m, c) for m, c in managers if shutil.which(m)), (None, "your system's package manager"))
            messagebox.showinfo("ffmpeg", "ffmpeg (used to look at videos) is not on this computer.\n\nInstall it with:\n\n"
                                "%s\n\nthen press 'Check what is missing' again." % pm[1])
            self.p_detail.configure(text="ffmpeg: not installed - install it with: %s" % pm[1])
            return
        if not messagebox.askyesno("ffmpeg", "ffmpeg (used to look at videos) is not on this computer.\n\n"
                                   "Download it from gyan.dev (about 100 MB) into this program's 'tools' folder?"):
            self.p_detail.configure(text="ffmpeg: not installed - videos cannot be judged until it is")
            return
        def work():
            tmp = tempfile.mkdtemp(prefix="judge_setup_")
            try:
                z = os.path.join(tmp, "ffmpeg.zip")
                download(FFMPEG_ZIP, z, lambda g, t: self.progress(g, t, "Downloading ffmpeg"), self.cancel)
                dest = os.path.join(HERE, "tools", "ffmpeg")
                os.makedirs(dest, exist_ok=True)
                with zipfile.ZipFile(z) as zf:
                    for n in zf.namelist():
                        if n.lower().endswith("/bin/ffmpeg.exe"):
                            with zf.open(n) as src, open(os.path.join(dest, "ffmpeg.exe"), "wb") as out:
                                shutil.copyfileobj(src, out)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            self.find_ffmpeg()
        self.task("Installing ffmpeg", work)

    # ---------------------------------------------------------------- finish
    def finish(self):
        problems = []
        if not self.comfy:
            problems.append("ComfyUI is not set (step 1)")
        if not self.lms:
            problems.append("LM Studio is not set (step 2)")
        judge = self.judge_box.get().strip()
        if not judge:
            problems.append("no judge model is chosen (step 2)")
        if problems and not messagebox.askyesno("Setup", "Not finished yet:\n- " + "\n- ".join(problems) + "\n\nSave the settings anyway?"):
            return
        builder = self.builder_box.get().strip()
        values = dict(self.old)
        if self.comfy:
            values["comfyui_launch"] = self.comfy["launch"]
            values["comfy_base_url"] = self.comfy.get("url") or "http://127.0.0.1:8188"
        if self.lms:
            values["lms_bin"] = [self.lms]
        if judge:
            values["judge_model"] = judge
        values["builder_model"] = "" if builder.startswith("(same") else builder
        if self.ffmpeg:
            values["ffmpeg_bin"] = self.ffmpeg
        values["judge_audio"] = bool(self.audio_var.get()) and not missing_modules(AUDIO_MODULES)
        values.setdefault("workflow_mode", "build")
        try:
            import comfy_judge_loop as judge_mod
            if os.path.isfile(SETTINGS):
                os.replace(SETTINGS, SETTINGS + ".bak")
            judge_mod.write_settings(SETTINGS, values)
        except Exception as e:
            messagebox.showerror("Setup", "Could not save the settings: %s" % e)
            return
        self.say("Settings saved to %s" % SETTINGS)
        exe = self.make_launcher()
        if self.shortcut_var.get():
            self.make_shortcut(exe, "Desktop")
        if self.startmenu_var.get():
            self.make_shortcut(exe, "Programs")
        self.status(self.f_st, True, "saved")
        gui = os.path.join(HERE, "comfy_judge_gui.py")
        pyw = venv_python(os.path.join(HERE, "venv"), windowless=True)
        if os.path.isfile(gui) and messagebox.askyesno("Setup", "Setup is finished. Open Conjure now?"):
            subprocess.Popen([pyw if os.path.isfile(pyw) else VENV_PY, gui], cwd=HERE)
            self.root.destroy()

    def make_launcher(self):
        if not WIN:                           # Linux: conjure.sh comes with the program; it only needs to be runnable
            sh = os.path.join(HERE, "conjure.sh")
            if os.path.isfile(sh):
                os.chmod(sh, 0o755)
                return sh
            return None
        """Build Conjure.exe next to the program with the C# compiler that comes with Windows (.NET Framework 4), so
        Conjure opens with a double-click and no console window. Returns its path, or None if it could not be built."""
        exe = os.path.join(HERE, "Conjure.exe")
        src = os.path.join(HERE, "setup", "launcher.cs")
        windir = os.environ.get("WINDIR") or r"C:\Windows"
        csc = next((c for c in (os.path.join(windir, "Microsoft.NET", fw, "v4.0.30319", "csc.exe")
                                for fw in ("Framework64", "Framework")) if os.path.isfile(c)), None)
        if not (csc and os.path.isfile(src)):
            self.say("Conjure.exe was not made (%s) - the shortcut opens Conjure directly instead." %
                     ("the C# compiler that comes with Windows was not found" if not csc else "setup\\launcher.cs is missing"))
            return None
        tmp = exe + ".new"
        cmd = [csc, "/nologo", "/target:winexe", "/optimize+", "/out:" + tmp, "/reference:System.Windows.Forms.dll"]
        ico = os.path.join(HERE, "conjure.ico")
        if os.path.isfile(ico):
            cmd.append("/win32icon:" + ico)
        code, out = run(cmd + [src], 120)
        if code != 0 or not os.path.isfile(tmp):
            self.say("Could not make Conjure.exe: %s" % out.strip()[:300])
            try:
                os.remove(tmp)
            except OSError:
                pass
            return exe if os.path.isfile(exe) else None
        try:
            os.replace(tmp, exe)
        except OSError:                       # the old one is open: it still works, so keep it
            try:
                os.remove(tmp)
            except OSError:
                pass
            self.say("Conjure.exe is in use, so the one already there is kept.")
            return exe
        self.say("Made Conjure.exe - double-click it to open Conjure.")
        return exe

    def make_shortcut_linux(self, exe, where, folder=None):
        """A .desktop file: on the desktop, or in the application menu (~/.local/share/applications)."""
        name = "desktop shortcut" if where == "Desktop" else "application menu entry"
        if not folder:
            if where == "Desktop":
                code, out = run(["xdg-user-dir", "DESKTOP"], 30)
                folder = out.strip() if code == 0 and out.strip() else os.path.expanduser("~/Desktop")
            else:
                folder = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "applications")
        target = exe or os.path.join(HERE, "conjure.sh")
        icon = os.path.join(HERE, "conjure.png")
        text = ("[Desktop Entry]\nType=Application\nName=Conjure\nComment=Make pictures and videos with ComfyUI\n"
                "Exec=\"%s\"\nPath=%s\nIcon=%s\nTerminal=false\nCategories=Graphics;\n" % (target, HERE, icon))
        try:
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, "conjure.desktop")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.chmod(path, 0o755)
            if where == "Desktop" and shutil.which("gio"):       # GNOME only starts desktop files marked trusted
                run(["gio", "set", path, "metadata::trusted", "true"], 30)
            self.say("%s made: %s" % (name[0].upper() + name[1:], path))
        except OSError as e:
            self.say("Could not make the %s: %s" % (name, e))

    def make_shortcut(self, exe=None, where="Desktop", folder=None):
        if not WIN:
            return self.make_shortcut_linux(exe, where, folder)
        """A Conjure shortcut on the desktop (where="Desktop") or in the Start menu ("Programs": the user's own Start
        menu, so no administrator rights are needed). Windows says where those folders are (a desktop moved to
        OneDrive included); folder overrides that."""
        name = "desktop shortcut" if where == "Desktop" else "Start menu entry"
        if exe:
            target, args = exe, ""
        else:                                 # no Conjure.exe: open the window with the program's own Python
            target = os.path.join(HERE, "venv", "Scripts", "pythonw.exe")
            args = '"%s"' % os.path.join(HERE, "comfy_judge_gui.py")
        q = lambda x: x.replace("'", "''")
        place = ("'%s'" % q(folder)) if folder else "$sh.SpecialFolders('%s')" % where
        ps = ("$sh = New-Object -ComObject WScript.Shell; $d = %s; $s = $sh.CreateShortcut((Join-Path $d 'Conjure.lnk')); "
              "$s.TargetPath = '%s'; $s.Arguments = '%s'; $s.WorkingDirectory = '%s'; $s.IconLocation = '%s'; "
              "$s.Description = 'Conjure'; $s.Save(); Join-Path $d 'Conjure.lnk'"
              % (place, q(target), q(args), q(HERE), q(os.path.join(HERE, "conjure.ico"))))
        code, out = run(["powershell", "-NoProfile", "-Command", ps], 60)
        self.say(("%s made: %s" % (name[0].upper() + name[1:], out.strip().splitlines()[-1])) if code == 0 and out.strip()
                 else "Could not make the %s: %s" % (name, out[:200]))


def set_icon(root):
    """Conjure's icon in the setup's title bar and taskbar (not Python's), drawn at exactly the sizes Windows shows."""
    if not WIN:                               # Linux: a PNG (window managers do not read .ico files)
        try:
            img = tk.PhotoImage(file=os.path.join(HERE, "conjure.png"))
            root.iconphoto(True, img)
            root._conjure_icon = img
        except Exception:
            pass
        return
    ico = os.path.join(HERE, "conjure.ico")
    if not os.path.isfile(ico):
        return
    try:
        root.iconbitmap(default=ico)
    except Exception:
        pass
    def exact():
        try:
            import ctypes
            u = ctypes.windll.user32
            u.LoadImageW.restype = ctypes.c_void_p
            u.LoadImageW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
            u.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
            u.GetParent.restype = ctypes.c_void_p
            hwnd = u.GetParent(root.winfo_id()) or root.winfo_id()
            small = u.GetSystemMetrics(49)
            for which, n in ((0, small), (1, int(round(small * 1.5)))):
                h = u.LoadImageW(None, ico, 1, n, n, 0x10)
                if h:
                    u.SendMessageW(hwnd, 0x80, which, h)
                    setattr(root, "_icon_%d" % which, h)
        except Exception:
            pass
    def on_map(e):                            # once the window's frame exists (see the program's main window)
        if e.widget is root and not getattr(root, "_icons_done", False):
            root._icons_done = True
            root.after_idle(exact)
            root.after(1500, exact)
    root.bind("<Map>", on_map, add="+")


def main():
    try:
        # its own taskbar identity: without it Windows groups the window under Python and shows Python's icon
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Conjure.Setup")
    except Exception:
        pass
    root = tk.Tk()
    set_icon(root)
    try:
        import tk_editing                      # Ctrl+Backspace, Ctrl+Z and the other usual text shortcuts
        tk_editing.install(root)
    except ImportError:
        pass
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("TCombobox", fieldbackground=CARD_HI, background=CARD_HI, foreground=TEXT, arrowcolor=TEXT)
    style.configure("Horizontal.TProgressbar", troughcolor=PANEL, background=WHITE, thickness=4, borderwidth=0)
    Wizard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
