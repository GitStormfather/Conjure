"""Conjure's window: describe what you want, choose image or video (and how long), press Make.

Runs comfy_judge_loop.py as a separate process (a crash or a stop never takes the window down) and reads its
output line by line. Start it with Conjure.bat, or: venv\\Scripts\\pythonw.exe comfy_judge_gui.py
"""
import glob, hashlib, json, os, queue, re, runpy, shutil, subprocess, sys, tempfile, threading, time, urllib.error, urllib.parse, urllib.request, webbrowser
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import tk_editing                                # Ctrl+Backspace, Ctrl+Z and the other usual text shortcuts
import comfy_recipes                            # the workflows Conjure learned (a Disagree takes back a recipe's win)
import comfy_notify                               # Windows notifications when the run needs you
import comfy_fit                                  # will a model run on this computer (memory, format, disk)
import comfy_hf                                   # the security-scan check every download goes through
import comfy_feedback                             # your corrections of the judge's scores (standard library only)
import comfy_update                               # new versions of Conjure: checked for, installed only when you agree
import comfy_qr                                   # the phone page's address as a QR code (Settings > Phone)
import comfy_style                                # the looks the installed models make (the Style list)
import video_player                               # plays videos in the window (PyAV; without it Open is used)

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "comfy_judge_loop.py")
RUNS = os.path.join(HERE, "runs")
comfy_fit.SERVER_LOG = os.path.join(RUNS, "comfyui_server.log")   # ComfyUI reports there how much memory a model can use
STATE_FILE = os.path.join(HERE, "gui_state.json")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
VIDEO_EXT = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".gif")
PICTURE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MODEL_EXT = (".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".gguf", ".onnx", ".sft")

# colours (dark, like Grok Imagine)
BG, PANEL, CARD, CARD_HI, LINE = "#0b0b0c", "#141416", "#1c1c1f", "#26262a", "#2c2c31"
TEXT, MUTED, FAINT = "#ececef", "#9a9aa2", "#606068"
WHITE, GOOD, OK, BAD, WARN = "#ffffff", "#3fb950", "#d29922", "#f85149", "#e3b341"
FONT = "Segoe UI"

sys.path.insert(0, HERE)
try:
    import comfy_judge_loop as judge          # only for its defaults and style names; the run itself is a separate process
except Exception:
    judge = None
try:
    from PIL import Image, ImageTk
except Exception:
    Image = ImageTk = None


def python_exe():
    """The console Python next to the window's own (pythonw -> python for the run, so its output can be read)."""
    exe = sys.executable
    if os.path.basename(exe).lower() == "pythonw.exe":
        exe = os.path.join(os.path.dirname(exe), "python.exe")
    return exe


def log_tag(line, header, details):
    """How the Activity log shows a line: (its colour tag, or None when hidden; whether a round's header goes on).
    A round's header holds the new prompt, which can run over several lines: they keep its colour until the run's
    own (indented) output starts again."""
    if line.startswith("==="):
        header = True
    elif line[:1] in (" ", "\t") or not header:
        header = False
    if line.startswith("  #"):             # the models block (print_models): its own colour, always shown
        return "models", False
    important = not re.match(r"\s*(\[agent\]|\[gate\]|searching:|search failed|Loading weights|warnings\.warn|.*UserWarning)", line)
    if not important and not details:
        return None, header
    tag = ("round" if header else "score" if "judge cand" in line or "PASS" in line
           else "err" if re.search(r"Traceback|Error|failed|FAIL", line) else "warn" if re.search(r"WARN|!!|stuck", line)
           else "dim" if not important else "")
    return tag, header


def open_path(path):
    """Open a file in its usual program, or a folder in the file manager (Windows; Linux: xdg-open)."""
    if path and os.path.exists(path):
        if os.name == "nt":
            os.startfile(path)
        else:
            try:
                subprocess.Popen(["xdg-open", path], start_new_session=True)
            except OSError:
                pass


def edit_text_file(path):
    """Open a text file (the settings) in a text editor: Notepad on Windows, the usual editor elsewhere."""
    if os.name == "nt":
        subprocess.Popen(["notepad.exe", path])
    else:
        open_path(path)


def show_in_folder(path, folder=None):
    """Open the folder a file is in with that file selected (Windows Explorer); just the folder when the file is not
    there (yet)."""
    if path and os.path.isfile(path):
        if os.name == "nt":
            subprocess.Popen('explorer /select,"%s"' % os.path.normpath(path))
            return
        # Linux: file managers that can select a file (GNOME Files, KDE Dolphin, Nemo); else just the folder
        for fm in (["nautilus", "--select"], ["dolphin", "--select"], ["nemo"]):
            if shutil.which(fm[0]):
                try:
                    subprocess.Popen(fm + [path], start_new_session=True)
                    return
                except OSError:
                    pass
        path = os.path.dirname(path)
    open_path(folder or (os.path.dirname(path) if path and not os.path.isdir(path) else path))


def read_settings(path):
    """The settings the run will use: the script's defaults with the settings file on top."""
    cfg = dict(judge.CFG) if judge else {}
    try:
        cfg.update(runpy.run_path(path).get("SETTINGS", {}))
    except Exception:
        pass
    return cfg


def direct_link(url, filename=""):
    """The address of the file itself, if `url` is one (a Hugging Face 'blob' page is turned into its download address);
    None for a web page or a description, which cannot be downloaded automatically."""
    m = re.search(r"https?://\S+", url or "")
    if not m:
        return None
    link = m.group(0).rstrip(").,;")
    parts = urllib.parse.urlparse(link)
    if "huggingface.co" in parts.netloc and "/blob/" in parts.path:
        link = link.replace("/blob/", "/resolve/", 1)
        parts = urllib.parse.urlparse(link)
    last = urllib.parse.unquote(parts.path.rsplit("/", 1)[-1])
    if (filename and last == filename) or last.lower().endswith(MODEL_EXT):
        return link
    if parts.netloc.endswith("civitai.com") and "/api/download/models/" in parts.path:
        return link                                   # Civitai's file address (the file name comes with the download)
    return None


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return ("%.0f %s" if unit in ("B", "KB") else "%.1f %s") % (n, unit)
        n /= 1024.0


# ---------------------------------------------------------------------------------------------- small widgets
class Pill(tk.Canvas):
    """A rounded button. Selected pills are white with dark text, like Grok's toggles."""

    ICON = 16          # the box a shape icon is drawn in

    def __init__(self, master, text, command=None, selected=False, big=False, bg=PANEL, width=None, icon=None):
        self.font = (FONT, 11 if big else 10, "bold" if big else "normal")
        self.icon = icon   # (width, height) of a shape to draw before the text, or "any" for a dashed square
        tmp = tk.Label(master, text=text, font=self.font)
        w = width or tmp.winfo_reqwidth() + (34 if big else 22) + (self.ICON + 6 if icon else 0)
        tmp.destroy()
        h = 38 if big else 30
        super().__init__(master, width=w, height=h, bg=bg, highlightthickness=0, cursor="hand2")
        self.text, self.command, self.selected, self.enabled, self.hover = text, command, selected, True, False
        self.big, self.fixed = big, width is not None
        self.w, self.h = w, h
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: self._set_hover(False))
        self.bind("<Button-1>", self._click)
        self.draw()

    def _set_hover(self, on):
        self.hover = on
        self.draw()

    def _click(self, _):
        if self.enabled and self.command:
            self.command()

    def set(self, selected=None, enabled=None, text=None):
        if selected is not None: self.selected = selected
        if enabled is not None: self.enabled = enabled
        if text is not None and text != self.text:
            self.text = text
            if not self.fixed:            # the pill fits its new text
                tmp = tk.Label(self, text=text, font=self.font)
                self.w = tmp.winfo_reqwidth() + (34 if self.big else 22) + (self.ICON + 6 if self.icon else 0)
                tmp.destroy()
                self.configure(width=self.w)
        self.draw()

    def draw(self):
        self.delete("all")
        r = self.h // 2
        base, hi = (CARD, CARD_HI) if self.cget("bg") != CARD else (CARD_HI, "#34343a")   # stay visible on a card
        if not self.enabled:
            fill, fg = base, FAINT
        elif self.selected:
            fill, fg = WHITE, "#111"
        else:
            fill, fg = (hi if self.hover else base), TEXT
        w, h = self.w, self.h
        self.create_oval(0, 0, 2 * r, h - 1, fill=fill, outline=fill)
        self.create_oval(w - 2 * r - 1, 0, w - 1, h - 1, fill=fill, outline=fill)
        self.create_rectangle(r, 0, w - r, h - 1, fill=fill, outline=fill)
        if not self.icon:
            self.create_text(w // 2, h // 2, text=self.text, fill=fg, font=self.font)
            return
        # the shape, scaled so its longer side fills the icon box, then the text after it
        box, x0 = self.ICON, 11
        cx, cy = x0 + box / 2.0, h / 2.0
        if self.icon == "any":
            iw = ih = box - 4
            dash = (2, 2)
        else:
            a, b = self.icon
            iw, ih = (box, box * b / float(a)) if a >= b else (box * a / float(b), box)
            dash = None
        self.create_rectangle(cx - iw / 2, cy - ih / 2, cx + iw / 2, cy + ih / 2, outline=fg, width=1.5,
                              **({"dash": dash} if dash else {}))
        self.create_text(x0 + box + 6 + (w - x0 - box - 6 - 11) // 2, h // 2, text=self.text, fill=fg, font=self.font)


class Segmented(tk.Frame):
    """A row of pills where one is chosen."""

    def __init__(self, master, options, value, on_change=None, bg=PANEL, icons=None):
        super().__init__(master, bg=bg)
        self.value, self.on_change, self.pills = value, on_change, {}
        for opt in options:
            p = Pill(self, opt, command=lambda o=opt: self.choose(o), selected=(opt == value), bg=bg,
                     icon=(icons or {}).get(opt))
            p.pack(side="left", padx=2)
            self.pills[opt] = p

    def choose(self, opt):
        self.value = opt
        for o, p in self.pills.items():
            p.set(selected=(o == opt))
        if self.on_change:
            self.on_change(opt)


class ThinBar(tk.Canvas):
    """A thin progress line (0-1000), like the rest of the dark look."""

    def __init__(self, master, bg=BG, height=4, width=None, fill=None):
        super().__init__(master, height=height, bg=CARD, highlightthickness=0, **({"width": width} if width else {}))
        self.value, self.h, self.fill = 0, height, fill or WHITE
        self.bind("<Configure>", lambda e: self.draw())

    def __setitem__(self, key, value):
        if key == "value":
            self.value = max(0, min(1000, float(value)))
            self.draw()

    def __getitem__(self, key):
        return self.value

    def draw(self):
        self.delete("all")
        w = self.winfo_width() * self.value / 1000.0
        if w > 0:
            self.create_rectangle(0, 0, w, self.h, fill=self.fill, outline=self.fill)


def dark_text(master, **kw):
    t = tk.Text(master, bg=CARD, fg=TEXT, insertbackground=TEXT, relief="flat", highlightthickness=0,
                selectbackground="#3a3a44", wrap="word", font=(FONT, 10), **kw)
    return tk_editing.make_undoable(t)


def copyable_text(master, text, fg, font, bg=None):
    """Read-only text that looks like a label but can be selected with the mouse and copied (Ctrl+C or right-click).
    Its height follows the wrapped text."""
    bg = bg or master.cget("bg")
    t = tk.Text(master, bg=bg, fg=fg, font=font, relief="flat", highlightthickness=0, borderwidth=0, wrap="word",
                selectbackground="#3a3a44", inactiveselectbackground="#3a3a44", cursor="xterm", height=1, padx=0, pady=0,
                takefocus=0)
    t.insert("1.0", text)
    t.configure(state="disabled")

    def fit(_e=None):
        try:
            n = t.count("1.0", "end", "displaylines")
            t.configure(height=max(1, (n[0] if isinstance(n, tuple) else n) or 1))
        except tk.TclError:
            pass
    t.bind("<Configure>", fit)
    t.bind("<Control-c>", lambda e: (t.event_generate("<<Copy>>"), "break")[1])
    menu = tk.Menu(t, tearoff=0)
    menu.add_command(label="Copy", command=lambda: t.event_generate("<<Copy>>"))
    menu.add_command(label="Select all", command=lambda: (t.tag_add("sel", "1.0", "end-1c"), t.focus_set()))
    t.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
    t.bind("<Button-1>", lambda e: t.focus_set(), add="+")
    t.after_idle(fit)
    return t


# ---------------------------------------------------------------------------------------------- downloads
class Download(threading.Thread):
    """Fetch one model file into its ComfyUI folder: written as name.part, renamed when complete."""

    def __init__(self, url, dest, report, sha256=None):
        super().__init__(daemon=True)
        self.url, self.dest, self.report = url, dest, report
        self.sha256 = (sha256 or "").lower() or None
        self.cancelled = False

    def run(self):
        part = self.dest + ".part"
        try:
            # never fetch a file the site's security scan does not clear (Hugging Face: marked safe; Civitai: scans
            # passed; elsewhere: only formats that cannot run code), and keep the fingerprint of the scanned file
            self.report("progress", 0, 0, -1)
            ok, why, sha = comfy_hf.safe_to_download(self.url, os.path.basename(self.dest))
            if not ok:
                raise PermissionError("not downloaded: " + why)
            if sha and self.sha256 and sha.lower() != self.sha256:
                raise PermissionError("not downloaded: the file on the site is not the one that was checked")
            want = (sha or self.sha256 or "").lower() or None
            digest = hashlib.sha256()
            os.makedirs(os.path.dirname(self.dest), exist_ok=True)
            headers = {"User-Agent": "ComfyJudge/1.0"}
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if token and "huggingface.co" in urllib.parse.urlparse(self.url).netloc:
                headers["Authorization"] = "Bearer " + token      # only sent to Hugging Face, for gated models
            civ = os.environ.get("CIVITAI_TOKEN") or os.environ.get("CIVITAI_API_KEY")
            if civ and urllib.parse.urlparse(self.url).netloc.endswith("civitai.com"):
                headers["Authorization"] = "Bearer " + civ        # only sent to Civitai (some models need a sign-in)
            req = urllib.request.Request(self.url, headers=headers)
            with comfy_fit.open_url(req, timeout=60) as resp, open(part, "wb") as out:
                if "text/html" in (resp.headers.get("Content-Type") or "").lower() or \
                        re.search(r"(^|\.)auth\.|/login", resp.geturl() or ""):
                    # the site sent its sign-in page instead of the file
                    raise PermissionError(
                        "the site only lets signed-in accounts download this file. Sign in on the download page, save "
                        "the file in %s and press I downloaded it - or add your key in Settings > Downloads (or a CIVITAI_TOKEN / "
                        "HF_TOKEN environment variable) so Download and use it works" % os.path.dirname(self.dest))
                total = int(resp.headers.get("Content-Length") or 0)
                why = comfy_fit.problem(os.path.basename(self.dest), total / 1048576.0,
                                        comfy_fit.kind_of_folder(os.path.dirname(self.dest)), os.path.dirname(self.dest))
                if why:                                       # too big for the card (would spill over), no disk room...
                    raise PermissionError("not downloaded: " + why)
                got, t0, last = 0, time.time(), 0.0
                while True:
                    if self.cancelled:
                        raise InterruptedError("cancelled")
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    got += len(chunk)
                    if time.time() - last > 0.25:
                        last = time.time()
                        self.report("progress", got, total, got / max(time.time() - t0, 0.001))
            if total and got < total:
                raise IOError("the download stopped early (%s of %s)" % (human(got), human(total)))
            if want and digest.hexdigest() != want:
                raise PermissionError("the downloaded file does not match the one the site scanned - deleted it")
            os.replace(part, self.dest)
            self.report("done", got, total, 0)
        except Exception as e:
            try:
                if os.path.exists(part): os.remove(part)
            except OSError:
                pass
            msg = str(e)
            said = ""
            if isinstance(e, urllib.error.HTTPError):
                try:                                  # the site's own explanation (Civitai sends one with each refusal)
                    body = e.read(4000).decode("utf-8", "replace")
                    said = str((json.loads(body) or {}).get("message") or "") if body.lstrip().startswith("{") else ""
                except Exception:
                    said = ""
            if said and not re.search(r"(?i)api key|token|logged in|log ?in|sign(ed)? ?in|authenticat", said) and \
                    urllib.parse.urlparse(self.url).netloc.endswith("civitai.com"):
                # refused for a reason other than the key (downloads switched off by its creator, early access...)
                msg = ("Civitai refused this download: %s. Your key is not the problem. Use Open download page to see "
                       "what it allows." % said.rstrip("."))
            elif isinstance(e, PermissionError) and "signed-in" not in msg:
                msg += " - you can still look at it with Open download page and decide for yourself"
            elif ("401" in msg or "403" in msg) and urllib.parse.urlparse(self.url).netloc.endswith("civitai.com"):
                msg = ("Civitai only lets downloads through with your Civitai API key%s. Add one in Settings > "
                       "Downloads, or download the file yourself with Open download page." % (
                           " (the one in Settings was refused - check it)" if os.environ.get("CIVITAI_TOKEN") else ""))
            elif "401" in msg or "403" in msg:
                msg += " - this model may need you to sign in and accept its licence on the website first " \
                       "(or add a Hugging Face token in Settings > Downloads)"
            self.report("cancelled" if self.cancelled else "error", 0, 0, msg)


class NodePackCard(tk.Frame):
    """Shown when a custom node pack may help: what it is and what installing it means. The run installs it (through
    ComfyUI-Manager) only after Install is pressed."""

    def __init__(self, app, run_dir, req):
        super().__init__(app.body, bg=CARD, highlightthickness=1, highlightbackground=WARN)
        self.app, self.run_dir, self.req = app, run_dir, req
        top = tk.Frame(self, bg=CARD)
        top.pack(fill="x", padx=14, pady=(10, 2))
        tk.Label(top, text="A custom node pack that may help (scores are stuck below the pass score)", bg=CARD, fg=WARN,
                 font=(FONT, 11, "bold")).pack(side="left")
        copyable_text(self, "%s  (version %s)" % (req.get("name") or req.get("id"), req.get("version") or "?"), TEXT,
                      (FONT, 10, "bold"), CARD).pack(fill="x", padx=14)
        info = []
        if req.get("why"): info.append("Why: " + req["why"])
        if req.get("about"): info.append("What it is: " + req["about"])
        info.append("Size: " + (req.get("size") or "not known"))
        if req.get("nodes"): info.append("Adds nodes such as: " + ", ".join(req["nodes"][:8]))
        info.append("Downloads: %s   GitHub stars: %s   Its newest version passed the Comfy Registry's review."
                    % (req.get("downloads", "?"), req.get("stars", "?")))
        if req.get("requirements"): info.append("Python packages it installs: " + ", ".join(req["requirements"][:10]))
        info.append("Installing it adds code that runs inside ComfyUI, and ComfyUI restarts to load it. If it fails to "
                    "load, the run switches it off again. The run carries on without it if you skip it.")
        copyable_text(self, "\n".join(info), MUTED, (FONT, 9), CARD).pack(fill="x", padx=14, pady=(2, 6))
        btns = tk.Frame(self, bg=CARD)
        btns.pack(fill="x", padx=12, pady=(0, 10))
        Pill(btns, "Install", command=lambda: self._answer({"decision": "install"}), selected=True, bg=CARD).pack(side="left", padx=2)
        for label, url in (("Open its page", req.get("page")), ("Open its code", req.get("repository"))):
            if url:
                Pill(btns, label, command=lambda u=url: webbrowser.open(u), bg=CARD).pack(side="left", padx=2)
        Pill(btns, "Skip", command=lambda: self._answer({"decision": "deny"}), bg=CARD).pack(side="left", padx=2)

    def _answer(self, data):
        with open(os.path.join(self.run_dir, "download_response.json"), "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        self.app.log_line("[window] answered the node pack question: %s\n" % data["decision"])
        self.app.download_card = None
        self.destroy()


class DescriptionWindow(tk.Toplevel):
    """A model's full description (from its Civitai page) in a window of its own: scroll, select and copy it."""

    def __init__(self, root, title, text, page=""):
        super().__init__(root, bg=BG)
        self.title("About " + title)
        self.transient(root)
        w, h = min(760, int(root.winfo_screenwidth() * 0.6)), min(640, int(root.winfo_screenheight() * 0.7))
        self.geometry("%dx%d+%d+%d" % (w, h, root.winfo_rootx() + max(0, (root.winfo_width() - w) // 2),
                                       root.winfo_rooty() + max(0, (root.winfo_height() - h) // 3)))
        tk.Label(self, text=title, bg=BG, fg=TEXT, font=(FONT, 11, "bold"), anchor="w", wraplength=w - 40,
                 justify="left").pack(fill="x", padx=16, pady=(14, 2))
        tk.Label(self, text="The model page's own description (its pictures are on the page).", bg=BG, fg=FAINT,
                 font=(FONT, 9), anchor="w").pack(fill="x", padx=16)
        btns = tk.Frame(self, bg=BG)
        btns.pack(side="bottom", fill="x", padx=12, pady=(6, 12))
        Pill(btns, "Close", command=self.destroy, selected=True, bg=BG).pack(side="right", padx=4)
        url = (re.search(r"https?://\S+", page or "") or [None])[0]
        if url:
            Pill(btns, "Open the page", command=lambda: webbrowser.open(url.rstrip(").,;")), bg=BG).pack(side="right", padx=4)
        box = tk.Frame(self, bg=CARD)
        box.pack(fill="both", expand=True, padx=16, pady=(8, 0))
        sb = ttk.Scrollbar(box, orient="vertical")
        t = tk.Text(box, bg=CARD, fg=TEXT, font=(FONT, 10), relief="flat", highlightthickness=0, wrap="word", padx=12,
                    pady=10, selectbackground="#3a3a44", inactiveselectbackground="#3a3a44", yscrollcommand=sb.set)
        sb.configure(command=t.yview)
        sb.pack(side="right", fill="y")
        t.pack(side="left", fill="both", expand=True)
        t.insert("1.0", text)
        t.configure(state="disabled")             # read-only, but it can still be selected and copied
        t.bind("<Control-c>", lambda e: (t.event_generate("<<Copy>>"), "break")[1])
        menu = tk.Menu(t, tearoff=0)
        menu.add_command(label="Copy", command=lambda: t.event_generate("<<Copy>>"))
        menu.add_command(label="Select all", command=lambda: (t.tag_add("sel", "1.0", "end-1c"), t.focus_set()))
        t.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
        t.bind("<Button-1>", lambda e: t.focus_set(), add="+")
        self.bind("<Escape>", lambda e: self.destroy())
        try:
            self.wait_visibility()
            self.grab_set()                       # a modal: the main window waits until it is closed
        except tk.TclError:
            pass
        self.focus_set()


class DownloadCard(tk.Frame):
    """Shown in the window when the builder needs a model that is not installed."""

    def __init__(self, app, run_dir, req):
        super().__init__(app.body, bg=CARD, highlightthickness=1, highlightbackground=WARN)
        self.app, self.run_dir, self.req = app, run_dir, req
        self.dl = None
        self.error, self.quiet = "", False     # quiet: started from the phone (its error shows there, not in a dialog)
        name = req.get("filename") or ""
        folder = req.get("folder") or ""
        self.dest = os.path.join(folder, name) if folder and name else ""
        self.link = direct_link(req.get("url") or "", name) if self.dest else None

        top = tk.Frame(self, bg=CARD)
        top.pack(fill="x", padx=14, pady=(10, 2))
        sugg = bool(req.get("suggestion"))
        tk.Label(top, text=("A model that may help (%s)" % req["reason"] if req.get("reason") else "A model that may help")
                 if sugg else
                 "A model needs to be downloaded", bg=CARD, fg=WARN, font=(FONT, 11, "bold")).pack(side="left")
        copyable_text(self, name or req.get("file_kind") or "a model file", TEXT, (FONT, 10, "bold"), CARD).pack(
            fill="x", padx=14)
        info = []
        mb = req.get("size_mb") or 0
        what = tk.Frame(self, bg=CARD)
        what.pack(fill="x", padx=14, pady=(2, 0))
        copyable_text(what, "What it is: " + (req.get("about") or "not known"), MUTED, (FONT, 9), CARD).pack(fill="x")
        if len(str(req.get("description") or "").strip()) >= 150:     # a line or two says no more than the summary
            more = tk.Label(what, text="Read the full description from %s" % (req.get("description_from") or "its page"),
                            bg=CARD, fg=TEXT, font=(FONT, 9, "underline"), cursor="hand2")
            more.pack(anchor="w", pady=(1, 0))
            more.bind("<Button-1>", lambda e: DescriptionWindow(self.app.root, req.get("title") or name or "the model", req["description"],
                                                                req.get("page") or req.get("url") or ""))
        info.append("Size: " + (("about %.1f GB" % (mb / 1024.0)) if mb >= 1024 else ("about %d MB" % mb) if mb else "not known"))
        if req.get("why"): info.append("Why: " + req["why"])
        if folder: info.append("Goes in: " + folder)
        if req.get("page") or req.get("url"): info.append("From: " + (req.get("page") or req["url"]))
        if sugg: info.append("The run carries on without it if you skip it (or do not answer within 15 minutes).")
        if req.get("installed"): info.append("Already installed of this kind: " + ", ".join(req["installed"]))
        copyable_text(self, "\n".join(info), MUTED, (FONT, 9), CARD).pack(fill="x", padx=14, pady=(2, 6))

        self.bar_row = tk.Frame(self, bg=CARD)
        self.bar = ttk.Progressbar(self.bar_row, mode="determinate", maximum=1000, style="Dark.Horizontal.TProgressbar")
        self.bar.pack(side="left", fill="x", expand=True)
        self.bar_lbl = tk.Label(self.bar_row, text="", bg=CARD, fg=MUTED, font=(FONT, 9), width=34, anchor="e")
        self.bar_lbl.pack(side="left", padx=(8, 0))

        btns = self.btns = tk.Frame(self, bg=CARD)
        btns.pack(fill="x", padx=12, pady=(0, 10))
        self.auto_btn = Pill(btns, "Download and use it" if sugg else "Download automatically", command=self.start_download,
                             selected=bool(self.link), bg=CARD)
        self.auto_btn.pack(side="left", padx=2)
        if not self.link:
            self.auto_btn.set(enabled=False)
            tk.Label(btns, text="(no direct file link - use the page)", bg=CARD, fg=FAINT, font=(FONT, 9)).pack(side="left", padx=4)
        url = (re.search(r"https?://\S+", req.get("page") or req.get("url") or "") or [None])[0]
        if url:
            Pill(btns, "Open download page", command=lambda: webbrowser.open(url.rstrip(").,;")), bg=CARD).pack(side="left", padx=2)
        if folder:
            Pill(btns, "Open folder", command=self.open_folder, bg=CARD).pack(side="left", padx=2)
        Pill(btns, "I downloaded it - continue", command=self.cont, bg=CARD).pack(side="left", padx=2)
        if sugg:
            Pill(btns, "Skip", command=lambda: self._answer({"decision": "deny", "instructions": "skip"}), bg=CARD).pack(side="left", padx=2)
        else:
            Pill(btns, "Don't download...", command=self.show_deny, bg=CARD).pack(side="left", padx=2)

        self.deny_row = tk.Frame(self, bg=CARD)
        tk.Label(self.deny_row, text="What should it do instead?", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
        self.deny_text = dark_text(self.deny_row, height=2)
        self.deny_text.configure(bg=CARD_HI)
        self.deny_text.pack(fill="x", pady=(2, 4))
        Pill(self.deny_row, "Send", command=self.deny, bg=CARD).pack(anchor="e")

    def open_folder(self):
        os.makedirs(self.req["folder"], exist_ok=True)
        show_in_folder(self.dest, self.req["folder"])         # the file selected once it is there

    def start_download(self):
        if self.dl or not self.link:
            if self.dl:                                   # second press = cancel
                self.dl.cancelled = True
            return
        if os.path.exists(self.dest):
            self.bar_lbl.configure(text="already there")
            self.cont()
            return
        self.bar_row.pack(fill="x", padx=14, pady=(0, 8), before=self.btns)
        self.auto_btn.set(text="Cancel download", selected=False)
        self.dl = Download(self.link, self.dest, lambda *a: self.app.ui.put(lambda: self.progress(*a)), self.req.get("sha256"))
        self.dl.start()
        self.app.log_line("[window] downloading %s -> %s\n" % (self.link, self.dest))

    def progress(self, kind, got, total, extra):
        if not self.winfo_exists():
            return
        if kind == "progress" and extra == -1:
            self.bar_lbl.configure(text="checking the site's security scan...")
        elif kind == "progress":
            if total:
                self.bar.configure(mode="determinate")
                self.bar["value"] = 1000 * got / total
                self.bar_lbl.configure(text="%s of %s  -  %s/s" % (human(got), human(total), human(extra)))
            else:
                self.bar_lbl.configure(text="%s  -  %s/s" % (human(got), human(extra)))
        elif kind == "done":
            self.bar["value"] = 1000
            self.bar_lbl.configure(text="downloaded %s" % human(got))
            self.app.log_line("[window] download finished: %s\n" % self.dest)
            self.cont()
        else:
            self.dl = None
            self.auto_btn.set(text="Download automatically", selected=True)
            self.bar_lbl.configure(text="cancelled" if kind == "cancelled" else "failed")
            if kind == "error":
                self.app.log_line("[window] download failed: %s\n" % extra)
                self.error = str(extra)
                if self.quiet:
                    return
                messagebox.showerror("Download failed", "%s\n\nYou can download it yourself with Open download page, "
                                     "save it in the folder, then press I downloaded it." % extra)

    def _answer(self, data):
        if self.dl:
            self.dl.cancelled = True
        with open(os.path.join(self.run_dir, "download_response.json"), "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        self.app.log_line("[window] answered the download question: %s\n" % data["decision"])
        self.app.download_card = None
        self.destroy()

    def cont(self):
        self._answer({"decision": "continue"})

    def show_deny(self):
        self.deny_row.pack(fill="x", padx=14, pady=(0, 10))
        self.deny_text.focus_set()

    def deny(self):
        text = self.deny_text.get("1.0", "end").strip() or "Do not use that model. Continue with what is installed."
        self._answer({"decision": "deny", "instructions": text})


MODEL_EXT = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft")


def find_user_download(name, size_mb, folder):
    """A model file the user downloaded themselves: the same name in the model folder or Downloads, else the one
    file of about the right size (within 2%) saved there in the last day. Returns its path, or ""."""
    places = [p for p in (folder, os.path.join(os.path.expanduser("~"), "Downloads")) if p and os.path.isdir(p)]
    for p in places:
        if name and os.path.isfile(os.path.join(p, name)):
            return os.path.join(p, name)
    if not size_mb:
        return ""
    want, recent, hits = size_mb * 1048576.0, time.time() - 24 * 3600, []
    for p in places:
        try:
            for f in os.listdir(p):
                fp = os.path.join(p, f)
                if f.lower().endswith(MODEL_EXT) and os.path.isfile(fp) and os.path.getmtime(fp) > recent \
                        and abs(os.path.getsize(fp) - want) <= want * 0.02:
                    hits.append(fp)
        except OSError:
            pass
    return hits[0] if len(hits) == 1 else ""


class PlanCard(tk.Frame):
    """Shown when a run ends below the pass score: the plan it proposes for the next run, to start with one click."""

    def __init__(self, app, path, plan):
        super().__init__(app.body, bg=CARD, highlightthickness=1, highlightbackground=WARN)
        self.app, self.path, self.plan = app, path, plan
        self.dl = None
        self.error, self.quiet = "", False     # quiet: started from the phone (its error shows there, not in a dialog)
        tk.Label(self, text="Below the pass score (best %s/10) - a plan for the next run" % plan.get("best_score", "?"),
                 bg=CARD, fg=WARN, font=(FONT, 11, "bold"), anchor="w").pack(fill="x", padx=14, pady=(10, 2))
        lines = [plan.get("why_it_failed", "")] + ["- " + s for s in plan.get("steps") or []]
        if plan.get("use_model"): lines.append("Model: " + plan["use_model"])
        if plan.get("add_loras"): lines.append("LoRAs: " + ", ".join(plan["add_loras"]))
        if plan.get("prompt_idea"): lines.append("Prompt: " + plan["prompt_idea"])
        d = plan.get("download") or {}
        folder = ""
        if d.get("file"):
            folder = d.get("folder") or ""
            lines.append("Download first: %s (%s, about %d MB) - %s" % (d.get("name"), d.get("kind"), d.get("size_mb", 0), d.get("url")))
        copyable_text(self, "\n".join(l for l in lines if l), MUTED, (FONT, 9), CARD).pack(fill="x", padx=14, pady=(2, 6))
        self.folder = folder
        self.dest = os.path.join(folder, d["file"]) if folder and d.get("file") else ""
        self.link = direct_link(d.get("download") or "", d.get("file", "")) if self.dest else None
        self.bar_row = tk.Frame(self, bg=CARD)
        self.bar = ttk.Progressbar(self.bar_row, mode="determinate", maximum=1000, style="Dark.Horizontal.TProgressbar")
        self.bar.pack(side="left", fill="x", expand=True)
        self.bar_lbl = tk.Label(self.bar_row, text="", bg=CARD, fg=MUTED, font=(FONT, 9), width=34, anchor="e")
        self.bar_lbl.pack(side="left", padx=(8, 0))
        btns = self.btns = tk.Frame(self, bg=CARD)
        btns.pack(fill="x", padx=12, pady=(0, 10))
        need_dl = bool(self.dest and not os.path.exists(self.dest))
        self.run_btn = Pill(btns, "Download, then run this plan" if need_dl and self.link else "Run this plan",
                            command=self.run, selected=True, bg=CARD)
        self.run_btn.pack(side="left", padx=2)
        if need_dl:
            Pill(btns, "Open download page", command=lambda: webbrowser.open(d.get("url")), bg=CARD).pack(side="left", padx=2)
            if folder:
                Pill(btns, "Open folder", command=self.open_folder, bg=CARD).pack(side="left", padx=2)
            Pill(btns, "I downloaded it - run this plan", command=self.downloaded, bg=CARD).pack(side="left", padx=2)
            Pill(btns, "Run it without the download", command=lambda: self._start(skip_download=True), bg=CARD).pack(side="left", padx=2)
        Pill(btns, "Dismiss", command=self.dismiss, bg=CARD).pack(side="left", padx=2)

    def run(self):
        if self.dest and not os.path.exists(self.dest) and self.link:
            if self.dl:
                return
            self.bar_row.pack(fill="x", padx=14, pady=(0, 8), before=self.btns)
            self.dl = Download(self.link, self.dest, lambda *a: self.app.ui.put(lambda: self.progress(*a)), (self.plan.get("download") or {}).get("sha256"))
            self.dl.start()
            self.app.log_line("[window] downloading %s -> %s\n" % (self.link, self.dest))
            return
        self._start()

    def progress(self, kind, got, total, extra):
        if not self.winfo_exists():
            return
        if kind == "progress" and extra == -1:
            self.bar_lbl.configure(text="checking the site's security scan...")
        elif kind == "progress":
            if total:
                self.bar["value"] = 1000 * got / total
                self.bar_lbl.configure(text="%s of %s  -  %s/s" % (human(got), human(total), human(extra)))
        elif kind == "done":
            self.app.log_line("[window] download finished: %s\n" % self.dest)
            self._start()
        else:
            self.dl = None
            self.bar_lbl.configure(text="failed")
            self.error = str(extra)
            if self.quiet:
                return
            messagebox.showerror("Download failed", "%s\n\nYou can download it yourself: use Open download page, save "
                                 "the file in %s (Open folder), then press I downloaded it - run this plan." % (
                                     extra, os.path.dirname(self.dest)), parent=self.app.root)

    def open_folder(self):
        os.makedirs(self.folder, exist_ok=True)
        show_in_folder(self.dest, self.folder)

    def downloaded(self):
        """The user downloaded the plan's file themselves: find it (the expected place, a file of the same name or
        size in the model folder or Downloads, or one they pick), move it into the model folder if it is elsewhere,
        and run the plan with the file's real name."""
        d = self.plan.get("download") or {}
        if self.dl:
            self.dl.cancelled = True
            self.dl = None
        if os.path.isfile(self.dest):
            return self._start()
        got = find_user_download(d.get("file") or "", d.get("size_mb") or 0, self.folder)
        if not got:
            messagebox.showinfo("I downloaded it", "Could not find %s in %s or your Downloads folder. Pick the file you "
                                "downloaded." % (d.get("file") or "the file", self.folder), parent=self.app.root)
            got = filedialog.askopenfilename(
                parent=self.app.root, title="The file you downloaded",
                initialdir=os.path.join(os.path.expanduser("~"), "Downloads"),
                filetypes=[("Model files", "*.safetensors *.ckpt *.pt *.pth *.bin *.gguf *.sft"), ("All files", "*.*")])
            if not got:
                return
        if os.path.normcase(os.path.dirname(os.path.abspath(got))) != os.path.normcase(os.path.abspath(self.folder)):
            if not messagebox.askyesno("I downloaded it", "Move %s into %s, where ComfyUI looks for it?" % (
                    os.path.basename(got), self.folder), parent=self.app.root):
                return
            target = os.path.join(self.folder, os.path.basename(got))
            if os.path.exists(target):
                messagebox.showerror("I downloaded it", "%s is already there with another file of that name." % target,
                                     parent=self.app.root)
                return
            try:
                os.makedirs(self.folder, exist_ok=True)
                shutil.move(got, target)
            except OSError as e:
                messagebox.showerror("I downloaded it", "Could not move it: %s" % e, parent=self.app.root)
                return
            got = target
        self.app.log_line("[window] using the file you downloaded: %s\n" % got)
        name = os.path.basename(got)
        if name != d.get("file"):                    # saved under another name: the plan uses the real one
            return self._start(plan=dict(self.plan, download=dict(d, file=name)))
        self._start()

    def downloaded_found(self):
        """I downloaded it, from the phone (no dialogs on the computer): the file in the model folder, or the one in
        Downloads find_user_download recognises (same name, or the one file of the right size) moved there."""
        d = self.plan.get("download") or {}
        if self.dl:
            self.dl.cancelled = True
            self.dl = None
        if os.path.isfile(self.dest):
            return self._start()
        got = find_user_download(d.get("file") or "", d.get("size_mb") or 0, self.folder)
        if not got:
            raise ValueError("%s is not in %s or the computer's Downloads folder yet" % (d.get("file") or "the file",
                                                                                      self.folder or "the model folder"))
        if os.path.normcase(os.path.dirname(os.path.abspath(got))) != os.path.normcase(os.path.abspath(self.folder)):
            target = os.path.join(self.folder, os.path.basename(got))
            if os.path.exists(target):
                raise ValueError("%s is already there with another file of that name" % target)
            os.makedirs(self.folder, exist_ok=True)
            shutil.move(got, target)
            got = target
        self.app.log_line("[window] using the file you downloaded (from the phone): %s\n" % got)
        name = os.path.basename(got)
        if name != d.get("file"):
            return self._start(plan=dict(self.plan, download=dict(d, file=name)))
        self._start()

    def _start(self, skip_download=False, plan=None):
        path = self.path
        if skip_download and self.plan.get("download"):
            plan = dict(self.plan, download=None)
            path = self.path.replace(".json", "_no_download.json")
        elif plan is not None:
            path = self.path.replace(".json", "_downloaded.json")
        if plan is not None:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(plan, fh, indent=2, ensure_ascii=False)
        self.app.plan_card = None
        self.destroy()
        self.app.run_plan(path, plan or self.plan)

    def dismiss(self):
        if self.dl:
            self.dl.cancelled = True
        self.app.plan_card = None
        self.destroy()


# ---------------------------------------------------------------------------------------------- main window
class UpdateCard(tk.Frame):
    """A new version of Conjure is out: what is new, and buttons. Nothing is downloaded unless Download is pressed."""

    def __init__(self, app, info):
        super().__init__(app.body, bg=CARD, highlightthickness=1, highlightbackground=GOOD)
        self.app, self.info = app, info
        self.title = tk.Label(self, text="Conjure %s is available (you have %s)" % (info["version"], comfy_update.current_version()),
                              bg=CARD, fg=TEXT, font=(FONT, 11, "bold"), anchor="w")
        self.title.pack(fill="x", padx=14, pady=(10, 2))
        notes = "\n".join(l for l in (info.get("notes") or "").splitlines() if l.strip())
        self.text = tk.Label(self, text=(notes[:700] + (" ..." if len(notes) > 700 else "")) or "(no release notes)",
                             bg=CARD, fg=MUTED, font=(FONT, 9), justify="left", anchor="w", wraplength=900)
        self.text.pack(fill="x", padx=14, pady=(2, 6))
        self.btns = tk.Frame(self, bg=CARD)
        self.btns.pack(fill="x", padx=12, pady=(0, 10))
        self.show_buttons()

    def _clear(self):
        for w in self.btns.winfo_children():
            w.destroy()

    def show_buttons(self):
        self._clear()
        if comfy_update.is_git_copy():
            self.text.configure(text=self.text.cget("text") + "\n\nThis copy was made with git: update it with git pull.")
        else:
            Pill(self.btns, "Download and install", command=self.install, selected=True, bg=CARD).pack(side="left", padx=2)
        Pill(self.btns, "What's new", command=lambda: webbrowser.open(self.info["page"]), bg=CARD).pack(side="left", padx=2)
        Pill(self.btns, "Skip this version", command=self.skip, bg=CARD).pack(side="left", padx=2)
        Pill(self.btns, "Not now", command=self.dismiss, bg=CARD).pack(side="left", padx=2)

    def skip(self):
        self.app.state["skip_version"] = self.info["version"]
        self.app._save_state()
        self.dismiss()

    def dismiss(self):
        self.app.update_card = None
        self.destroy()

    def install(self):
        app = self.app
        if app.proc and app.proc.poll() is None:
            messagebox.showinfo("Conjure", "A run is going. Install the update once it has ended.")
            return
        edited = comfy_update.edited_files()
        msg = ("Download Conjure %s from GitHub and install it?\n\nOnly Conjure's own program files are replaced: your "
               "settings, runs, learned data and models are kept. The files it replaces are kept too, so Settings > "
               "Go back to %s undoes it." % (self.info["version"], comfy_update.current_version()))
        if edited:
            msg += ("\n\nYou changed these of Conjure's files since the last update; they are replaced (your version "
                    "is kept in the backup):\n" + "\n".join("  " + f for f in edited[:12]))
        if not messagebox.askyesno("Update Conjure", msg):
            return
        self._clear()
        self.text.configure(text="Downloading...")

        def report(got, total):
            app.ui.put(lambda: self.winfo_exists() and self.text.configure(
                text="Downloading... %s%s" % (human(got), (" of " + human(total)) if total else "")))

        def work():
            try:
                root = comfy_update.download(self.info, report)
                app.ui.put(lambda: self.text.configure(text="Installing..."))
                rec = comfy_update.install(root, python=python_exe(), log=lambda t: app.ui.put(lambda: app.log_line("[update] %s\n" % t)))
                shutil.rmtree(os.path.dirname(os.path.dirname(root)) if os.path.basename(os.path.dirname(root)) == "new" else root,
                              ignore_errors=True)
                app.ui.put(lambda: self.done(rec))
            except Exception as e:
                err = str(e)
                app.ui.put(lambda: self.failed(err))
        threading.Thread(target=work, daemon=True).start()

    def done(self, rec):
        if not self.winfo_exists():
            return
        self.title.configure(text="Conjure is updated to %s" % rec["to"])
        self.text.configure(text="%d file(s) changed, %d added. Restart Conjure to use the new version. If something does "
                                 "not work, Settings > Go back to %s puts the old version back." % (
                                     len(rec["changed"]), len(rec["added"]), rec["from"]))
        self._clear()
        Pill(self.btns, "Restart now", command=self.app.restart, selected=True, bg=CARD).pack(side="left", padx=2)
        Pill(self.btns, "Later", command=self.dismiss, bg=CARD).pack(side="left", padx=2)

    def failed(self, err):
        if not self.winfo_exists():
            return
        self.text.configure(text="The update failed: %s\nNothing was changed unless it says so in Activity." % err)
        self.show_buttons()


class App:
    def __init__(self, root):
        self.root = root
        self.proc = None
        self.q = queue.Queue()
        self.ui = queue.Queue()          # work from helper threads that must run on the window's own thread
        self.thumbs = queue.Queue()
        self.all_lines = []
        self.run_dir = None
        self.round, self.max_rounds = 0, 1
        self.items = []                  # results of this run: dicts (round, cand, file, score, notes)
        self.by_key = {}
        self.round_prompts = {}
        self.collecting_prompt = None
        self.started = None
        self.stage = "Ready"
        self.asked = set()
        self.stopping_since = None
        self.stop_file = None
        self.best_file = None
        self.thumb_cache = {}
        self.photo_refs = {}
        self.selected = None
        self.view = "create"
        self.download_card = None
        self.plan_card = None            # the next plan a run below the pass score proposed
        self.update_card = None          # a new version of Conjure is out
        self.plan_file = None            # the plan the next run follows (--plan)
        self.resume_dir = None           # the run the next start carries on (--resume)
        self.pending_resume = None       # a run to carry on once the one going now ends
        self.start_image = None          # your picture: the next video starts from it, or the next image edits it
        self.chip_path = None
        self._verdicts = {}              # results.json path -> (mtime, data)
        self.log_win = None
        self.settings_win = None
        self.history = []
        self.state = self._load_state()
        self.cfg = {}

        root.title("Conjure")
        root.geometry(self.state.get("geometry", "1280x860"))
        root.minsize(980, 680)
        root.configure(bg=BG)
        self._styles()
        default_settings = judge.SETTINGS_FILE if judge else os.path.join(HERE, "comfy_judge_settings.py")
        self.settings_path = tk.StringVar(value=self.state.get("settings", default_settings))
        self.workflow_path = tk.StringVar(value=self.state.get("workflow", ""))
        self.style_var = tk.StringVar(value=self.state.get("style", "auto"))
        self.rounds, self.per_image = tk.StringVar(), tk.StringVar()
        self.per_video, self.threshold = tk.StringVar(), tk.StringVar()
        self.build_only = tk.BooleanVar(value=False)
        self.allow_dl = tk.BooleanVar(value=True)
        self.details = tk.BooleanVar(value=False)
        self.check_updates = tk.BooleanVar(value=self.state.get("check_updates", True))   # look for new versions
        # sign-in keys for model downloads, kept in gui_state.json on this computer; each is only sent to its own site
        self._keys_set = set()
        self.civitai_key = tk.StringVar(value=self.state.get("civitai_key", ""))
        self.hf_token = tk.StringVar(value=self.state.get("hf_token", ""))
        self._apply_keys()
        self.phone_on = tk.BooleanVar(value=bool(self.state.get("phone_on", False)))   # the phone page (Settings > Phone)
        self.remote = None
        self._apply_settings_defaults()

        self._build_top()
        self.body = tk.Frame(root, bg=BG)
        self.body.pack(fill="both", expand=True)
        self._build_composer()
        self._build_status()
        self._build_main()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind_all("<MouseWheel>", self._wheel)
        if not sys.platform.startswith("win"):
            self.root.bind_all("<Button-4>", self._wheel)
            self.root.bind_all("<Button-5>", self._wheel)
        threading.Thread(target=self._thumb_worker, daemon=True).start()
        self.root.after(100, self._pump)
        self.root.after(1000, self._tick)
        self.refresh_history()
        self.root.after(5000, self.auto_update_check)
        self.show_view("create")
        if self.phone_on.get():
            self.root.after(500, self.phone_start)

    # ---------------------------------------------------------------- layout
    def _styles(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("Dark.Horizontal.TProgressbar", troughcolor=CARD, background=WHITE, bordercolor=BG,
                     lightcolor=WHITE, darkcolor=WHITE, thickness=4)
        st.configure("Dark.Vertical.TScrollbar", troughcolor=BG, background=CARD_HI, bordercolor=BG, arrowcolor=MUTED,
                     lightcolor=CARD_HI, darkcolor=CARD_HI)
        st.configure("TSpinbox", fieldbackground=CARD, background=CARD_HI, foreground=TEXT, arrowcolor=TEXT, bordercolor=LINE)
        st.configure("TCombobox", fieldbackground=CARD, background=CARD_HI, foreground=TEXT, arrowcolor=TEXT, bordercolor=LINE)
        st.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", TEXT)])
        st.configure("TEntry", fieldbackground=CARD, foreground=TEXT, bordercolor=LINE, insertcolor=TEXT)
        st.configure("TCheckbutton", background=PANEL, foreground=TEXT, indicatorbackground=CARD, indicatorforeground=TEXT)
        st.map("TCheckbutton", background=[("active", PANEL)])
        self.root.option_add("*TCombobox*Listbox.background", CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)

    def _build_top(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=18, pady=(12, 6))
        tk.Label(top, text="Conjure", bg=BG, fg=TEXT, font=(FONT, 15, "bold")).pack(side="left")
        tk.Label(top, text="  ComfyUI + LM Studio", bg=BG, fg=FAINT, font=(FONT, 10)).pack(side="left", pady=(4, 0))
        right = tk.Frame(top, bg=BG)
        right.pack(side="right")
        self.view_seg = Segmented(right, ["Create", "Library"], "Create", lambda v: self.show_view(v.lower()), bg=BG)
        self.view_seg.pack(side="left", padx=(0, 16))
        Pill(right, "Activity", command=self.open_log, bg=BG).pack(side="left", padx=2)
        Pill(right, "Settings", command=self.open_settings, bg=BG).pack(side="left", padx=2)

    def _build_main(self):
        self.main = tk.Frame(self.body, bg=BG)
        self.main.pack(fill="both", expand=True, padx=18, pady=(4, 6))
        # gallery (scrollable grid of cards)
        left = tk.Frame(self.main, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(left, orient="vertical", command=self.canvas.yview, style="Dark.Vertical.TScrollbar")
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.grid = tk.Frame(self.canvas, bg=BG)
        self.grid_win = self.canvas.create_window(0, 0, window=self.grid, anchor="nw")
        self.grid.bind("<Configure>", lambda e: self._fit_gallery())
        self.canvas.bind("<Configure>", self._relayout)
        self.empty = tk.Label(self.canvas, text="", bg=BG, fg=MUTED, font=(FONT, 13), justify="center")
        self.empty_bar = ThinBar(self.canvas, height=8, width=360)      # the same progress, big, while nothing is shown yet
        # detail panel: all of it scrolls when the window is too short for it (the explanation text keeps its own
        # scrolling too, and fills whatever room is left when everything fits)
        self.douter = outer = tk.Frame(self.main, bg=PANEL, width=400)
        outer.pack(side="right", fill="y", padx=(14, 0))
        outer.pack_propagate(False)
        self.dcanvas = tk.Canvas(outer, bg=PANEL, highlightthickness=0)
        self.dsb = ttk.Scrollbar(outer, orient="vertical", command=self.dcanvas.yview, style="Dark.Vertical.TScrollbar")
        self.dcanvas.configure(yscrollcommand=self._detail_scrolled)
        self.dcanvas.pack(side="left", fill="both", expand=True)
        self.detail = tk.Frame(self.dcanvas, bg=PANEL)
        self.detail_win = self.dcanvas.create_window(0, 0, window=self.detail, anchor="nw")
        self.dcanvas.bind("<Configure>", lambda e: self._fit_detail())
        bigbox = tk.Frame(self.detail, bg="#000", width=376, height=300)
        bigbox.pack(padx=12, pady=(12, 8))
        bigbox.pack_propagate(False)
        self.big = tk.Label(bigbox, bg="#000", fg=MUTED, text="Select a result", font=(FONT, 10))
        self.big.pack(fill="both", expand=True)
        self.big.bind("<Button-1>", lambda e: self._click_preview())
        self.big.bind("<Double-1>", lambda e: self._double_preview())
        # under a video: how far it has played (click to jump) and its time
        self.vbar = tk.Frame(self.detail, bg=PANEL)
        self.vseek = video_player.SeekBar(self.vbar, lambda f: self.inline and self.inline.seek(f * self.inline.duration),
                                          bg=CARD, fg=WHITE)
        self.vseek.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.vtime = tk.Label(self.vbar, text="", bg=PANEL, fg=MUTED, font=(FONT, 9))
        self.vtime.pack(side="right")
        self.vhint = tk.Label(self.detail, text="Click the video to play or pause it; double-click for a larger player",
                              bg=PANEL, fg=MUTED, font=(FONT, 8), anchor="w")
        self.inline = None              # the video playing in the preview, if any
        self.d_title = tk.Label(self.detail, bg=PANEL, fg=TEXT, font=(FONT, 11, "bold"), anchor="w", justify="left", wraplength=370)
        self.d_title.pack(fill="x", padx=14)
        self.d_notes = tk.Label(self.detail, bg=PANEL, fg=MUTED, font=(FONT, 9), anchor="w", justify="left", wraplength=370)
        self.d_notes.pack(fill="x", padx=14, pady=(4, 8))
        row = tk.Frame(self.detail, bg=PANEL)
        row.pack(fill="x", padx=10)
        Pill(row, "Open", command=self.open_selected).pack(side="left", padx=2)
        Pill(row, "Folder", command=self.open_selected_folder).pack(side="left", padx=2)
        self.reuse_btn = Pill(row, "Use this prompt", command=self.reuse_selected)
        self.reuse_btn.pack(side="left", padx=2)
        self.flow_btn = Pill(row, "Workflow", command=self.open_workflow)
        self.flow_btn.pack(side="left", padx=2)
        row2 = tk.Frame(self.detail, bg=PANEL)
        row2.pack(fill="x", padx=10, pady=(6, 0))
        self.frame_btn = Pill(row2, "Make a video from this picture", command=self.use_selected_as_start)
        self.frame_btn.pack(side="left", padx=2)
        self.frame_btn.set(enabled=False)
        self.edit_btn = Pill(row2, "Edit this picture", command=lambda: self.use_selected_as_start("Image"))
        self.edit_btn.pack(side="left", padx=2)
        self.edit_btn.set(enabled=False)
        tabs = tk.Frame(self.detail, bg=PANEL)
        tabs.pack(fill="x", padx=12, pady=(12, 4))
        self.d_tab = Segmented(tabs, ["Why this score", "Prompt"], "Why this score", lambda v: self._fill_detail())
        self.d_tab.pack(side="left")
        Pill(tabs, "Expand", command=self.expand_detail).pack(side="right")
        self.disagree_btn = Pill(tabs, "Disagree", command=self.disagree)
        self.disagree_btn.pack(side="right", padx=4)
        self.disagree_btn.set(enabled=False)
        self.d_prompt = dark_text(self.detail, height=12)
        self.d_prompt.configure(bg=PANEL, fg=MUTED, font=(FONT, 9), state="disabled")
        self.d_prompt.pack(fill="both", expand=True, padx=14, pady=(0, 12))

    def _build_status(self):
        self.status = tk.Frame(self.body, bg=BG)
        self.status.pack(side="bottom", fill="x", padx=18)
        row = tk.Frame(self.status, bg=BG)
        row.pack(fill="x")
        self.stage_lbl = tk.Label(row, text="Ready", bg=BG, fg=TEXT, font=(FONT, 10, "bold"))
        self.stage_lbl.pack(side="left")
        self.step_lbl = tk.Label(row, text="", bg=BG, fg=MUTED, font=(FONT, 10))     # e.g. "sampling step 12 of 25"
        self.step_lbl.pack(side="left", padx=(10, 0))
        self.time_lbl = tk.Label(row, text="", bg=BG, fg=FAINT, font=(FONT, 9))
        self.time_lbl.pack(side="right")
        self.best_lbl = tk.Label(row, text="", bg=BG, fg=GOOD, font=(FONT, 10, "bold"))
        self.best_lbl.pack(side="right", padx=16)
        bars = tk.Frame(self.status, bg=BG)
        bars.pack(fill="x", pady=(5, 8))
        bars.columnconfigure(1, weight=1)
        tk.Label(bars, text="Run", bg=BG, fg=FAINT, font=(FONT, 8)).grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.progress = ThinBar(bars, height=8)                    # the whole run
        self.progress.grid(row=0, column=1, sticky="ew")
        self.round_lbl = tk.Label(bars, text="Round", bg=BG, fg=FAINT, font=(FONT, 8))
        self.round_lbl.grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(4, 0))
        self.round_bar = ThinBar(bars, height=4, fill=MUTED)       # the round being made and judged
        self.round_bar.grid(row=1, column=1, sticky="ew", pady=(4, 0))

    def _build_composer(self):
        outer = tk.Frame(self.body, bg=BG)
        outer.pack(side="bottom", fill="x", padx=18, pady=(0, 16))
        box = tk.Frame(outer, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        box.pack(fill="x")
        # your picture: a video starts from it, or an image edits it (shown only when one is chosen)
        self.chip = tk.Frame(box, bg=CARD)
        self.chip_img = tk.Label(self.chip, bg=CARD)
        self.chip_img.pack(side="left", padx=(6, 8), pady=6)
        self.chip_lbl = tk.Label(self.chip, bg=CARD, fg=TEXT, font=(FONT, 9), anchor="w", justify="left")
        self.chip_lbl.pack(side="left")
        Pill(self.chip, "Remove", command=lambda: self.set_start_image(None), bg=CARD).pack(side="left", padx=10)
        self.prompt = dark_text(box, height=3)
        self.prompt.configure(bg=PANEL, font=(FONT, 12), padx=6, pady=6)
        self.prompt.pack(fill="x", padx=10, pady=(10, 4))
        self.placeholder = "Describe what you want to make..."
        text = self.state.get("prompt", "")
        if text:
            self.prompt.insert("1.0", text)
            self.prompt.edit_reset()                # the restored prompt is the starting point, not an undoable edit
        else:
            self._show_placeholder()
        self.prompt.bind("<FocusIn>", self._hide_placeholder)
        self.prompt.bind("<FocusOut>", lambda e: self._show_placeholder() if not self.prompt_text() else None)
        self.prompt.bind("<Control-Return>", lambda e: (self.make_or_stop(), "break")[1])
        # Enter makes (never stops a run, so a stray Enter can't end one); Shift+Enter starts a new line
        for k in ("<Return>", "<KP_Enter>"):
            self.prompt.bind(k, lambda e: (self.start(), "break")[1])
        self.prompt.bind("<Shift-Return>", lambda e: None)          # falls through to Tk's normal newline

        bar = tk.Frame(box, bg=PANEL)
        bar.pack(fill="x", padx=10, pady=(0, 10))
        media = self.state.get("media", "image")
        self.media_seg = Segmented(bar, ["Image", "Video"], "Video" if media == "video" else "Image", self._media_changed)
        self.media_seg.pack(side="left")
        self.len_box = tk.Frame(bar, bg=PANEL)
        tk.Label(self.len_box, text="Length", bg=PANEL, fg=FAINT, font=(FONT, 9)).pack(side="left", padx=(14, 4))
        self.len_seg = Segmented(self.len_box, ["Auto", "5s", "6s", "8s", "10s"], self.state.get("length", "Auto"))
        self.len_seg.pack(side="left")
        self.shape_box = tk.Frame(bar, bg=PANEL)
        self.shape_box.pack(side="left")
        tk.Label(self.shape_box, text="Shape", bg=PANEL, fg=FAINT, font=(FONT, 9)).pack(side="left", padx=(14, 4))
        shapes = ["Auto", "1:1", "16:9", "9:16", "4:3", "3:4"]
        self.shape_seg = Segmented(self.shape_box, shapes, self.state.get("shape", "Auto"), icons=dict(
            {s: tuple(int(x) for x in s.split(":")) for s in shapes if ":" in s}, Auto="any"))
        self.shape_seg.pack(side="left")
        # pictures only: the look to make it in - the looks the installed picture models make (named during runs),
        # or Any, as if no style was asked for, so nothing is chosen or left out for its style
        self.look_box = tk.Frame(bar, bg=PANEL)
        tk.Label(self.look_box, text="Style", bg=PANEL, fg=FAINT, font=(FONT, 9)).pack(side="left", padx=(14, 4))
        saved = str(self.state.get("art_style") or "Any")
        self.look_var = tk.StringVar(value=saved[:1].upper() + saved[1:])
        self.look_pill = Pill(self.look_box, self.look_var.get() + "  \u25be", command=self.pick_look)
        self.look_pill.pack(side="left")
        self.make_btn = Pill(bar, "Make", command=self.make_or_stop, selected=True, big=True, width=110)
        self.make_btn.pack(side="right")
        self.pic_btn = Pill(bar, "+ Picture", command=self.pick_start_image)
        self.pic_btn.pack(side="right", padx=10)
        self._media_changed(self.media_seg.value)

    def looks(self):
        """The Style list (pictures only): Any, then the looks the picture models here make, from model_styles.json
        (filled in during runs)."""
        try:
            with open(os.path.join(HERE, "model_styles.json"), encoding="utf-8") as fh:
                entries = json.load(fh)
        except (OSError, ValueError):
            entries = {}
        return ["Any"] + [x[:1].upper() + x[1:] for x in comfy_style.style_choices(entries, "image")]

    def set_look(self, value):
        self.look_var.set(value)
        self.look_pill.set(text=value + "  \u25be")

    def pick_look(self):
        """The Style menu, under its pill, in the window's colours."""
        menu = tk.Menu(self.root, tearoff=0, bg=CARD, fg=TEXT, activebackground=CARD_HI, activeforeground=WHITE,
                       bd=0, relief="flat", font=(FONT, 10))
        for v in self.looks():
            menu.add_radiobutton(label=v, value=v, variable=self.look_var, command=lambda v=v: self.set_look(v),
                                 selectcolor=WHITE)
        p = self.look_pill
        menu.tk_popup(p.winfo_rootx(), p.winfo_rooty() + p.winfo_height() + 2)

    def look(self):
        """The chosen style, or "" for Any - and always "" for a video, which has no Style choice."""
        v = self.look_var.get().strip()
        return "" if v.lower() in ("", "any") or self.media_seg.value == "Video" else v

    def _media_changed(self, value):
        if value == "Video":
            self.len_box.pack(side="left", before=self.shape_box)
            self.look_box.pack_forget()              # no Style for videos (the picture choice is kept for later)
        else:
            self.len_box.pack_forget()
            self.look_box.pack(side="left", after=self.shape_box)
        if self.start_image:                     # Image: the picture is edited; Video: the video starts from it
            self.set_start_image(self.start_image)

    def set_start_image(self, path, media=None):
        """Use this picture for the next run (None = no picture). With Image chosen it is edited; with Video the video
        starts from it. media ("Image"/"Video") switches the choice first."""
        self.start_image = path if path and os.path.isfile(path) else None
        if media and self.media_seg.value != media:
            self.media_seg.choose(media)         # comes back here through _media_changed
            return
        if not self.start_image:
            self.chip.pack_forget()
            self.placeholder = "Describe what you want to make..."
        else:
            video = self.media_seg.value == "Video"
            self.chip_lbl.configure(text=("The video starts from this picture:\n" if video else "This picture will be edited:\n")
                                    + os.path.basename(self.start_image) + "\n(choose Image or Video to change what happens to it)")
            if self.chip_path != self.start_image or not self.chip.winfo_ismapped():
                self.chip_path = self.start_image
                self.chip.pack(fill="x", padx=10, pady=(10, 0), before=self.prompt)
                self.chip_img.configure(image="", text="...", fg=MUTED)
                self._want_thumb(self.start_image, 72, 54, lambda ph: self.chip_img.configure(image=ph, text=""))
            self.placeholder = ("Describe what happens in the video (the motion, camera and sound)..." if video else
                                "Describe the change (e.g. make the jacket red leather, keep everything else)...")
        if not self.prompt_text():
            self.prompt.delete("1.0", "end")
            self._show_placeholder()

    def pick_start_image(self):
        path = filedialog.askopenfilename(title="Picture to edit, or to start a video from",
                                          filetypes=[("Pictures", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*.*")])
        if path:
            self.set_start_image(path)

    def _show_placeholder(self):
        if not self.prompt.get("1.0", "end").strip():
            self.prompt.insert("1.0", self.placeholder)
            self.prompt.configure(fg=FAINT)
            self.prompt.edit_reset()                # Ctrl+Z must never bring the grey hint back as text

    def _hide_placeholder(self, _=None):
        if self.prompt.cget("fg") == FAINT:
            self.prompt.delete("1.0", "end")
            self.prompt.configure(fg=TEXT)
            self.prompt.edit_reset()

    def prompt_text(self):
        t = self.prompt.get("1.0", "end").strip()
        return "" if self.prompt.cget("fg") == FAINT else t

    def set_prompt(self, text):
        self._hide_placeholder()
        self.prompt.edit_separator()                # replacing the text is one step Ctrl+Z can take back
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", text)
        self.prompt.edit_separator()
        self.prompt.configure(fg=TEXT)

    # ---------------------------------------------------------------- gallery
    def show_view(self, view):
        self.view = view
        self.view_seg.value = "Create" if view == "create" else "Library"
        for o, p in self.view_seg.pills.items():
            p.set(selected=(o.lower() == view))
        self.render()

    def cards_data(self):
        if self.view == "create":
            return self.items
        return self.history

    def render(self):
        for w in self.grid.winfo_children():
            w.destroy()
        data = self.cards_data()
        if not data:
            # a frame whose last card is gone keeps its old height in Tk: shrink it, so the view is not left far down
            self.grid.configure(width=1, height=1)
        if not data:
            msg = ("What do you want to see?\nDescribe it below, choose Image or Video, and press Make."
                   if self.view == "create" else "Nothing made yet.")
            busy = self.view == "create" and self.proc and self.proc.poll() is None
            if busy:
                msg = self._status_text()
            self.empty.configure(text=msg)
            self.empty.place(relx=0.5, rely=0.42, anchor="center")
            if busy:
                self.empty_bar.place(relx=0.5, rely=0.42, y=60, anchor="n")
            else:
                self.empty_bar.place_forget()
        else:
            self.empty.place_forget()
            self.empty_bar.place_forget()
        self.cards = []
        for it in data:
            self.cards.append(self._card(it))
        keys = {(it.get("file"), it.get("round"), it.get("cand"), it.get("title")) for it in data}
        if keys and not keys & getattr(self, "_shown_keys", set()):
            self.canvas.yview_moveto(0)       # other results than before (a new run, the other view): start at the top
        self._shown_keys = keys
        self._relayout()
        if data and (self.selected not in data):
            best = max((d for d in data if isinstance(d.get("score"), float)), key=lambda d: d["score"], default=data[0])
            self.select(best if self.view == "create" else data[0])
        elif self.selected in data:
            self.select(self.selected)
        elif not data:                       # nothing in this view: clear the panel (the old pick belongs to the other view)
            self.selected = None
            self.big.configure(image="", text="Select a result")
            self.d_title.configure(text="")
            self.d_notes.configure(text="")
            self.d_prompt.configure(state="normal")
            self.d_prompt.delete("1.0", "end")
            self.d_prompt.configure(state="disabled")
            self.frame_btn.set(enabled=False)
            self.edit_btn.set(enabled=False)
            self.disagree_btn.set(enabled=False)

    def _card(self, it):
        card = tk.Frame(self.grid, bg=CARD, highlightthickness=2, highlightbackground=CARD, cursor="hand2")
        box = tk.Frame(card, bg="#000", width=240, height=180)
        box.pack()
        box.pack_propagate(False)
        img = tk.Label(box, bg="#000", text="...", fg=FAINT, font=(FONT, 9))
        img.pack(fill="both", expand=True)
        cap = tk.Frame(card, bg=CARD)
        cap.pack(fill="x", padx=8, pady=6)
        title = it.get("title") or "Round %d  #%d" % (it["round"], it["cand"] + 1)
        tk.Label(cap, text=title, bg=CARD, fg=MUTED, font=(FONT, 9), anchor="w", width=24).pack(side="left")
        score = it.get("score")
        if isinstance(score, float):
            thr = self._thr()
            col = GOOD if score >= thr else OK if score >= 6 else BAD
            mine = comfy_feedback.for_file(it.get("file"))
            if mine and isinstance(mine.get("your_score"), (int, float)):     # your Disagree score counts, not the judge's
                ys = float(mine["your_score"])
                col = GOOD if ys >= thr else OK if ys >= 6 else BAD
                tk.Label(cap, text=" you %.1f " % ys, bg=col, fg="#111", font=(FONT, 9, "bold")).pack(side="right")
                tk.Label(cap, text="judge %.1f " % score, bg=CARD, fg=FAINT, font=(FONT, 8)).pack(side="right")
            else:
                tk.Label(cap, text=" %.1f " % score, bg=col, fg="#111", font=(FONT, 9, "bold")).pack(side="right")
        else:
            tk.Label(cap, text=str(score or "..."), bg=CARD_HI, fg=MUTED, font=(FONT, 9)).pack(side="right")
        if it.get("best"):
            tk.Label(cap, text="BEST ", bg=CARD, fg=GOOD, font=(FONT, 8, "bold")).pack(side="right")
        for w in (card, box, img, cap) + tuple(cap.winfo_children()):
            w.bind("<Button-1>", lambda e, d=it: self.select(d))
            w.bind("<Double-1>", lambda e, d=it: self._double_card(d))
        card.item, card.img = it, img
        f = it.get("file")
        if f and os.path.exists(f):
            self._want_thumb(f, 240, 180, lambda ph, l=img: l.configure(image=ph, text=""))
        elif f:
            img.configure(text="(file missing)")
        else:
            img.configure(text="being made..." if it.get("score") is None else "")
        return card

    def _relayout(self, _=None):
        width = self.canvas.winfo_width()
        cols = max(1, (width - 10) // 256)
        for i, c in enumerate(getattr(self, "cards", [])):
            c.grid(row=i // cols, column=i % cols, padx=6, pady=6, sticky="n")
        self.canvas.itemconfigure(self.grid_win, width=max(width, 1))
        self._fit_gallery()

    def _fit_gallery(self):
        """The gallery scrolls only as far as its cards go: never past the last row, and not at all when they all
        fit. When the cards change (a new run, the other view), a view that was further down moves up to them."""
        c = self.canvas
        self.grid.update_idletasks()          # the cards' new size (Tk does not always report a shrink by itself)
        view = max(c.winfo_height(), 1)
        need = self.grid.winfo_reqheight() if getattr(self, "cards", None) else 0
        height = max(view, need)
        c.configure(scrollregion=(0, 0, max(c.winfo_width(), 1), height))
        top = c.canvasy(0)
        if top > height - view or top < 0:
            c.yview_moveto(max(0, height - view) / float(height))

    def _fit_detail(self):
        """The panel's content is as wide as the panel, and at least as tall as it (so the explanation text fills
        the room that is left); taller content scrolls."""
        c = self.dcanvas
        self.detail.update_idletasks()
        need = self.detail.winfo_reqheight()
        self.dcanvas.itemconfigure(self.detail_win, width=max(c.winfo_width(), 1), height=max(c.winfo_height(), need))
        c.configure(scrollregion=(0, 0, c.winfo_width(), max(c.winfo_height(), need)))

    def _detail_scrolled(self, first, last):
        """Show the panel's scrollbar only while its content does not fit."""
        self.dsb.set(first, last)
        if float(first) <= 0.0 and float(last) >= 1.0:
            if self.dsb.winfo_ismapped():
                self.dsb.pack_forget()
                self.douter.configure(width=400)
        elif not self.dsb.winfo_ismapped():
            # the panel grows by the scrollbar's width, so the preview and text keep their room
            self.douter.configure(width=400 + max(self.dsb.winfo_reqwidth(), 12))
            self.dsb.pack(side="right", fill="y", before=self.dcanvas)

    def _wheel(self, e):
        w = self.root.winfo_containing(e.x_root, e.y_root)
        if getattr(e, "num", None) in (4, 5):        # Linux sends the wheel as buttons 4 (up) and 5 (down)
            step = -1 if e.num == 4 else 1
        else:
            step = int(-e.delta / 120) or (-1 if e.delta > 0 else 1)
        def scroll(canvas):
            top, bottom = canvas.yview()
            if (step < 0 and top > 0.0) or (step > 0 and bottom < 1.0):   # nothing to scroll to: stay put
                canvas.yview_scroll(step, "units")
        while w is not None:
            if w is self.canvas:
                scroll(self.canvas)
                return
            if w is self.d_prompt:
                top, bottom = self.d_prompt.yview()
                if (step < 0 and top > 0.0) or (step > 0 and bottom < 1.0):
                    return               # the text scrolls itself; at its end the whole panel scrolls on
                scroll(self.dcanvas)
                return
            if w is self.dcanvas:
                scroll(self.dcanvas)
                return
            w = w.master

    def select(self, it):
        self.selected = it
        for c in getattr(self, "cards", []):
            c.configure(highlightbackground=WHITE if c.item is it else CARD)
        score = it.get("score")
        if self.view == "create":
            title = "Round %s, result %d" % (it.get("round", "?"), it.get("cand", 0) + 1)
        else:
            title = it.get("when", "")
        if isinstance(score, float):
            title += "   -   %.1f / 10" % score
        self.d_title.configure(text=title)
        self.d_notes.configure(text=it.get("notes") or "")
        self._fill_detail()
        self.reuse_btn.set(enabled=(self.view == "library"))
        f = it.get("file")
        pic = bool(f and os.path.isfile(f) and f.lower().endswith(PICTURE_EXT))
        self.frame_btn.set(enabled=pic)
        self.edit_btn.set(enabled=pic)
        self.disagree_btn.set(enabled=bool(f and isinstance(score, float)))
        self.flow_btn.set(enabled=bool(self.workflow_file(it)))
        self._stop_inline()
        if self._selected_video() and video_player.available():
            self.vbar.pack(fill="x", padx=12, pady=(0, 2), after=self.big.master)
            self.vhint.pack(fill="x", padx=14, pady=(0, 6), after=self.vbar)
            self.vseek.set(0)
            self.vtime.configure(text="")
        else:
            self.vbar.pack_forget()
            self.vhint.pack_forget()
        if f and os.path.exists(f):
            self.big.configure(image="", text="loading...")
            self._want_thumb(f, 376, 300, lambda ph: self.big.configure(image=ph, text="") if self.selected is it else None)
        else:
            self.big.configure(image="", text="(no file yet)")

    def _fill_detail(self):
        self.root.after_idle(self._fit_detail)      # the new title, notes or video bar change the panel's height
        it = self.selected
        if not it:
            return
        if self.d_tab.value == "Prompt":
            text = it.get("request") if self.view == "library" else self.round_prompts.get(it.get("round"), "")
            if self.view == "library" and it.get("used"):
                text = "REQUEST: %s\n\nPROMPT THE MODEL GOT:\n%s" % (it.get("request", ""), it["used"])
        else:
            text = self.explain(it)
        self.d_prompt.configure(state="normal")
        self.d_prompt.delete("1.0", "end")
        self.d_prompt.insert("1.0", text or "")
        self.d_prompt.configure(state="disabled")

    def expand_detail(self):
        """The explanation (or prompt) in a window of its own, big enough to read in full."""
        if not self.selected:
            return
        win = tk.Toplevel(self.root)
        win.title(self.d_title.cget("text") or "Details")
        win.configure(bg=BG)
        win.geometry("760x640")
        txt = dark_text(win)
        txt.configure(font=(FONT, 10), padx=12, pady=10)
        sb = ttk.Scrollbar(win, orient="vertical", command=txt.yview, style="Dark.Vertical.TScrollbar")
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(fill="both", expand=True)
        txt.insert("1.0", self.d_prompt.get("1.0", "end").rstrip())
        txt.configure(state="disabled")

    def verdict_for(self, it):
        """The judge's full verdict for a result, from the run's results.json (written after every round)."""
        f = it.get("file")
        d = it.get("dir") or (os.path.dirname(f) if f else self.run_dir)
        if not d:
            return None
        res = os.path.join(d, "results.json")
        try:
            stamp = os.path.getmtime(res)
            cached = self._verdicts.get(res)
            if not cached or cached[0] != stamp:
                with open(res, encoding="utf-8") as fh:
                    cached = (stamp, json.load(fh))
                self._verdicts[res] = cached
        except (OSError, ValueError):
            return None
        data = cached[1]
        name = os.path.basename(f or "").lower()
        for c in data.get("candidates") or []:
            if name and os.path.basename(str(c.get("file") or "")).lower() == name:
                return c
            if not name and c.get("round") == it.get("round") and c.get("cand") == it.get("cand"):
                return c
        return None

    def run_of(self, it):
        """The run's results.json contents for a result (cached by verdict_for), or {}."""
        f = it.get("file")
        d = it.get("dir") or (os.path.dirname(f) if f else self.run_dir)
        cached = self._verdicts.get(os.path.join(d, "results.json")) if d else None
        return cached[1] if cached else {}

    def disagree(self):
        """Tell the judge it scored this result wrongly: your score and why. Saved in judge_feedback.json; the judge
        reads it before later verdicts."""
        it = self.selected
        if not it or not it.get("file"):
            return
        v = self.verdict_for(it) or {}
        run = self.run_of(it)
        old = comfy_feedback.for_file(it["file"])
        judge_score = v.get("judge_score", v.get("score", it.get("score")))
        w = tk.Toplevel(self.root)
        w.title("Disagree with the judge")
        w.configure(bg=PANEL)
        w.transient(self.root)
        w.resizable(False, False)
        tk.Label(w, text="The judge gave this %s." % ("%.1f / 10" % judge_score if isinstance(judge_score, (int, float)) else "a score"),
                 bg=PANEL, fg=TEXT, font=(FONT, 11, "bold")).pack(anchor="w", padx=16, pady=(14, 2))
        if v.get("reason"):
            tk.Label(w, text="Its reason: " + v["reason"], bg=PANEL, fg=MUTED, font=(FONT, 9), wraplength=460,
                     justify="left").pack(anchor="w", padx=16)
        row = tk.Frame(w, bg=PANEL)
        row.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(row, text="Your score", bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(side="left")
        mine = tk.StringVar(value=str((old or {}).get("your_score", judge_score if isinstance(judge_score, (int, float)) else 5)))
        ttk.Spinbox(row, textvariable=mine, from_=0, to=10, increment=0.5, width=6).pack(side="left", padx=8)
        tk.Label(row, text="/ 10", bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(side="left")
        ask = tk.Frame(w, bg=PANEL)          # "What was WRONG with it?" in red, "What was RIGHT with it?" in green
        ask.pack(anchor="w", padx=16, pady=(8, 2))
        ask_parts = [tk.Label(ask, bg=PANEL, fg=MUTED, font=(FONT, 10)),
                     tk.Label(ask, bg=PANEL, font=(FONT, 10, "bold")),
                     tk.Label(ask, bg=PANEL, fg=MUTED, font=(FONT, 10))]
        for x in ask_parts:
            x.pack(side="left")
        ask_hint = tk.Label(w, bg=PANEL, fg=MUTED, font=(FONT, 9), wraplength=460, justify="left")
        ask_hint.pack(anchor="w", padx=16, pady=(0, 2))

        def way():
            """"lower" or "higher" than the judge's score (None while the two are the same or the box is not a number)."""
            try:
                ys = float(mine.get())
            except ValueError:
                return None
            if not isinstance(judge_score, (int, float)) or ys == judge_score:
                return None
            return "lower" if ys < judge_score else "higher"

        def asked(*_):
            k = way()
            word, colour, hint = {
                "lower": ("WRONG", BAD, "You scored it lower than the judge: say what it missed or got wrong."),
                "higher": ("RIGHT", GOOD, "You scored it higher than the judge: say what it complained about that is "
                                          "fine, or did not give it credit for."),
            }.get(k, ("", MUTED, ""))
            if k:
                ask_parts[0].config(text="What was ")
                ask_parts[1].config(text=word, fg=colour)
                ask_parts[2].config(text=" with it?")
            else:
                ask_parts[0].config(text="Change the score: lower to say what was ")
                ask_parts[1].config(text="", fg=MUTED)
                ask_parts[2].config(text="wrong, higher to say what was right.")
            ask_hint.config(text=hint)
        mine.trace_add("write", asked)
        asked()
        # each part of the request: there / partly / missing, as you saw it (optional). The judge cannot always see
        # these; your answers say exactly which judge saw them right, with nothing left to guess from your words.
        parts = [str(c.get("item")) for c in (v.get("checklist") or []) if isinstance(c, dict) and c.get("item")]
        said = dict((old or {}).get("parts") or {})
        part_vars = {}
        if parts:
            tk.Label(w, text="Each part of the request, as you saw it (optional; with these marked, the note below "
                             "is optional too):", bg=PANEL, fg=MUTED, wraplength=460, justify="left",
                     font=(FONT, 10)).pack(anchor="w", padx=16, pady=(10, 2), before=ask)
            box = tk.Frame(w, bg=PANEL)
            box.pack(fill="x", padx=16, before=ask)
            colours = {"there": GOOD, "partly": OK, "missing": BAD}
            for i, part in enumerate(parts[:8]):
                var = tk.StringVar(value=said.get(part, ""))
                part_vars[part] = var
                tk.Label(box, text=part, bg=PANEL, fg=TEXT, font=(FONT, 9), wraplength=250, justify="left",
                         anchor="w").grid(row=i, column=0, sticky="w", pady=1)
                for j, choice in enumerate(("there", "partly", "missing")):
                    tk.Radiobutton(box, text=choice, value=choice, variable=var, indicatoron=0, width=7,
                                   bg=CARD, fg=TEXT, selectcolor=colours[choice], activebackground=CARD_HI,
                                   activeforeground=WHITE, relief="flat", bd=0, font=(FONT, 9),
                                   highlightthickness=0).grid(row=i, column=1 + j, padx=2, pady=1)
                tk.Button(box, text="clear", command=lambda v_=var: v_.set(""), bg=PANEL, fg=FAINT, relief="flat",
                          bd=0, font=(FONT, 8), activebackground=PANEL, activeforeground=MUTED,
                          cursor="hand2").grid(row=i, column=4, padx=(4, 0))
        why = dark_text(w, height=5, width=60)
        why.pack(fill="x", padx=16)
        if old:
            why.insert("1.0", old.get("why", ""))
        live = bool(self.proc and self.proc.poll() is None and self.run_dir and
                    os.path.normcase(os.path.dirname(os.path.abspath(it["file"]))) == os.path.normcase(os.path.abspath(self.run_dir)))
        tk.Label(w, text=("This run is still going: once the judge finishes the round it is on, your score replaces the "
                          "judge's (so it decides which result is best and whether the run has passed), and the next "
                          "round's prompt is planned from what you say here. " if live else
                          "This run has ended. If you score its passing result below the pass mark (and nothing else "
                          "in it passes), the run carries on from where it ended, planning its next round from what you "
                          "say here. The workflow that made it also loses that win, so it is less likely to be chosen "
                          "again. ") +
                         "The judge also reads your corrections before scoring later results, so it learns what you "
                         "count as a problem. They stay on this computer (judge_feedback.json).",
                 bg=PANEL, fg=FAINT, font=(FONT, 8), wraplength=460, justify="left").pack(anchor="w", padx=16, pady=(6, 0))
        bar = tk.Frame(w, bg=PANEL)
        bar.pack(fill="x", padx=16, pady=14)

        def save():
            text = why.get("1.0", "end").strip()
            try:
                score = max(0.0, min(10.0, float(mine.get())))
            except ValueError:
                messagebox.showerror("Disagree", "Your score must be a number from 0 to 10.", parent=w)
                return
            marked = {k: x.get() for k, x in part_vars.items() if x.get()}
            if not text and not marked:
                messagebox.showerror("Disagree", "Say what was %s with it, or mark the parts of the request - that is "
                                     "what the judge learns from." % ("right" if way() == "higher" else "wrong"), parent=w)
                return
            w.destroy()
            self.save_correction(it, score, text, marked)

        def drop():
            w.destroy()
            self.remove_correction(it)
        Pill(bar, "Save", command=save, selected=True, bg=PANEL).pack(side="right")
        Pill(bar, "Cancel", command=w.destroy, bg=PANEL).pack(side="right", padx=6)
        if old:
            Pill(bar, "Remove my correction", command=drop, bg=PANEL).pack(side="left")
        why.focus_set()

    def save_correction(self, it, score, text, parts=None):
        """Save your score of a result and what was wrong (or right) with it - from the Disagree dialog or the phone
        page - and act on it as the dialog says. parts: {request part: there / partly / missing}, the ones you
        marked."""
        v = self.verdict_for(it) or {}
        run = self.run_of(it)
        judge_score = v.get("judge_score", v.get("score", it.get("score")))
        f = it["file"]
        live = bool(self.proc and self.proc.poll() is None and self.run_dir and
                    os.path.normcase(os.path.dirname(os.path.abspath(f))) == os.path.normcase(os.path.abspath(self.run_dir)))
        comfy_feedback.save_one({
            "file": f, "request": run.get("prompt") or it.get("request") or "",
            "media": "video" if f.lower().endswith(VIDEO_EXT) else "image",
            "edit": bool(run.get("start_image")) and not f.lower().endswith(VIDEO_EXT),
            "judge_score": judge_score if isinstance(judge_score, (int, float)) else None,
            "judge_match": v.get("match_score"), "judge_quality": v.get("quality_score"),
            "judge_reason": v.get("reason") or "",
            "judge_missing": v.get("missing") or [], "judge_wrong": v.get("wrong") or [],
            # no note, only parts marked: the marks in words are the note
            "your_score": score, "why": text or comfy_feedback.parts_note(parts),
            **({"parts": parts} if parts else {})})
        try:                # scored lower than the judge did: the recipe that made it loses that win
            if isinstance(judge_score, (int, float)) and score < judge_score:
                comfy_recipes.disagree(os.path.dirname(f))
            else:
                comfy_recipes.undisagree(os.path.dirname(f))
        except Exception:
            pass
        self._after_correction()
        if not live:
            self._resume_after_correction(f, judge_score, score)

    def remove_correction(self, it):
        comfy_feedback.remove(it["file"])
        try:
            comfy_recipes.undisagree(os.path.dirname(it["file"]))
        except Exception:
            pass
        self._after_correction()

    def _after_correction(self):
        self._fill_detail()
        if self.view == "create":
            sel = self.selected; self._mark_best(); self.selected = sel
            self.render()

    def explain(self, it):
        """Plain-language account of how the score was reached (and your correction of it, if any)."""
        text = self._explain(it)
        mine = comfy_feedback.for_file(it.get("file"))
        if mine:
            text = ("YOUR CORRECTION (%s): you scored it %g / 10 - %s\n(The judge reads this before scoring later "
                    "results. Disagree again to change it.)\n\n" % (mine.get("when", ""), mine.get("your_score", 0), mine.get("why", ""))) + (text or "")
        return text

    def _explain(self, it):
        v = self.verdict_for(it)
        if not v:
            if it.get("reason") or it.get("notes"):
                return "\n\n".join(x for x in (it.get("reason"), it.get("notes")) if x)
            return "The judge has not looked at this one yet." if it.get("score") in (None, "...") else ""
        thr = self._thr()
        score = v.get("score")
        if score is None:
            return "The judge could not score this one: %s" % (v.get("error") or "unknown problem")
        out = ["Score %.1f / 10 - %s (pass mark %.1f)" % (score, "passed" if score >= thr else "below the pass mark", thr), ""]
        if v.get("reason"):
            out += ["The judge says: " + v["reason"], ""]
        out.append("HOW THE SCORE WAS WORKED OUT")
        parts = []
        if "visual_score" in v:
            parts.append("Picture matches the request: %.0f/10" % v["visual_score"])
            parts.append("Sound matches the request: %.0f/10" % v["audio_score"])
        if "quality_score" in v:
            if "visual_score" not in v:
                parts.append("Matches the request: %.0f/10" % v.get("match_score", score))
            parts.append("Picture quality (separate check for flaws): %.0f/10" % v["quality_score"])
        for p_ in parts:
            out.append("  - " + p_)
        out.append("  - The final score is the LOWEST of these, so one weak part pulls the whole result down.")
        if v.get("missing") or v.get("wrong"):
            out.append("  - Part of the request is missing or wrong, so the score cannot go above 7.")
        cap = float(self.cfg.get("major_cap", 5.0) or 5.0)
        if any(d.get("severity") == "major" for d in v.get("defects") or []):
            out.append("  - A major flaw was found, so the score cannot go above %.0f." % cap)
        def block(title, items):
            items = [str(x) for x in items or [] if str(x).strip()]
            if items:
                out.extend(["", title] + ["  - " + x for x in items])
        block("MISSING FROM THE REQUEST", v.get("missing"))
        block("PRESENT BUT WRONG", v.get("wrong"))
        block("SOUND PROBLEMS", v.get("audio_problems"))
        flaws = []
        for d in v.get("defects") or []:
            flaws.append("%s%s: %s%s" % (d.get("severity", ""), (" (" + d["where"] + ")") if d.get("where") else "",
                                         d.get("what", ""), "  [not certain]" if d.get("unconfirmed") else ""))
        block("PICTURE FLAWS FOUND", flaws)
        if not (v.get("missing") or v.get("wrong") or v.get("audio_problems") or flaws):
            out += ["", "No problems were found."]
        if v.get("audio_analysis"):
            a = re.sub(r"\s*\([^)]*\)", "", str(v["audio_analysis"]))   # the measuring notes meant for the judge
            out += ["", "WHAT THE SOUND CHECK MEASURED", a.strip()]
        return "\n".join(out)

    def open_selected(self):
        if self.selected: open_path(self.selected.get("file"))

    # ---- videos play in the window
    def _selected_video(self):
        f = (self.selected or {}).get("file") or ""
        return f if f.lower().endswith(VIDEO_EXT) and not f.lower().endswith(".gif") and os.path.isfile(f) else ""

    def _stop_inline(self):
        if self.inline:
            self.inline.close()
            self.inline = None

    def _click_preview(self):
        f = self._selected_video()
        if not f or not video_player.available():
            return
        if self.inline is None or self.inline.path != f:
            self._stop_inline()
            try:
                self.inline = video_player.Player(self.big, f, 376, 300, self._inline_progress)
            except Exception as e:
                self.log_line("[window] cannot play %s here (%s) - use Open\n" % (os.path.basename(f), e))
                return
            self.inline.play()
        else:
            self.inline.toggle()

    def _inline_progress(self, pos, dur, playing):
        self.vseek.set(pos / dur if dur else 0)
        self.vtime.configure(text="%s / %s%s" % (video_player.clock(pos), video_player.clock(dur), "" if playing else "  (paused)"))

    def _double_preview(self):
        f = self._selected_video()
        if not f:
            self.open_selected(); return
        if not video_player.available():
            open_path(f); return
        self._stop_inline()
        try:
            video_player.PlayerWindow(self.root, f, self.d_title.cget("text"), bg=BG, fg=TEXT, accent=WHITE, font=(FONT, 9))
        except Exception as e:
            self.log_line("[window] cannot play %s here (%s) - opening it in your video player\n" % (os.path.basename(f), e))
            open_path(f)

    def _double_card(self, it):
        self.select(it)
        if self._selected_video() and video_player.available():
            self._click_preview()                        # plays it in the preview
        else:
            open_path(it.get("file"))

    def workflow_file(self, it):
        """The workflow (ComfyUI API format) that made this result, as its run saved it, or ""."""
        if not it:
            return ""
        g = str((self.verdict_for(it) or {}).get("graph") or "")
        f = it.get("file") or ""
        path = os.path.join(it.get("dir") or os.path.dirname(f), g) if g else ""
        return path if path and os.path.isfile(path) else ""

    def open_workflow(self):
        """Opens the workflow that made the selected result in ComfyUI: starts ComfyUI first when it is not running
        (with Conjure's add-on, which loads a workflow handed to it in the address), then opens ComfyUI in the browser
        with that workflow. A ComfyUI started without Conjure has no such add-on: the file is then shown in its folder
        to drag onto ComfyUI."""
        path = self.workflow_file(self.selected)
        if not path or getattr(self, "_flow_busy", False):
            return
        url = (self.cfg.get("comfy_base_url") or "http://127.0.0.1:8188").rstrip("/")
        name = re.sub(r"[^\w.-]", "_", "%s_%s" % (os.path.basename(os.path.dirname(path)), os.path.basename(path)))
        drop = os.path.join(HERE, "comfy_web", "open")
        try:
            os.makedirs(drop, exist_ok=True)
            shutil.copyfile(path, os.path.join(drop, name))
            for old in sorted(glob.glob(os.path.join(drop, "*.json")), key=os.path.getmtime)[:-20]:
                os.remove(old)                            # the last 20 opened are kept
        except OSError as e:
            self.log_line("[window] could not hand the workflow to ComfyUI (%s)\n" % e)
        run_busy = bool(self.proc and self.proc.poll() is None)
        self._flow_busy = True
        self.flow_btn.set(enabled=False)

        def up():
            try:
                with urllib.request.urlopen(url + "/system_stats", timeout=2):
                    return True
            except Exception:
                return False

        def has_addon():
            try:
                with urllib.request.urlopen(url + "/extensions", timeout=5) as r:
                    return any("/extensions/conjure/" in str(x) for x in json.load(r))
            except Exception:
                return False

        def work():
            note = ""
            if not up():
                if run_busy:
                    note = ("ComfyUI is closed while the run uses the graphics card for the judge. Try again once the "
                            "run makes its next results, or after it ends.")
                else:
                    self.root.after(0, lambda: self.log_line("[window] starting ComfyUI to open %s...\n" % os.path.basename(path)))
                    try:
                        subprocess.run([python_exe(), "-u", SCRIPT, "--settings", self.settings_path.get(), "--start-comfy"],
                                       cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                       env=dict(os.environ, PYTHONIOENCODING="utf-8", CONJURE_NO_NOTIFY="1"),
                                       creationflags=NO_WINDOW, timeout=900)
                    except Exception as e:
                        note = "ComfyUI could not be started (%s)." % e
                    if not note and not up():
                        note = "ComfyUI did not start (its output is in runs\\comfyui_server.log)."
            addon = not note and has_addon()
            self.root.after(0, lambda: done(note, addon))

        def done(note, addon):
            self._flow_busy = False
            self.flow_btn.set(enabled=bool(self.workflow_file(self.selected)))
            if addon:
                webbrowser.open(url + "/?conjure_open=" + urllib.parse.quote(name))
                self.log_line("[window] opened %s in ComfyUI\n" % os.path.basename(path))
                return
            show_in_folder(path)
            if not note:
                webbrowser.open(url)
                note = ("This ComfyUI was not started by Conjure, so Conjure cannot hand it the workflow. Drag the file "
                        "onto ComfyUI (now opening in your browser), or use Workflow > Open in ComfyUI.")
            messagebox.showinfo("Workflow", "The workflow that made this result is selected in the folder that just "
                                "opened (%s).\n\n%s" % (os.path.basename(path), note), parent=self.root)

        threading.Thread(target=work, daemon=True).start()

    def open_selected_folder(self):
        if self.selected:
            f = self.selected.get("file") or ""
            show_in_folder(f, self.selected.get("dir") or (os.path.dirname(f) if f else self.run_dir))

    def reuse_selected(self):
        if self.selected and self.view == "library":
            self.set_prompt(self.selected.get("request") or "")
            if self.selected.get("media"):
                self.media_seg.choose("Video" if self.selected["media"] == "video" else "Image")
            start = self.selected.get("start_image")
            self.set_start_image(start if start and os.path.isfile(start) else None)
            self.show_view("create")

    def use_selected_as_start(self, media="Video"):
        """Start a new video from the selected picture, or edit it (media="Image"): the request box is left for what to do."""
        f = (self.selected or {}).get("file")
        if not (f and os.path.isfile(f) and f.lower().endswith(PICTURE_EXT)):
            return
        self.set_start_image(f, media)
        self.set_prompt("")
        self.prompt.delete("1.0", "end")
        self.show_view("create")
        self.prompt.focus_set()

    # ---------------------------------------------------------------- thumbnails (one worker thread)
    def _want_thumb(self, path, w, h, apply):
        key = (path, w, h)
        if key in self.photo_refs:
            apply(self.photo_refs[key])
            return
        self.thumbs.put((path, w, h, apply))

    def _thumb_worker(self):
        while True:
            path, w, h, apply = self.thumbs.get()
            try:
                img = self.thumb_cache.get(path)
                if img is None:
                    src = path
                    if path.lower().endswith(VIDEO_EXT):
                        fd, src = tempfile.mkstemp(suffix=".jpg")
                        os.close(fd)
                        ff = self.cfg.get("ffmpeg_bin") or "ffmpeg"
                        subprocess.run([ff, "-y", "-loglevel", "error", "-ss", "1.5", "-i", path, "-frames:v", "1",
                                        "-vf", "scale=640:-2", src], capture_output=True, timeout=60, creationflags=NO_WINDOW)
                    img = Image.open(src)
                    img.load()
                    img.thumbnail((640, 640))
                    if src != path:
                        try: os.remove(src)
                        except OSError: pass
                    self.thumb_cache[path] = img
                im = img.copy()
                im.thumbnail((w, h))
                if path.lower().endswith(VIDEO_EXT):        # a small play mark on video frames
                    from PIL import ImageDraw
                    d = ImageDraw.Draw(im)
                    cx, cy, r = im.width // 2, im.height // 2, max(10, min(im.width, im.height) // 9)
                    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(0, 0, 0))
                    d.polygon([(cx - r // 3, cy - r // 2), (cx - r // 3, cy + r // 2), (cx + r // 2, cy)], fill=(255, 255, 255))
                self.ui.put(lambda im=im, key=(path, w, h), apply=apply: self._apply_thumb(key, im, apply))
            except Exception:
                pass

    def _apply_thumb(self, key, im, apply):
        ph = ImageTk.PhotoImage(im)
        self.photo_refs[key] = ph
        try:
            apply(ph)
        except tk.TclError:
            pass                                          # the card was redrawn meanwhile

    # ---------------------------------------------------------------- settings and log windows
    def _apply_settings_defaults(self):
        cfg = read_settings(self.settings_path.get())
        saved = self.state.get("numbers", {})
        self.rounds.set(saved.get("rounds", cfg.get("max_rounds", 3)))
        self.per_image.set(saved.get("per_image", cfg.get("batch_size", 4)))
        self.per_video.set(saved.get("per_video", cfg.get("video_batch_size", 2)))
        self.threshold.set(saved.get("threshold", cfg.get("pass_threshold", 8.0)))
        self.allow_dl.set(bool(cfg.get("ask_download", True)))
        self.cfg = cfg
        comfy_fit.SERVER_URL = cfg.get("comfy_base_url") or "http://127.0.0.1:8188"   # its card and memory reports

    def _thr(self):
        try:
            return float(self.threshold.get())
        except ValueError:
            return 8.0

    def open_settings(self):
        if self.settings_win and self.settings_win.winfo_exists():
            self.settings_win.lift()
            return
        w = self.settings_win = tk.Toplevel(self.root, bg=PANEL)
        w.title("Settings")
        w.transient(self.root)
        w.resizable(False, False)

        def row(label):
            f = tk.Frame(w, bg=PANEL)
            f.pack(fill="x", padx=16, pady=5)
            tk.Label(f, text=label, bg=PANEL, fg=MUTED, font=(FONT, 10), width=22, anchor="w").pack(side="left")
            return f
        for label, var, lo, hi, inc in (("Rounds (most tries)", self.rounds, 1, 20, 1),
                                        ("Images per round", self.per_image, 1, 16, 1),
                                        ("Video clips per round", self.per_video, 1, 8, 1),
                                        ("Pass score (out of 10)", self.threshold, 1, 10, 0.5)):
            ttk.Spinbox(row(label), textvariable=var, from_=lo, to=hi, increment=inc, width=7).pack(side="left")
        styles = ["auto"] + (list(judge.PROMPT_STYLES) if judge else [])
        ttk.Combobox(row("Prompt style"), textvariable=self.style_var, values=styles, width=12, state="readonly").pack(side="left")
        f = row("Settings file")
        ttk.Entry(f, textvariable=self.settings_path, width=46).pack(side="left")
        Pill(f, "Browse", command=self.pick_settings).pack(side="left", padx=4)
        Pill(f, "Edit", command=lambda: edit_text_file(self.settings_path.get())).pack(side="left")
        f = row("Use my own workflow")
        ttk.Entry(f, textvariable=self.workflow_path, width=46).pack(side="left")
        Pill(f, "Browse", command=self.pick_workflow).pack(side="left", padx=4)
        Pill(f, "Clear", command=lambda: self.workflow_path.set("")).pack(side="left")
        tk.Label(w, text="   (empty = build a new workflow from the models you have installed)", bg=PANEL, fg=FAINT,
                 font=(FONT, 9)).pack(anchor="w", padx=16)
        f = tk.Frame(w, bg=PANEL)
        f.pack(fill="x", padx=16, pady=(10, 4))
        ttk.Checkbutton(f, text="May ask me to download missing models", variable=self.allow_dl).pack(anchor="w")
        ttk.Checkbutton(f, text="Only build the workflow (do not generate)", variable=self.build_only).pack(anchor="w")
        f = tk.Frame(w, bg=PANEL)
        f.pack(fill="x", padx=16, pady=(8, 0))
        tk.Label(f, text="Downloads", bg=PANEL, fg=TEXT, font=(FONT, 10, "bold")).pack(anchor="w")
        tk.Label(f, text="Civitai lets Conjure download models only with your Civitai API key (free: Get one opens Civitai's "
                 "account security page, where API Keys are made). A Hugging Face token is only needed for models you must accept a licence for. "
                 "Kept on this computer (gui_state.json); each is only sent to its own site.", bg=PANEL, fg=FAINT,
                 font=(FONT, 9), wraplength=560, justify="left").pack(anchor="w")
        for label, var, page in (("Civitai API key", self.civitai_key, "https://civitai.com/user/account/security"),
                                 ("Hugging Face token", self.hf_token, "https://huggingface.co/settings/tokens")):
            k = tk.Frame(f, bg=PANEL)
            k.pack(fill="x", pady=(4, 0))
            tk.Label(k, text=label, bg=PANEL, fg=MUTED, font=(FONT, 10), width=22, anchor="w").pack(side="left")
            ttk.Entry(k, textvariable=var, width=40, show="\u2022").pack(side="left")
            Pill(k, "Get one", command=lambda u=page: webbrowser.open(u)).pack(side="left", padx=4)

        def keys_changed(*_):
            self._apply_keys()
            self._save_state()
        for var in (self.civitai_key, self.hf_token):
            var.trace_add("write", keys_changed)
        f = tk.Frame(w, bg=PANEL)
        f.pack(fill="x", padx=16, pady=(8, 0))
        tk.Label(f, text="Phone", bg=PANEL, fg=TEXT, font=(FONT, 10, "bold")).pack(anchor="w")
        phone_box = tk.Frame(f, bg=PANEL)

        def phone_toggled():
            if self.phone_on.get():
                self.phone_start()
            else:
                self.phone_stop()
            self._save_state()
            show_phone()

        def show_phone():
            for x in phone_box.winfo_children():
                x.destroy()
            if not (self.phone_on.get() and self.remote):
                phone_box.pack_forget()
                return
            phone_box.pack(fill="x", pady=(4, 0))
            link = self.remote.link()
            try:
                rows = comfy_qr.make(link)
            except Exception:
                rows = []
            if rows:
                cell, quiet = 4, 4
                side = (len(rows) + 2 * quiet) * cell
                c = tk.Canvas(phone_box, width=side, height=side, bg="#ffffff", highlightthickness=0)
                for y, row in enumerate(rows):
                    for x, dark in enumerate(row):
                        if dark:
                            x0, y0 = (x + quiet) * cell, (y + quiet) * cell
                            c.create_rectangle(x0, y0, x0 + cell, y0 + cell, fill="#000000", outline="")
                c.pack(side="left", padx=(0, 12))
            side_box = tk.Frame(phone_box, bg=PANEL)
            side_box.pack(side="left", fill="x", expand=True)
            tk.Label(side_box, text="Scan this with your phone's camera (the phone must be on the same Wi-Fi), or "
                     "open this address on it:", bg=PANEL, fg=MUTED, font=(FONT, 9), wraplength=380,
                     justify="left").pack(anchor="w")
            copyable_text(side_box, link, TEXT, (FONT, 9), PANEL).pack(fill="x", pady=(2, 4))
            tk.Label(side_box, text="Anyone with this address can use Conjure, so keep it to yourself. New address "
                     "unpairs every phone that has it. Windows may ask once whether to let Python use the network: "
                     "allow it on private networks. Away from home this works over Tailscale, not the open internet.",
                     bg=PANEL, fg=FAINT, font=(FONT, 8), wraplength=380, justify="left").pack(anchor="w")
            Pill(side_box, "New address", command=lambda: (self.phone_new_key(), show_phone())).pack(anchor="w", pady=(4, 0))
            warn = tk.Label(side_box, text="", bg=PANEL, fg=WARN, font=(FONT, 9), wraplength=380, justify="left")
            warn.pack(anchor="w", pady=(6, 0))

            def check_network():                  # asking Windows takes a moment: not on the window's thread
                import comfy_remote
                name = comfy_remote.public_network()
                if name:
                    self.ui.put(lambda: warn.winfo_exists() and warn.configure(text=(
                        "Windows has %s set to a Public network, so its firewall blocks the phone. If it is your home "
                        "Wi-Fi: Windows Settings > Network & Internet > Wi-Fi > %s > Network profile: Private." % (
                            name, name))))
            threading.Thread(target=check_network, daemon=True).start()
        ttk.Checkbutton(f, text="Let me use Conjure from my phone (a web page on this Wi-Fi; nothing is sent anywhere "
                        "else)", variable=self.phone_on, command=phone_toggled).pack(anchor="w")
        show_phone()
        f = tk.Frame(w, bg=PANEL)
        f.pack(fill="x", padx=16, pady=(8, 0))
        tk.Label(f, text="Updates (you have Conjure %s)" % comfy_update.current_version(), bg=PANEL, fg=TEXT,
                 font=(FONT, 10, "bold")).pack(anchor="w")
        ttk.Checkbutton(f, text="Check for a new version when Conjure opens (once a day; nothing is downloaded unless "
                        "you agree)", variable=self.check_updates, command=self._save_state).pack(anchor="w")
        u = tk.Frame(f, bg=PANEL)
        u.pack(fill="x", pady=(4, 0))
        Pill(u, "Check now", command=lambda: self.update_check(manual=True)).pack(side="left")
        back = comfy_update.backup_info()
        if back and back.get("done"):
            Pill(u, "Go back to %s" % back.get("from"), command=self.revert_update).pack(side="left", padx=6)
            tk.Label(u, text="  undoes the update to %s" % back.get("to"), bg=PANEL, fg=FAINT, font=(FONT, 9)).pack(side="left")
        f = tk.Frame(w, bg=PANEL)
        f.pack(fill="x", padx=16, pady=(8, 16))
        Pill(f, "Check setup", command=self.check_setup).pack(side="left")
        tk.Label(f, text="  tests that ComfyUI and the LM Studio models can be found (makes nothing)", bg=PANEL, fg=FAINT,
                 font=(FONT, 9)).pack(side="left")
        Pill(f, "Done", command=w.destroy, selected=True).pack(side="right")
        Pill(f, "Run setup again", command=self.run_setup).pack(side="right", padx=8)

    # ---------------------------------------------------------------- updates of Conjure itself
    def auto_update_check(self):
        if self.check_updates.get() and time.time() - float(self.state.get("update_checked", 0)) > 20 * 3600:
            self.update_check(manual=False)

    def update_check(self, manual=False):
        """Ask GitHub which release is the latest (only reads). A newer one is shown as a card; nothing is downloaded."""
        def work():
            try:
                info = comfy_update.check()
            except Exception as e:
                err = str(e)
                if manual:
                    self.ui.put(lambda: messagebox.showerror("Conjure", "Could not check for updates: %s" % err))
                return
            self.ui.put(lambda: self._update_known(info, manual))
        threading.Thread(target=work, daemon=True).start()

    def _update_known(self, info, manual):
        self.state["update_checked"] = time.time()
        self._save_state()
        if not info["newer"] or (not manual and self.state.get("skip_version") == info["version"]):
            if manual:
                messagebox.showinfo("Conjure", "You have the latest version (%s)." % comfy_update.current_version())
            return
        if self.update_card:
            self.update_card.destroy()
        self.update_card = UpdateCard(self, info)
        self.update_card.pack(side="bottom", fill="x", padx=18, pady=(0, 10), before=self.status)
        if self.settings_win and self.settings_win.winfo_exists() and manual:
            self.settings_win.destroy()

    def revert_update(self):
        back = comfy_update.backup_info()
        if not back:
            return
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo("Conjure", "A run is going. Go back once it has ended.")
            return
        if not messagebox.askyesno("Conjure", "Go back from Conjure %s to %s? The files the update changed are put back "
                                   "as they were, and the ones it added are removed. Your settings, runs and learned "
                                   "data are not touched." % (back.get("to"), back.get("from"))):
            return
        try:
            comfy_update.revert(log=lambda t: self.log_line("[update] %s\n" % t))
        except Exception as e:
            messagebox.showerror("Conjure", "Could not go back: %s" % e)
            return
        self.state["skip_version"] = back.get("to")        # not offered again until a newer one comes out
        self._save_state()
        if self.settings_win and self.settings_win.winfo_exists():
            self.settings_win.destroy()
        if messagebox.askyesno("Conjure", "Conjure %s is back. Restart Conjure now to use it?" % back.get("from")):
            self.restart()

    def restart(self):
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo("Conjure", "A run is going. Restart once it has ended.")
            return
        self._save_state()
        try:
            subprocess.Popen([sys.executable, os.path.join(HERE, "comfy_judge_gui.py")], cwd=HERE,
                             creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) if os.name == "nt" else 0)
        except OSError as e:
            messagebox.showerror("Conjure", "Could not start Conjure again: %s - open it yourself." % e)
            return
        self.root.destroy()

    def run_setup(self):
        """Open the setup window (find or install ComfyUI and LM Studio, pick the models)."""
        wiz = os.path.join(HERE, "setup_wizard.py")
        if os.path.isfile(wiz):
            subprocess.Popen([sys.executable, wiz], cwd=HERE)

    def pick_settings(self):
        p = filedialog.askopenfilename(initialdir=HERE, filetypes=[("Settings", "*.py")])
        if p:
            self.settings_path.set(p)
            self.state.pop("numbers", None)
            self._apply_settings_defaults()

    def pick_workflow(self):
        p = filedialog.askopenfilename(initialdir=HERE, filetypes=[("ComfyUI API workflow", "*.json")])
        if p:
            self.workflow_path.set(p)

    def open_log(self):
        if self.log_win and self.log_win.winfo_exists():
            self.log_win.lift()
            return
        w = self.log_win = tk.Toplevel(self.root, bg=PANEL)
        w.title("Activity")
        w.geometry("980x640")
        tools = tk.Frame(w, bg=PANEL)
        tools.pack(fill="x", padx=10, pady=8)
        ttk.Checkbutton(tools, text="Show builder steps and memory checks", variable=self.details,
                        command=self._redraw_log).pack(side="left")
        Pill(tools, "Copy all", command=self.copy_log).pack(side="right")
        Pill(tools, "Open run folder", command=lambda: open_path(self.run_dir)).pack(side="right", padx=4)
        self.log = tk.Text(w, wrap="word", font=("Consolas", 9), bg=BG, fg=TEXT, relief="flat", highlightthickness=0,
                           insertbackground=TEXT)
        sb = ttk.Scrollbar(w, orient="vertical", command=self.log.yview, style="Dark.Vertical.TScrollbar")
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True, padx=(10, 0), pady=(0, 10))
        for tag, col in (("round", "#7cb7ff"), ("score", GOOD), ("warn", WARN), ("err", BAD), ("dim", FAINT)):
            self.log.tag_configure(tag, foreground=col)
        # the models in use: bold on its own background, so it stands out when scrolling
        self.log.tag_configure("models", foreground="#ffd27a", background="#2a2416", font=("Consolas", 9, "bold"))
        self._redraw_log()

    def _redraw_log(self):
        if not (self.log_win and self.log_win.winfo_exists()):
            return
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self._in_header = False
        for line in self.all_lines:
            self._log_insert(line)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _log_insert(self, line):
        tag, self._in_header = log_tag(line, getattr(self, "_in_header", False), self.details.get())
        if tag is not None:
            self.log.insert("end", line, tag)

    def log_line(self, line):
        self.all_lines.append(line)
        if self.log_win and self.log_win.winfo_exists():
            at_end = self.log.yview()[1] > 0.98
            self.log.configure(state="normal")
            self._log_insert(line)
            self.log.configure(state="disabled")
            if at_end:
                self.log.see("end")

    def log_view(self, start=0, details=False):
        """The Activity log for the phone page: the shown lines from line start on, with their colour tags, and where
        the next call starts. A new run starts a new log: a start past its end begins again from the top."""
        lines = self.all_lines
        if start > len(lines):
            start = 0
        header, out = False, []
        for i, line in enumerate(lines):
            tag, header = log_tag(line, header, details)
            if i >= start and tag is not None:
                out.append([line, tag])
        return {"lines": out, "next": len(lines), "from": start}

    def copy_log(self):
        self.root.clipboard_clear()
        self.root.clipboard_append("".join(self.all_lines))

    def _load_state(self):
        try:
            with open(STATE_FILE, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return {}

    # ---------------------------------------------------------------- the phone page
    def phone_start(self):
        """Serve the phone page (comfy_remote.py) while the window is open."""
        if self.remote:
            return
        import comfy_remote
        key = self.state.get("phone_key") or comfy_remote.new_key()
        self.state["phone_key"] = key
        port = int(self.state.get("phone_port", 8765) or 8765)
        r = comfy_remote.Remote(self, port, key)
        try:
            r.start()
        except OSError as e:
            self.phone_on.set(False)
            messagebox.showerror("Phone", "Could not start the phone page on port %d: %s\n(Another program may be "
                                 "using it: set \"phone_port\" in gui_state.json to another number.)" % (port, e))
            return
        self.remote = r
        self._save_state()
        self.log_line("[window] phone page on http://%s:%d/\n" % (comfy_remote.lan_address(), port))

    def phone_stop(self):
        if self.remote:
            self.remote.stop()
            self.remote = None

    def phone_new_key(self):
        import comfy_remote
        self.state["phone_key"] = comfy_remote.new_key()
        self._save_state()
        if self.remote:
            self.remote.key = self.state["phone_key"]

    def _apply_keys(self):
        """The download keys from Settings, for the downloads in this window and the runs it starts (a key set
        outside Conjure, as an environment variable, is used when the box is empty)."""
        for var, names in ((self.civitai_key, ("CIVITAI_TOKEN",)), (self.hf_token, ("HF_TOKEN",))):
            v = var.get().strip()
            if v:
                for n in names:
                    os.environ[n] = v
            elif names[0] in self._keys_set:
                for n in names:
                    os.environ.pop(n, None)            # emptied in Settings: take back the one Conjure set
            (self._keys_set.add if v else self._keys_set.discard)(names[0])

    def _save_state(self):
        self.state.update(prompt=self.prompt_text(), media=self.media_seg.value.lower(), length=self.len_seg.value,
                          shape=self.shape_seg.value, art_style=self.look() or "Any", style=self.style_var.get(), settings=self.settings_path.get(),
                          workflow=self.workflow_path.get(), geometry=self.root.geometry(),
                          check_updates=bool(self.check_updates.get()), phone_on=bool(self.phone_on.get()),
                          civitai_key=self.civitai_key.get().strip(), hf_token=self.hf_token.get().strip(),
                          numbers={"rounds": self.rounds.get(), "per_image": self.per_image.get(),
                                   "per_video": self.per_video.get(), "threshold": self.threshold.get()})
        try:
            with open(STATE_FILE, "w", encoding="utf-8") as fh:
                json.dump(self.state, fh, indent=1)
        except OSError:
            pass

    # ---------------------------------------------------------------- running
    def _command(self, check=False):
        cmd = [python_exe(), "-u", SCRIPT, "--settings", self.settings_path.get()]
        if check:
            return cmd + ["--check"]
        if self.resume_dir:              # the same options the run was started with, carried on in its folder
            argv = []
            try:
                with open(os.path.join(self.resume_dir, "results.json"), encoding="utf-8") as fh:
                    argv = list(json.load(fh).get("argv") or [])
            except Exception:
                pass
            if argv:
                keep, skip = [], False
                for x in argv:
                    if skip:
                        skip = False
                        continue
                    if x in ("--settings", "--resume", "--plan"):
                        skip = True
                        continue
                    if x == "--build-only":
                        continue
                    keep.append(x)
                return cmd + keep + ["--resume", self.resume_dir]
        video = self.media_seg.value == "Video"
        cmd += ["--prompt", self.prompt_text(), "--video" if video else "--image"]
        if self.style_var.get() != "auto": cmd += ["--style", self.style_var.get()]
        if self.workflow_path.get().strip(): cmd += ["--workflow", self.workflow_path.get().strip()]
        if self.build_only.get(): cmd.append("--build-only")
        for key, var, conv in (("max_rounds", self.rounds, int), ("batch_size", self.per_image, int),
                               ("video_batch_size", self.per_video, int), ("pass_threshold", self.threshold, float)):
            try:
                cmd += ["--set", "%s=%r" % (key, conv(var.get()))]
            except ValueError:
                pass
        cmd += ["--set", "ask_download=%r" % bool(self.allow_dl.get())]
        if video and self.len_seg.value != "Auto":
            cmd += ["--set", "video_seconds=%s" % self.len_seg.value.rstrip("s")]
        if self.shape_seg.value != "Auto":
            cmd += ["--set", "aspect_ratio=%s" % self.shape_seg.value]
        if self.look():
            cmd += ["--set", "art_style=%r" % self.look()]
        if self.start_image:
            cmd += ["--start-image", self.start_image]
        if self.plan_file:
            cmd += ["--plan", self.plan_file]
        if self.resume_dir:
            cmd += ["--resume", self.resume_dir]
        return cmd

    def resume_run(self, run_dir):
        """Carry on with an ended run from the round after its last one (same request, picture and settings)."""
        if self.proc and self.proc.poll() is None:
            self.pending_resume = run_dir
            self.set_stage("The run you corrected will carry on once this run ends")
            return
        try:
            with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as fh:
                r = json.load(fh)
        except Exception as e:
            messagebox.showerror("Conjure", "Could not read that run's results: %s" % e)
            return
        if r.get("prompt"):
            self.set_prompt(r["prompt"])
        start = r.get("start_image")
        self.set_start_image(start if start and os.path.isfile(start) else None)
        if r.get("media") in ("image", "video"):
            self.media_seg.choose("Video" if r["media"] == "video" else "Image")
        self.resume_dir = run_dir
        try:
            self.start()
        finally:
            self.resume_dir = None

    def _resume_after_correction(self, f, judge_score, score):
        """You scored a finished run's passing result below the pass mark, and nothing else in it passes: the run
        has not really passed, so it carries on from where it ended."""
        thr = self._thr()
        if not (isinstance(judge_score, (int, float)) and judge_score >= thr > score):
            return
        run_dir = os.path.dirname(os.path.abspath(f))
        try:
            with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as fh:
                r = json.load(fh)
        except Exception:
            return
        mine = {os.path.normcase(os.path.abspath(e["file"])): e["your_score"] for e in comfy_feedback.load()
                if e.get("file") and isinstance(e.get("your_score"), (int, float))}
        def eff(c):
            k = os.path.normcase(os.path.abspath(c.get("file") or ""))
            return mine.get(k, c.get("score"))
        if any(isinstance(eff(c), (int, float)) and eff(c) >= thr for c in r.get("candidates") or []):
            return                           # another result of that run still passes
        busy = self.proc and self.proc.poll() is None
        self.log_line("[window] you scored the run's passing result %.1f (pass mark %.1f): %s\n" % (
            score, thr, "it carries on once the current run ends" if busy else "carrying the run on from where it ended"))
        self.resume_run(run_dir)

    def run_plan(self, path, plan):
        """Start the next run with the plan an earlier run proposed (same request and picture)."""
        if plan.get("request"):
            self.set_prompt(plan["request"])
        if plan.get("start_image") and os.path.isfile(plan["start_image"]):
            self.set_start_image(plan["start_image"])
        self.plan_file = path
        try:
            self.start()
        finally:
            self.plan_file = None

    def make_or_stop(self):
        if self.proc and self.proc.poll() is None:
            self.stop()
        else:
            self.start()

    def start(self, check=False):
        if self.proc and self.proc.poll() is None:
            return
        if not check and not self.prompt_text():
            self.prompt.focus_set()
            self.set_stage("Describe what you want to make first")
            return
        if not os.path.isfile(self.settings_path.get()):
            if not messagebox.askyesno("Conjure", "The settings file does not exist yet. Create it now? "
                                       "(It opens so you can fill in the first settings; then press Make again.)"):
                return
        self._save_state()
        self._reset()
        self.stop_file = os.path.join(tempfile.gettempdir(), "comfy_judge_stop_%d_%d" % (os.getpid(), int(time.time())))
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", JUDGE_STOP_FILE=self.stop_file,
                   CONJURE_WINDOW="1")                  # the window shows the notifications, not the engine
        try:
            self.proc = subprocess.Popen(self._command(check), cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=env, creationflags=NO_WINDOW | NEW_GROUP)
        except OSError as e:
            messagebox.showerror("Conjure", "Could not start the run: %s" % e)
            return
        self.started = time.time()
        self.set_stage("Checking the setup" if check else "Starting")
        self.make_btn.set(text="Stop", selected=False)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self.show_view("create")

    def check_setup(self):
        self.open_log()
        self.start(check=True)

    def _reader(self, proc):
        buf = b""
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(1)
            if not chunk:
                break
            buf += chunk
            while True:
                m = re.search(rb"\r\n|\n|\r", buf)
                if not m:
                    break
                line, buf = buf[:m.start()], buf[m.end():]
                if m.group(0) == b"\r" and re.search(rb"\d+%\|", line):
                    continue                          # progress bars redraw with \r: keep only finished lines
                self.q.put(line.decode("utf-8", "replace") + "\n")
        if buf:
            self.q.put(buf.decode("utf-8", "replace") + "\n")
        proc.wait()
        self.q.put(None)

    def stop(self, confirm=True):
        if not (self.proc and self.proc.poll() is None) or self.stopping_since:
            return
        if confirm and not messagebox.askyesno("Stop", "Stop this run? ComfyUI and the judge model are shut down; what "
                                               "was made so far is kept."):
            return
        self.set_stage("Stopping (shutting ComfyUI and LM Studio down)...")
        self.stopping_since = time.time()
        self.make_btn.set(text="Stopping", enabled=False)
        self._request_stop()

    def _request_stop(self):
        """Ask the run to end through its own clean-up (it watches for this file); _tick forces it after 90 s."""
        try:
            with open(self.stop_file, "w") as fh:
                fh.write("stop")
        except (OSError, TypeError):
            self._force_stop()

    def _force_stop(self):
        """The run did not end on its own: end its whole process tree (ComfyUI started by it included)."""
        if self.proc and self.proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True, creationflags=NO_WINDOW)
            lms = list(self.cfg.get("lms_bin") or ["lms"])
            try:
                subprocess.run(lms + ["unload", "--all"], capture_output=True, timeout=60, creationflags=NO_WINDOW)
            except Exception:
                pass
            self.log_line("[window] the run did not stop by itself, so it was ended.\n")

    def _reset(self):
        self.items, self.by_key, self.round_prompts = [], {}, {}
        self.round, self.max_rounds, self.run_dir = 0, 1, None
        self.collecting_prompt = None
        self.asked = set()
        self.best_file = None
        self.selected = None
        self.best_lbl.configure(text="")
        self.progress["value"] = self.empty_bar["value"] = self.round_bar["value"] = 0
        self.round_lbl.configure(text="Round")
        self.making, self.step_text = None, ""
        self.all_lines = []
        if self.download_card:
            self.download_card.destroy()
            self.download_card = None
        if self.plan_card:
            self.plan_card.destroy()
            self.plan_card = None
        self._redraw_log()

    def set_stage(self, text, detail=""):
        self.stage = text
        self.stage_lbl.configure(text=text)
        self._detail(detail)

    def _detail(self, text):
        """The smaller step text beside the stage (e.g. "sampling step 12 of 25")."""
        self.step_text = text
        self.step_lbl.configure(text=text)
        if self.empty_bar.winfo_ismapped():
            self.empty.configure(text=self._status_text())

    def _status_text(self):
        detail = getattr(self, "step_text", "")
        return (self.stage or "Working on it...") + ("\n" + detail if detail else "") + \
            "\n\nResults appear here as soon as they are made."

    def _noun(self):
        return "clip" if self.media_seg.value == "Video" else "picture"

    def _live(self, t):
        """A live status line from the run: which output is being made or judged, and the sampler's step."""
        rnd = "Round %d of %d" % (max(self.round, 1), self.max_rounds) if self.round else "Round 1"
        m = re.match(r"making (\d+) of (\d+)", t)
        if m:
            self.making = (int(m.group(1)), int(m.group(2)))
            self.set_stage("%s: making %s %d of %d" % (rnd, self._noun(), self.making[0], self.making[1]), "starting...")
            self._progress(0.05 + 0.45 * (self.making[0] - 1) / self.making[1])
            return
        m = re.match(r"step (\d+)/(\d+)", t)
        if m and getattr(self, "making", None):
            done, total = int(m.group(1)), max(1, int(m.group(2)))
            self._detail("sampling step %d of %d" % (done, total))
            k, n = self.making
            self._progress(0.05 + 0.45 * (k - 1 + done / total) / n)
            return
        m = re.match(r"judging (\d+) of (\d+)", t)
        if m:
            self.making = None
            k, n = int(m.group(1)), int(m.group(2))
            self.set_stage("%s: the judge is looking at %s %d of %d" % (rnd, self._noun(), k, n))
            self._progress(0.5 + 0.45 * (k - 1) / n)

    # ---------------------------------------------------------------- output handling
    def _pump(self):
        try:
            while True:
                self.ui.get_nowait()()
        except queue.Empty:
            pass
        changed = False
        try:
            for _ in range(400):
                item = self.q.get_nowait()
                if item is None:
                    self._finished()
                    changed = True
                    break
                changed = self.handle(item) or changed
        except queue.Empty:
            pass
        if changed and self.view == "create":
            self.render()
        self.root.after(100, self._pump)

    def _tick(self):
        if self.started and self.proc and self.proc.poll() is None:
            s = int(time.time() - self.started)
            self.time_lbl.configure(text="%d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60))
            if self.stopping_since and time.time() - self.stopping_since > 90:
                self.stopping_since = None
                self._force_stop()
        if (self.download_card and self.run_dir and getattr(self.download_card, "req", {}).get("suggestion")
                and not os.path.exists(os.path.join(self.run_dir, "download_request.json"))):
            self.download_card.destroy()          # the run stopped waiting for an answer about a suggested model
            self.download_card = None
        if self.run_dir and not self.download_card:
            req = os.path.join(self.run_dir, "download_request.json")
            resp = os.path.join(self.run_dir, "download_response.json")
            try:
                stamp = os.path.getmtime(req)
            except OSError:
                stamp = None
            if stamp and stamp not in self.asked and not os.path.exists(resp) and self.proc and self.proc.poll() is None:
                self.asked.add(stamp)
                try:
                    with open(req, encoding="utf-8") as fh:
                        q = json.load(fh)
                    self.download_card = (NodePackCard if q.get("node_pack") else DownloadCard)(self, self.run_dir, q)
                    if q.get("node_pack"):
                        self.notify("Conjure: a node pack that may help", "%s - see the window to install it or skip it."
                                    % (q.get("name") or q.get("id")))
                    elif q.get("suggestion"):
                        self.notify("Conjure: a model that may help", "%s (about %s MB). Download it or skip it - the run "
                                    "waits up to 15 minutes." % (q.get("filename") or "a model", q.get("size_mb") or "?"))
                    else:
                        self.notify("Conjure needs a model", "%s is not installed. Download it, or say what to do instead "
                                    "- the run is waiting." % (q.get("filename") or q.get("file_kind") or "A model file"))
                    self.download_card.pack(side="bottom", fill="x", padx=18, pady=(0, 10), before=self.status)
                    self.root.deiconify()
                    self.root.lift()
                    self.root.bell()
                except Exception as e:
                    self.log_line("[window] could not read the download question: %s\n" % e)
        self.root.after(1000, self._tick)

    def handle(self, line):
        """Read one line of the run's output. Returns True when the results changed (the gallery is redrawn)."""
        if line.startswith("@progress "):            # live status only: not shown in Activity
            self._live(line[len("@progress "):].strip())
            return False
        self.log_line(line)
        s = line.rstrip("\n")
        m = re.match(r"\s*\[agent\] (\d+) (\w+)", s)
        if m and not self.items:
            self._detail("builder step %d: %s" % (int(m.group(1)), m.group(2).replace("_", " ")))
        if self.collecting_prompt is not None:      # the round's prompt runs over several lines
            if s.startswith("  ") or s.startswith("==="):
                self.collecting_prompt = None
            else:
                self.round_prompts[self.collecting_prompt] += "\n" + s
                return False
        m = re.match(r"Log: (.+)[\\/]log\.txt", s)
        if m:
            self.run_dir = m.group(1).strip()
            return False
        m = re.match(r"Created (.+\.py)$", s)
        if m and os.path.isfile(m.group(1).strip()):     # a first run made the settings file: open it to be filled in
            self.set_stage("A settings file was created: fill in its first settings, save it, then press Make again")
            edit_text_file(m.group(1).strip())
            return False
        if s.startswith("Run started"):
            self.building = False
            self.set_stage("Starting")
        elif s.startswith("Preflight"):
            self.set_stage("Checking the setup")
        elif "starting ComfyUI" in s:
            self.set_stage("Starting ComfyUI")
        elif "ComfyUI up" in s:
            self.set_stage("ComfyUI is running")
        elif "Building a workflow" in s:
            self.set_stage("Building a workflow from your installed models")
            self.building = True
        elif "Repairing a workflow" in s:
            self.set_stage("The builder is changing the workflow")
            self.building = True
        elif re.match(r"\s*built: ", s):
            self.set_stage("Workflow built: " + s.split("built:", 1)[1].strip())
            self.building = False
        elif "WAITING for an answer" in s:
            self.set_stage("Waiting for your answer about a model download")
        elif s.startswith("Stop requested"):
            self.set_stage("Stopping (shutting ComfyUI and LM Studio down)...")
        m = re.match(r"=== ROUND (\d+)/(\d+) \| prompt: (.*)", s)
        if m:
            self.round, self.max_rounds = int(m.group(1)), int(m.group(2))
            self.round_prompts[self.round] = m.group(3)
            self.collecting_prompt = self.round
            self.building = False
            self.set_stage("Round %d of %d: generating" % (self.round, self.max_rounds))
            self._progress(0.05)
            return False
        m = re.match(r"\s*cand (\d+): seed=\S+ -> (\S+)", s)
        if m:
            it = self._item(self.round, int(m.group(1)))
            it["file"] = os.path.join(self.run_dir or "", m.group(2))
            it["notes"] = "made - waiting for the judge"
            self._progress(0.05 + 0.45 * (it["cand"] + 1) / max(1, self._per_round()))
            return True
        m = re.match(r"\s*cand (\d+) failed: (.*)", s)
        if m:
            it = self._item(self.round, int(m.group(1)))
            it["score"], it["notes"] = "failed", m.group(2)[:400]
            return True
        if "Judge model loaded" in s and self.round and not getattr(self, "building", False):
            # the builder loads the same LM Studio model: while it builds, the judge is not looking at anything
            self.set_stage("Round %d of %d: the judge is looking at the results" % (self.round, self.max_rounds))
        m = re.match(r"\s*judge cand (\d+): score=([\d.]+|None) missing=(\[.*?\]) wrong=(.*)", s)
        if m:
            it = self._item(self.round, int(m.group(1)))
            notes = []
            for part in (m.group(3), m.group(4)):
                try:
                    import ast
                    notes += [str(x) for x in ast.literal_eval(part)]
                except Exception:
                    if part.strip("[] "): notes.append(part.strip("[] "))
            try:
                it["score"] = float(m.group(2))
            except ValueError:
                it["score"] = "?"
            it["notes"] = "; ".join(notes) or "No problems found."
            self._progress(0.5 + 0.45 * (it["cand"] + 1) / max(1, self._per_round()))
            self._mark_best()
            return True
        m = re.match(r"\s*match=([\d.]+) quality=([\d.]+)(?: \((\d+) defect\(s\): ([^)]*)\))?", s)
        if m and self.items:
            # the score is the lower of how well it matches the request and how free of flaws it is: say which
            last = [i for i in self.items if i["round"] == self.round and isinstance(i.get("score"), float)]
            if last:
                it = last[-1]
                match, quality = float(m.group(1)), float(m.group(2))
                if m.group(3):
                    flaws = "%s flaw(s) found (%s): picture quality %.1f" % (m.group(3), m.group(4), quality)
                    it["notes"] = flaws if it.get("notes") == "No problems found." else "%s; %s" % (it.get("notes"), flaws)
                    if match > quality:
                        it["notes"] += " - it matches the request (%.1f), so the flaws set the score" % match
            return True
        m = re.match(r"\s*visual=([\d.]+) audio=([\d.]+)", s)
        if m and self.items:
            last = [i for i in self.items if i["round"] == self.round and isinstance(i.get("score"), float)]
            if last:
                last[-1]["notes"] = (last[-1].get("notes") or "") + "  (matches the request: picture %s, sound %s)" % (
                    m.group(1), m.group(2))
        m = re.match(r"\s*looked again at cand (\d+): (.+?) -> ([\d.]+)", s)
        if m:
            it = self._item(self.round, int(m.group(1)))
            if isinstance(it.get("score"), float) and float(m.group(3)) != it["score"]:
                # the first look's flaws no longer hold: the final verdict is in results.json (Why this score)
                it["notes"] = "Looked at again (%s): score now %s - see Why this score for the final verdict" % (
                    m.group(2), m.group(3))
            it["score"] = float(m.group(3))
            self._mark_best()
            return True
        m = re.match(r"\s*why: (.+)", s)
        if m and self.items:
            last = [i for i in self.items if i["round"] == self.round and isinstance(i.get("score"), float)]
            if last:
                last[-1]["reason"] = m.group(1).strip()
                if self.selected is last[-1]:
                    self._fill_detail()
        if re.match(r"\s*scores are stuck", s):
            self.set_stage("Scores stopped improving: trying a different approach")
        m = re.match(r"\s*change (\S+): (.*)", s)
        if m:
            self.set_stage("Round %d done: the judge changed %s" % (self.round, m.group(1)))
        if s.startswith("=== SUMMARY"):
            self.set_stage("Finishing")
        m = re.match(r"Best file\s*: (.+)", s)
        if m:
            f = m.group(1).strip()
            self.best_file = f if os.path.isabs(f) else os.path.join(HERE, f)
        m = re.match(r"Score\s*: ([\d.]+) / 10 \((.*)\)", s)
        if m:
            self.best_lbl.configure(text="Best %s/10 - %s" % (m.group(1), m.group(2).replace("did NOT reach threshold", "below the pass score")),
                                    fg=GOOD if "PASSED" in m.group(2) else WARN)
        return False

    def _item(self, rnd, cand):
        key = (rnd, cand)
        if key not in self.by_key:
            it = {"round": rnd, "cand": cand, "file": None, "score": None, "notes": ""}
            self.by_key[key] = it
            self.items.append(it)
        return self.by_key[key]

    def _per_round(self):
        try:
            return int(self.per_video.get() if self.media_seg.value == "Video" else self.per_image.get())
        except ValueError:
            return 2

    def _progress(self, frac):
        """frac: how much of the current round is done (making its results, then judging them)."""
        done = (max(self.round, 1) - 1 + min(frac, 1.0)) / max(1, self.max_rounds)
        self.progress["value"] = self.empty_bar["value"] = 1000 * min(done, 1.0)
        self.round_bar["value"] = 1000 * min(max(frac, 0.0), 1.0)
        if self.round:
            self.round_lbl.configure(text="Round %d" % self.round)

    def _mark_best(self):
        scored = [i for i in self.items if isinstance(i.get("score"), float)]
        for i in self.items:
            i["best"] = False
        if scored:
            def eff(i):          # your Disagree score counts instead of the judge's
                mine = comfy_feedback.for_file(i.get("file"))
                return float(mine["your_score"]) if mine and isinstance(mine.get("your_score"), (int, float)) else i["score"]
            best = max(scored, key=eff)
            best["best"] = True
            self.best_lbl.configure(text="Best so far %.1f/10" % eff(best), fg=GOOD if eff(best) >= self._thr() else TEXT)
            self.selected = best

    def notify(self, title, text):
        """A Windows notification (Settings: "notify": False turns them off)."""
        if self.cfg.get("notify", True):
            comfy_notify.notify(title, text)

    def _finished(self):
        code = self.proc.returncode if self.proc else None
        try:
            if self.stop_file: os.remove(self.stop_file)
        except OSError:
            pass
        self.make_btn.set(text="Make", selected=True, enabled=True)
        self.stopping_since = None
        if code == 0:
            self.progress["value"] = self.empty_bar["value"] = self.round_bar["value"] = 1000
        if self.stage.startswith("Stopping") or code == 130:
            self.set_stage("Stopped. What was made so far is kept.")
        elif code == 0:
            self.set_stage("Finished")
        elif code is not None and code != 0:
            self.set_stage("Ended with a problem - see Activity")
        if self.download_card:
            self.download_card.destroy()
            self.download_card = None
        plan_path = os.path.join(self.run_dir, "next_plan.json") if self.run_dir else ""
        if code == 0 and plan_path and os.path.isfile(plan_path) and not self.plan_card:
            try:
                with open(plan_path, encoding="utf-8") as fh:
                    self.plan_card = PlanCard(self, plan_path, json.load(fh))
                self.plan_card.pack(side="bottom", fill="x", padx=18, pady=(0, 10), before=self.status)
                self.set_stage("Finished below the pass score - see the plan for the next run")
                self.notify("Conjure: run finished below the pass score",
                            "Best %s/10. It proposes a plan for the next run - press Run this plan to try it."
                            % self.plan_card.plan.get("best_score", "?"))
            except Exception as e:
                self.log_line("[window] could not read the next plan: %s\n" % e)
        if code == 0 and not self.plan_card:
            self.notify("Conjure: finished", "Your results are ready to look at.")
        elif code not in (0, 130, None) and not self.stage.startswith("Stop"):
            self.notify("Conjure: the run ended with a problem", "See Activity in the window for what went wrong.")
        self.refresh_history()
        if self.best_file:
            for it in self.items:
                if it.get("file") and os.path.normcase(os.path.abspath(it["file"])) == os.path.normcase(os.path.abspath(self.best_file)):
                    self.selected = it
        try:
            self.root.bell()
        except tk.TclError:
            pass
        if self.pending_resume:
            run_dir, self.pending_resume = self.pending_resume, None
            self.root.after(1500, lambda: self.resume_run(run_dir))

    # ---------------------------------------------------------------- library (earlier runs)
    def refresh_history(self):
        out = []
        if os.path.isdir(RUNS):
            for name in sorted(os.listdir(RUNS), reverse=True):
                d = os.path.join(RUNS, name)
                res = os.path.join(d, "results.json")
                if not (name.startswith("run_") and os.path.isfile(res)):
                    continue
                try:
                    with open(res, encoding="utf-8") as fh:
                        r = json.load(fh)
                except Exception:
                    continue
                try:
                    out.extend(self._history_entries(name, d, r, self._thr()))
                except Exception:
                    continue                      # one damaged results file never keeps the window from opening
        self.history = out
        if self.view == "library":
            self.render()

    @staticmethod
    def _history_entries(name, d, r, thr):
        """A run's results for the Library: every one that passed (your score, where you gave one, else the judge's),
        best first; a run where none passed shows its best."""
        def mark(c):
            s = c.get("user_score", c.get("score"))
            return float(s) if isinstance(s, (int, float)) else None
        best = r.get("best") or {}
        name_of = lambda c: os.path.basename(str(c.get("file") or "")).lower()
        passed = [c for c in r.get("candidates") or [] if isinstance(c, dict) and c.get("file")
                  and mark(c) is not None and mark(c) >= thr]
        passed.sort(key=lambda c: (name_of(c) != name_of(best), -mark(c)))
        return [App._history_entry(name, d, r, c) for c in (passed or [best])]

    @staticmethod
    def _history_entry(name, d, r, best=None):
        best = best if best is not None else (r.get("best") or {})
        f = best.get("file") or ""
        path = os.path.join(d, os.path.basename(f)) if f else None
        m = re.match(r"run_(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)", name)
        when = "%s-%s-%s %s:%s" % m.groups() if m else name
        req = (r.get("prompt") or "").strip()
        score = best.get("score")
        listed = lambda x: x if isinstance(x, list) else [x] if x else []
        e = {"title": (req[:30] + "...") if len(req) > 30 else req, "when": when, "request": req,
                    "used": best.get("prompt") or "", "file": path, "dir": d,
                    "score": float(score) if isinstance(score, (int, float)) else None,
                    "notes": "; ".join(str(x) for x in listed(best.get("missing")) + listed(best.get("wrong"))) or "",
                    "media": "video" if path and path.lower().endswith(VIDEO_EXT) else "image",
                    "start_image": r.get("start_image")}
        if r.get("start_image"):
            e["notes"] = ("%s %s. " % ("Started from" if e["media"] == "video" else "Edited from",
                                       os.path.basename(r["start_image"]))) + e["notes"]
        return e

    # ---------------------------------------------------------------- closing
    def on_close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("Conjure", "A run is still going. Stop it and close the window?"):
                return
            self._request_stop()
            try:
                self.proc.wait(timeout=90)
            except Exception:
                self._force_stop()
        self._save_state()
        self.phone_stop()
        self.root.destroy()


def main():
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)      # sharp text on scaled screens (must come before the window)
    except Exception:
        pass
    try:
        # its own taskbar identity: without it Windows groups the window under pythonw.exe and shows Python's icon
        from ctypes import windll
        windll.shell32.SetCurrentProcessExplicitAppUserModelID("Conjure.App")
    except Exception:
        pass
    root = tk.Tk()
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        if os.name == "nt":
            root.iconbitmap(default=os.path.join(here, "conjure.ico"))     # title bar and taskbar, every Conjure window
        else:                                                              # Linux window managers want a PNG
            root._conjure_icon = tk.PhotoImage(file=os.path.join(here, "conjure.png"))
            root.iconphoto(True, root._conjure_icon)
    except Exception:
        pass
    if os.name == "nt":
        # only once Windows has made the window's frame (when it is first shown): building the window takes a few
        # seconds, so a timer set now would fire before the frame exists and the icons would go nowhere - Windows then
        # shrinks the 32 px icon for the taskbar, which blurs it
        ico = os.path.join(here, "conjure.ico")
        def on_map(e):
            if e.widget is root and not getattr(root, "_icons_done", False):
                root._icons_done = True
                root.after_idle(lambda: _exact_icons(root, ico))
                root.after(1500, lambda: _exact_icons(root, ico))
        root.bind("<Map>", on_map, add="+")
    tk_editing.install(root)
    App(root)
    root.mainloop()


def _exact_icons(root, ico):
    """Give Windows the icon drawn at exactly the sizes it shows (title bar, taskbar), so none is resized."""
    try:
        import ctypes
        u = ctypes.windll.user32
        u.LoadImageW.restype = ctypes.c_void_p
        u.LoadImageW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        u.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        u.GetParent.restype = ctypes.c_void_p
        hwnd = u.GetParent(root.winfo_id()) or root.winfo_id()
        small = u.GetSystemMetrics(49)                   # SM_CXSMICON: the title bar size (16 at 100% scaling)
        # the taskbar draws the big icon at 1.5x the small size (24 at 100%): a 32 px icon shrunk to 24 looks blurry,
        # so it gets the icon drawn at that size
        for which, n in ((0, small), (1, int(round(small * 1.5)))):
            h = u.LoadImageW(None, ico, 1, n, n, 0x10)  # IMAGE_ICON, LR_LOADFROMFILE
            if h:
                u.SendMessageW(hwnd, 0x80, which, h)     # WM_SETICON
                setattr(root, "_icon_%d" % which, h)     # keep it alive with the window
    except Exception:
        pass


if __name__ == "__main__":
    main()
