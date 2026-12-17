#!/usr/bin/env python3
"""
comfy_remote.py - use Conjure from your phone: a small web server inside the Conjure window (standard library, plus
Pillow for picture previews).

Off until you turn it on in Settings > Phone. It answers only devices on your own network (home Wi-Fi addresses, and
Tailscale's), and only those that opened the link with the key - the QR code in Settings - once; the phone then keeps
the key as a cookie. The phone sees and controls the same run as the window: the prompt, Image or Video, a starting
picture, Make and Stop, the progress, the results with their scores and the judge's reasons, and Disagree.
"""
import hmac, http.server, ipaddress, io, json, os, re, secrets, socket, socketserver, threading, time, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "phone.html")
UPLOADS = os.path.join(HERE, "phone_uploads")       # pictures sent from the phone (kept on this computer)
COOKIE = "conjure_key"
TAILSCALE = ipaddress.ip_network("100.64.0.0/10")
VIDEO_EXT = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".gif")
PICTURE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def new_key():
    return secrets.token_urlsafe(16)


def lan_address():
    """This computer's address on the local network (the one a phone on the same Wi-Fi reaches), or 127.0.0.1."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))              # no packet is sent: this only picks the network card
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def public_network():
    """Windows only: the name of the network this computer reaches the phone on, when Windows has it set to Public
    (its firewall then blocks the phone page, which Windows allows on private networks only); else ""."""
    if os.name != "nt":
        return ""
    import subprocess
    ip = lan_address()
    cmd = ("$i = (Get-NetIPAddress -IPAddress '%s' -ErrorAction SilentlyContinue).InterfaceIndex; "
           "if ($i) { Get-NetConnectionProfile -InterfaceIndex $i | ForEach-Object { $_.Name + '|' + $_.NetworkCategory } }"
           % ip.replace("'", ""))
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True,
                             text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except Exception:
        return ""
    for line in out.splitlines():
        name, _, cat = line.strip().rpartition("|")
        if cat == "Public":
            return name or "this network"
    return ""


def allowed_client(addr):
    """Only devices on this computer's own networks: private (home Wi-Fi), link-local, this computer, Tailscale."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    return ip.is_private or ip.is_loopback or ip.is_link_local or (ip.version == 4 and ip in TAILSCALE)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = False


class Remote:
    """The phone page's server. bridge is the window side (comfy_judge_gui.App): its methods run on the window's own
    thread through call()."""

    def __init__(self, app, port, key, host="0.0.0.0"):
        self.app, self.port, self.key, self.host = app, int(port), key, host
        self.httpd, self.thumbs = None, {}

    # --------------------------------------------------------------- running
    def start(self):
        handler = type("Handler", (Handler,), {"remote": self})
        self.httpd = Server((self.host, self.port), handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        if self.httpd:
            h, self.httpd = self.httpd, None
            threading.Thread(target=lambda: (h.shutdown(), h.server_close()), daemon=True).start()

    def link(self):
        return "http://%s:%d/?k=%s" % (lan_address(), self.port, self.key)

    def call(self, fn, *a, timeout=15):
        """Run fn on the window's thread (Tk is not thread-safe) and return its result."""
        done, box = threading.Event(), {}

        def run():
            try:
                box["v"] = fn(*a)
            except Exception as e:
                box["e"] = e
            done.set()
        self.app.ui.put(run)
        if not done.wait(timeout):
            raise TimeoutError("the Conjure window is busy (a dialog may be open on the computer)")
        if "e" in box:
            raise box["e"]
        return box.get("v")

    # --------------------------------------------------------------- previews
    def thumb(self, path, size=640):
        """A JPEG preview of a picture, made once per file version."""
        key = (path, os.path.getmtime(path), size)
        if key not in self.thumbs:
            from PIL import Image
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((size, size))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=82)
            if len(self.thumbs) > 300:
                self.thumbs.clear()
            self.thumbs[key] = buf.getvalue()
        return self.thumbs[key]


# ------------------------------------------------------------------- the window side, run on its thread
def snapshot(app):
    running = bool(app.proc and app.proc.poll() is None)
    items, source = list(app.items), "run"
    if not items and not running:
        items, source = list(app.history[:40]), "library"
    app._phone_items = items
    out = []
    for n, it in enumerate(items):
        f = it.get("file")
        mine = app_feedback(app, f)
        v = app.verdict_for(it) if f else None
        score = (v or {}).get("judge_score", it.get("score"))       # the judge's own score, not your correction
        out.append({"n": n, "title": it.get("title") or "Round %d  #%d" % (it.get("round", 0), it.get("cand", 0) + 1),
                    "when": it.get("when") or "",
                    "score": score if isinstance(score, (int, float)) else None,
                    "you": mine.get("your_score") if mine else None, "best": bool(it.get("best")),
                    "video": bool(f and f.lower().endswith(VIDEO_EXT)),
                    "ready": bool(f and os.path.isfile(f)),
                    "v": int(os.path.getmtime(f)) if f and os.path.isfile(f) else 0})
    pic = app.start_image
    return {"running": running, "stopping": bool(app.stopping_since), "stage": app.stage or "",
            "step": getattr(app, "step_text", "") or "", "elapsed": app.time_lbl.cget("text") if running else "",
            "progress": app.progress["value"] / 1000.0 if running else 0, "best": app.best_lbl.cget("text"),
            "pass": app._thr(), "source": source, "items": out,
            "prompt": app.prompt_text(), "media": app.media_seg.value, "length": app.len_seg.value,
            "shape": app.shape_seg.value, "picture": os.path.basename(pic) if pic else "",
            "look": app.look() or "Any", "looks": {"Image": app.looks("image"), "Video": app.looks("video")},
            "question": question(app)}


def _size(mb):
    return ("about %.1f GB" % (mb / 1024.0)) if mb >= 1024 else ("about %d MB" % mb) if mb else "not known"


def question(app):
    """The question the window is showing (a model download, a node pack, the plan for the next run), with the same
    buttons, or None. Answered with answer()."""
    c = app.download_card or app.plan_card
    if c is None:
        return None
    q = {"id": str(id(c)), "status": "", "error": getattr(c, "error", ""), "busy": bool(getattr(c, "dl", None)),
         "page": "", "text_box": "", "actions": []}
    try:
        if getattr(c, "dl", None) or c.bar_lbl.cget("text"):
            q["status"] = c.bar_lbl.cget("text")
    except Exception:
        pass
    if c is app.plan_card:
        p, d = c.plan, c.plan.get("download") or {}
        lines = [p.get("why_it_failed", "")] + ["- " + s for s in p.get("steps") or []]
        if p.get("use_model"): lines.append("Model: " + p["use_model"])
        if p.get("add_loras"): lines.append("LoRAs: " + ", ".join(p["add_loras"]))
        if p.get("prompt_idea"): lines.append("Prompt: " + p["prompt_idea"])
        need = bool(c.dest and not os.path.exists(c.dest))
        if d.get("file"):
            lines.append("Download first: %s (%s, %s)" % (d.get("name"), d.get("kind"), _size(d.get("size_mb") or 0)))
        q.update(kind="plan", title="Below the pass score (best %s/10) - a plan for the next run" % p.get("best_score", "?"),
                 name="", text="\n".join(l for l in lines if l), page=(d.get("url") or "") if need else "")
        acts = [("run", "Cancel download" if c.dl else "Download, then run this plan" if need and c.link else "Run this plan", True)]
        if need:
            acts += [("downloaded", "I downloaded it - run this plan", False),
                     ("run_without", "Run it without the download", False)]
        acts.append(("dismiss", "Dismiss", False))
    elif c.req.get("node_pack"):
        r = c.req
        lines = ["Why: " + r["why"] if r.get("why") else "", "What it is: " + r["about"] if r.get("about") else "",
                 "Size: " + (r.get("size") or "not known"),
                 "Adds nodes such as: " + ", ".join(r["nodes"][:8]) if r.get("nodes") else "",
                 "Downloads: %s   GitHub stars: %s" % (r.get("downloads", "?"), r.get("stars", "?")),
                 "Installing it adds code that runs inside ComfyUI, and ComfyUI restarts to load it. The run carries on "
                 "without it if you skip it."]
        q.update(kind="node_pack", title="A custom node pack that may help",
                 name="%s (version %s)" % (r.get("name") or r.get("id"), r.get("version") or "?"),
                 text="\n".join(l for l in lines if l), page=r.get("page") or "")
        acts = [("install", "Install", True), ("skip", "Skip", False)]
    else:
        r = c.req
        sugg = bool(r.get("suggestion"))
        lines = ["What it is: " + (r.get("about") or "not known"), "Size: " + _size(r.get("size_mb") or 0),
                 "Why: " + r["why"] if r.get("why") else "", "Goes in: " + r["folder"] if r.get("folder") else "",
                 "The run carries on without it if you skip it (or do not answer within 15 minutes)." if sugg else "",
                 "Already installed of this kind: " + ", ".join(r["installed"]) if r.get("installed") else ""]
        q.update(kind="suggestion" if sugg else "missing",
                 title=(("A model that may help (%s)" % r["reason"] if r.get("reason") else "A model that may help")
                        if sugg else "A model needs to be downloaded"),
                 name=r.get("filename") or r.get("file_kind") or "a model file", text="\n".join(l for l in lines if l),
                 page=(r.get("page") or r.get("url") or "") if str(r.get("page") or r.get("url") or "").startswith("http") else "")
        acts = []
        if c.link:
            acts.append(("download", "Cancel download" if c.dl else "Download and use it" if sugg else "Download automatically", True))
        acts.append(("downloaded", "I downloaded it - continue", not c.link))
        if sugg:
            acts.append(("skip", "Skip", False))
        else:
            acts.append(("instead", "Don't download - do this instead", False))
            q["text_box"] = "What should it do instead?"
    q["actions"] = [{"a": a, "label": l, "main": m} for a, l, m in acts]
    return q


def answer(app, data):
    """A button of the window's current question, pressed on the phone."""
    c = app.download_card or app.plan_card
    if c is None or str(id(c)) != str(data.get("id")):
        raise ValueError("that question was already answered")
    a = data.get("a")
    if c is app.plan_card:
        if a == "run":
            c.quiet, c.error = True, ""
            c.run()
        elif a == "downloaded":
            c.downloaded_found()
        elif a == "run_without" and c.plan.get("download"):
            c._start(skip_download=True)
        elif a == "dismiss":
            c.dismiss()
        else:
            raise ValueError("not a choice here")
    elif c.req.get("node_pack"):
        if a not in ("install", "skip"):
            raise ValueError("not a choice here")
        c._answer({"decision": "install" if a == "install" else "deny"})
    else:
        if a == "download" and c.link:
            c.quiet, c.error = True, ""
            c.start_download()                       # a second press cancels, as in the window
        elif a == "downloaded":
            c.cont()
        elif a == "skip" and c.req.get("suggestion"):
            c._answer({"decision": "deny", "instructions": "skip"})
        elif a == "instead" and not c.req.get("suggestion"):
            c._answer({"decision": "deny", "instructions": str(data.get("text") or "").strip()
                       or "Do not use that model. Continue with what is installed."})
        else:
            raise ValueError("not a choice here")
    app.log_line("[phone] answered the question: %s\n" % a)
    return {"ok": True}


def app_feedback(app, f):
    import comfy_feedback
    return comfy_feedback.for_file(f) if f else None


def item(app, n):
    items = getattr(app, "_phone_items", [])
    if not 0 <= n < len(items):
        raise KeyError("no such result")
    return items[n]


def details(app, n):
    it = item(app, n)
    v = app.verdict_for(it) or {}
    mine = app_feedback(app, it.get("file"))
    score = v.get("judge_score", v.get("score", it.get("score")))      # the judge's, not your correction
    return {"n": n, "title": it.get("title") or "Round %d  #%d" % (it.get("round", 0), it.get("cand", 0) + 1),
            "explain": app.explain(it) or "", "judge": score if isinstance(score, (int, float)) else None,
            "you": mine.get("your_score") if mine else None, "why": mine.get("why", "") if mine else "",
            "parts": [str(c.get("item")) for c in (v.get("checklist") or []) if isinstance(c, dict) and c.get("item")][:8],
            "said": (mine.get("parts") or {}) if mine else {},
            "prompt": v.get("prompt") or it.get("used") or "", "request": it.get("request") or "",
            "can_disagree": bool(it.get("file") and isinstance(score, (int, float))),
            "picture": bool(it.get("file") and os.path.isfile(it["file"]) and it["file"].lower().endswith(PICTURE_EXT))}


def file_of(app, n):
    f = item(app, n).get("file")
    if not (f and os.path.isfile(f)):
        raise KeyError("not made yet")
    return f


def start(app, data):
    if app.proc and app.proc.poll() is None:
        raise ValueError("a run is already going")
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("describe what you want to make first")
    media = "Video" if data.get("media") == "Video" else "Image"
    if app.media_seg.value != media:
        app.media_seg.choose(media)
    for seg, key in ((app.len_seg, "length"), (app.shape_seg, "shape")):
        if data.get(key) in seg.pills:
            seg.choose(data[key])
    if data.get("look") in app.looks():
        app.set_look(data["look"])
    app.set_prompt(prompt)
    app.start()
    return {"ok": bool(app.proc and app.proc.poll() is None), "stage": app.stage}


def stop(app):
    app.stop(confirm=False)
    return {"ok": True}


def set_picture(app, path):
    app.set_start_image(path)
    return {"ok": True, "picture": os.path.basename(path) if path else ""}


def use_picture(app, data):
    """The window's Edit this picture / Make a video from this picture: the result becomes the next run's picture,
    and the request box is cleared for what to do with it."""
    it = item(app, int(data.get("n", -1)))
    f = it.get("file")
    if not (f and os.path.isfile(f) and f.lower().endswith(PICTURE_EXT)):
        raise ValueError("only a picture can be edited or made into a video")
    if app.proc and app.proc.poll() is None:
        raise ValueError("a run is going - wait for it to end (or stop it) first")
    app.selected = it
    app.use_selected_as_start("Image" if data.get("media") == "Image" else "Video")
    return {"ok": True, "picture": os.path.basename(f), "media": app.media_seg.value}


def reuse_prompt(app, data):
    """The window's Use this prompt: the result's request (and its picture, if it had one) for the next run."""
    it = item(app, int(data.get("n", -1)))
    v = app.verdict_for(it) or {}
    run = app.run_of(it)
    req = it.get("request") or run.get("prompt") or ""
    if not req:
        raise ValueError("this result's request is not known")
    media = "Video" if (it.get("file") or "").lower().endswith(VIDEO_EXT) else "Image"
    if app.media_seg.value != media:
        app.media_seg.choose(media)
    start = it.get("start_image") or run.get("start_image")
    app.set_start_image(start if start and os.path.isfile(start) else None)
    app.set_prompt(req)
    return {"ok": True}


def disagree(app, data):
    it = item(app, int(data.get("n", -1)))
    if data.get("remove"):
        app.remove_correction(it)
        return {"ok": True}
    try:
        score = max(0.0, min(10.0, float(data.get("score"))))
    except (TypeError, ValueError):
        raise ValueError("your score must be a number from 0 to 10")
    text = str(data.get("why") or "").strip()
    if not it.get("file"):
        raise ValueError("this result has no file yet")
    parts = data.get("parts") if isinstance(data.get("parts"), dict) else {}
    parts = {str(k): v for k, v in parts.items() if v in ("there", "partly", "missing")}
    if not text and not parts:
        raise ValueError("say what was wrong (or right) with it, or mark the parts of the request - that is what "
                         "the judge learns from")
    app.save_correction(it, score, text, parts)
    return {"ok": True}


# ------------------------------------------------------------------- HTTP
class Handler(http.server.BaseHTTPRequestHandler):
    remote = None
    server_version = "Conjure"

    def log_message(self, *a):
        pass

    def _send(self, code, body=b"", ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _authed(self):
        c = self.headers.get("Cookie") or ""
        m = re.search(r"(?:^|;\s*)%s=([A-Za-z0-9_\-]+)" % COOKIE, c)
        return bool(m and hmac.compare_digest(m.group(1), self.remote.key))

    def _gate(self):
        if not allowed_client(self.client_address[0]):
            self._send(403, {"error": "only devices on this computer's own network can use Conjure"})
            return False
        return True

    def do_GET(self):
        if not self._gate():
            return
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path == "/" and q.get("k"):
            if hmac.compare_digest(q["k"][0], self.remote.key):
                # the page itself, with the key as a cookie (the page then takes the key out of the address bar). Not
                # a redirect, and SameSite=Lax, not Strict: a phone opening the link from its camera's QR scanner
                # counts as coming from another site, and does not send a Strict cookie on that first visit
                with open(PAGE, "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8", {
                        "Set-Cookie": "%s=%s; Max-Age=31536000; Path=/; HttpOnly; SameSite=Lax" % (
                            COOKIE, self.remote.key)})
            return self._send(403, NOT_PAIRED, "text/html; charset=utf-8")
        if not self._authed():
            return self._send(403, NOT_PAIRED, "text/html; charset=utf-8")
        try:
            if u.path == "/":
                with open(PAGE, "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._send(200, self.remote.call(snapshot, self.remote.app))
            if u.path == "/api/log":
                start = int((q.get("from") or ["0"])[0] or 0)
                details = (q.get("details") or ["0"])[0] == "1"
                return self._send(200, self.remote.call(self.remote.app.log_view, max(0, start), details))
            m = re.match(r"^/api/item/(\d+)$", u.path)
            if m:
                return self._send(200, self.remote.call(details, self.remote.app, int(m.group(1))))
            m = re.match(r"^/(media|thumb)/(\d+)$", u.path)
            if m:
                f = self.remote.call(file_of, self.remote.app, int(m.group(2)))
                if m.group(1) == "thumb" and f.lower().endswith(PICTURE_EXT):
                    return self._send(200, self.remote.thumb(f), "image/jpeg", {"Cache-Control": "max-age=86400"})
                return self._file(f)
            self._send(404, {"error": "not found"})
        except KeyError as e:
            self._send(404, {"error": str(e).strip("'")})
        except TimeoutError as e:
            self._send(503, {"error": str(e)})
        except Exception as e:
            self._send(500, {"error": str(e)})

    do_HEAD = do_GET

    def _file(self, f):
        """A result file, with byte ranges (phones play videos by asking for pieces)."""
        size = os.path.getsize(f)
        ext = os.path.splitext(f)[1].lower()
        ctype = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".gif": "image/gif",
                 ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
            ext, "application/octet-stream")
        start, end, code = 0, size - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", "bytes */%d" % size)
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "max-age=3600")
        if code == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(f, "rb") as fh:
            fh.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        if not self._gate():
            return
        # a request from another web page cannot set this header without the browser asking first (and it is refused)
        if not self._authed() or self.headers.get("X-Conjure") != "1":
            return self._send(403, {"error": "this phone is not paired - scan the code in Conjure's Settings again"})
        n = int(self.headers.get("Content-Length") or 0)
        if n > 40 * 1048576:
            return self._send(413, {"error": "too big (40 MB at most)"})
        body = self.rfile.read(n) if n else b""
        app, call = self.remote.app, self.remote.call
        try:
            path = urllib.parse.urlparse(self.path).path
            if path == "/api/picture":
                return self._send(200, call(set_picture, app, save_upload(body, urllib.parse.unquote(self.headers.get("X-Name") or ""))))
            data = json.loads(body.decode("utf-8") or "{}") if body else {}
            if path == "/api/start":
                return self._send(200, call(start, app, data))
            if path == "/api/stop":
                return self._send(200, call(stop, app))
            if path == "/api/picture/clear":
                return self._send(200, call(set_picture, app, None))
            if path == "/api/use_picture":
                return self._send(200, call(use_picture, app, data))
            if path == "/api/reuse":
                return self._send(200, call(reuse_prompt, app, data))
            if path == "/api/disagree":
                return self._send(200, call(disagree, app, data))
            if path == "/api/answer":
                return self._send(200, call(answer, app, data))
            self._send(404, {"error": "not found"})
        except (ValueError, KeyError) as e:
            self._send(400, {"error": str(e).strip("'")})
        except TimeoutError as e:
            self._send(503, {"error": str(e)})
        except Exception as e:
            self._send(500, {"error": str(e)})


def save_upload(data, name):
    """A picture sent from the phone: checked to be a picture, saved under phone_uploads (PNG)."""
    if not data:
        raise ValueError("no picture was sent")
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            try:                                       # phone photos are often stored sideways with a turn flag
                from PIL import ImageOps
                im = ImageOps.exif_transpose(im)
            except Exception:
                pass
            im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
            os.makedirs(UPLOADS, exist_ok=True)
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(name))[0])[:40] or "picture"
            path = os.path.join(UPLOADS, "%s_%s.png" % (time.strftime("%Y%m%d_%H%M%S"), stem))
            im.save(path, "PNG")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ValueError("that is not a picture Conjure can read (a PNG, JPEG or WebP photo works)")
    return path


NOT_PAIRED = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Conjure</title><body style="background:#111114;color:#ececef;font:16px system-ui;padding:24px">
<h2>Conjure</h2><p>This phone is not paired yet. On the computer, open Conjure's <b>Settings &gt; Phone</b> and scan
the code with this phone's camera (or type the address shown under it).</p></body>"""
