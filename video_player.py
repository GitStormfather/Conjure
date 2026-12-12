#!/usr/bin/env python3
"""
video_player.py - plays a video inside a Tk window: picture and sound, pause, jumping to any point, and playing
slower or faster (the sound then plays slower or faster too, so its pitch goes down or up).

Frames are decoded with PyAV on a background thread and shown on a Tk Label; the sound is decoded once into a WAV file
and played with Windows' own winsound (on Linux, with the system's paplay, pw-play or aplay: not tested yet),
restarted from the right point after a pause or a jump. Without PyAV available() is False and the caller opens the
video in the system's player instead; without a way to play sound the picture plays silently.
"""
import os, queue, shutil, subprocess, tempfile, threading, time, wave
import tkinter as tk

try:
    import av
    from PIL import Image, ImageTk
except Exception:
    av = None
try:
    import winsound
except Exception:
    winsound = None
# Linux: the first of these sound players the system has (PulseAudio, PipeWire, ALSA)
LINUX_PLAYER = None if winsound is not None else next(([p] for p in ("paplay", "pw-play", "aplay") if shutil.which(p)), None)


def available():
    return av is not None


class Player:
    """Shows one video on `label`, fitted inside (width, height). on_progress(position_s, duration_s, playing)."""

    def __init__(self, label, path, width, height, on_progress=None, sound=True):
        self.label, self.path, self.w, self.h = label, path, width, height
        self.on_progress = on_progress or (lambda *a: None)
        self.sound = sound and (winsound is not None or LINUX_PLAYER is not None)
        self.proc = None                    # Linux: the process playing the sound
        self.duration, self.pos, self.playing = 0.0, 0.0, False
        self.frames, self.gen, self.photo, self.after_id = queue.Queue(maxsize=24), 0, None, None
        self.wav, self.pcm, self.rate, self.channels = None, b"", 0, 2
        self.t0 = 0.0                       # wall-clock time that position 0 would have had (at this speed)
        self.speed = 1.0
        self.closed = False
        with av.open(path) as c:
            vs = c.streams.video[0]
            if c.duration:
                self.duration = c.duration / 1_000_000.0
            elif vs.duration and vs.time_base:
                self.duration = float(vs.duration * vs.time_base)
            self.fps = float(vs.average_rate or 24)
        if self.sound:
            threading.Thread(target=self._load_sound, daemon=True).start()

    # ---- sound
    def _load_sound(self):
        try:
            with av.open(self.path) as c:
                if not c.streams.audio:
                    self.sound = False
                    return
                st = c.streams.audio[0]
                rs = av.AudioResampler(format="s16", layout="stereo", rate=st.rate or 44100)
                out = []
                for fr in c.decode(st):
                    for f2 in rs.resample(fr) or []:
                        out.append(bytes(f2.planes[0])[: f2.samples * 4])
                for f2 in rs.resample(None) or []:
                    out.append(bytes(f2.planes[0])[: f2.samples * 4])
                self.pcm, self.rate = b"".join(out), st.rate or 44100
            if self.playing and not self.closed:
                self.label.after(0, lambda: self._sound_from(self.position()))
        except Exception:
            self.sound = False

    def _sound_from(self, pos):
        if not (self.sound and self.pcm and self.playing) or self.closed:
            return
        start = int(pos * self.rate) * 4
        if start >= len(self.pcm):
            return
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="conjure_play_")
        os.close(fd)
        with wave.open(path, "wb") as w:              # played at another rate, the sound keeps up with the speed
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(max(1000, int(round(self.rate * self.speed))))
            w.writeframes(self.pcm[start:])
        self._stop_sound()
        self.wav = path
        if winsound is not None:
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        else:
            try:
                self.proc = subprocess.Popen(LINUX_PLAYER + [path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                self.sound = False

    def _stop_sound(self):
        if winsound is not None:
            winsound.PlaySound(None, winsound.SND_PURGE)
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
            self.proc = None
        if self.wav:
            try: os.remove(self.wav)
            except OSError: pass        # still open for a moment: removed at the next start, or left in temp
            self.wav = None

    # ---- picture
    def _decode(self, gen, start):
        try:
            with av.open(self.path) as c:
                vs = c.streams.video[0]
                vs.thread_type = "AUTO"
                if start > 0 and vs.time_base:
                    c.seek(int(start / vs.time_base), stream=vs, backward=True)
                for fr in c.decode(vs):
                    if gen != self.gen or self.closed:
                        return
                    t = float(fr.pts * vs.time_base) if fr.pts is not None and vs.time_base else 0.0
                    if t + 0.5 / self.fps < start:
                        continue
                    im = fr.to_image()
                    im.thumbnail((self.w, self.h))
                    while gen == self.gen and not self.closed:
                        try:
                            self.frames.put((gen, t, im), timeout=0.2)
                            break
                        except queue.Full:
                            pass
            self.frames.put((gen, None, None))
        except Exception:
            self.frames.put((gen, None, None))

    def position(self):
        return max(0.0, (time.time() - self.t0) * self.speed) if self.playing else self.pos

    def play(self, start=None):
        if self.closed:
            return
        start = self.pos if start is None else max(0.0, min(start, max(0.0, self.duration - 0.05)))
        if self.duration and start >= self.duration - 0.05:
            start = 0.0                                   # at the end: play again from the start
        self.gen += 1
        self.frames = queue.Queue(maxsize=24)
        self.pos, self.playing, self.t0 = start, True, time.time() - start / self.speed
        threading.Thread(target=self._decode, args=(self.gen, start), daemon=True).start()
        if not getattr(self, "pause_after_first", False):
            self._sound_from(start)
        self._tick()

    def pause(self):
        if self.playing:
            self.pos, self.playing = self.position(), False
            self.gen += 1
            self._stop_sound()
            self.on_progress(self.pos, self.duration, False)

    def set_speed(self, speed):
        """Play at this many times normal speed (0.25 to 2): carries on from where it is."""
        speed = max(0.1, min(4.0, float(speed)))
        if speed == self.speed:
            return
        if self.playing:
            now = self.position()
            self.speed, self.t0 = speed, time.time() - now / speed
            self._sound_from(now)
        else:
            self.speed = speed

    def toggle(self):
        self.pause() if self.playing else self.play()

    def seek(self, pos):
        if self.playing:
            self.play(pos)
        else:                                             # paused: show the frame there and stay paused
            self.pause_after_first = True
            self.play(max(0.0, min(pos, self.duration)))

    def _tick(self):
        if self.after_id:
            try: self.label.after_cancel(self.after_id)
            except Exception: pass
            self.after_id = None
        if not self.playing or self.closed:
            return
        now = self.position()
        shown = None
        while True:                                       # the newest frame that is due; later ones wait
            try:
                gen, t, im = self.frames.queue[0]
            except IndexError:
                break
            if gen != self.gen:
                self.frames.get_nowait(); continue
            if t is None:                                 # the end
                self.frames.get_nowait()
                self.playing, self.pos = False, self.duration or now
                self._stop_sound()
                self.on_progress(self.pos, self.duration, False)
                return
            if t > now:
                break
            shown = self.frames.get_nowait()
        if shown is not None:
            try:
                self.photo = ImageTk.PhotoImage(shown[2])
                self.label.configure(image=self.photo, text="")
            except tk.TclError:
                self.close(); return
            if getattr(self, "pause_after_first", False):
                self.pause_after_first = False
                self.pos = shown[1]
                self.pause()
                return
        self.on_progress(now, self.duration, True)
        self.after_id = self.label.after(10, self._tick)

    def close(self):
        if self.closed:
            return
        self.playing = False
        self.gen += 1
        self.closed = True
        self._stop_sound()
        if self.after_id:
            try: self.label.after_cancel(self.after_id)
            except Exception: pass


def clock(s):
    s = max(0, int(s + 0.5))
    return "%d:%02d" % (s // 60, s % 60)


class SeekBar(tk.Canvas):
    """A thin bar showing how far the video has played; clicking or dragging on it jumps there."""

    def __init__(self, master, on_seek, bg="#222", fg="#7c5cff", height=6, **kw):
        super().__init__(master, height=height, bg=bg, highlightthickness=0, cursor="hand2", **kw)
        self.on_seek, self.fg, self.frac = on_seek, fg, 0.0
        self.bind("<Configure>", lambda e: self.set(self.frac))
        self.bind("<Button-1>", self._jump)
        self.bind("<B1-Motion>", self._jump)

    def set(self, frac):
        self.frac = max(0.0, min(1.0, frac))
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        self.create_rectangle(0, 0, int(w * self.frac), h, fill=self.fg, width=0)

    def _jump(self, e):
        w = max(1, self.winfo_width())
        self.on_seek(max(0.0, min(1.0, e.x / float(w))))


class IconButton(tk.Canvas):
    """A round-cornered button showing a play or pause symbol."""

    def __init__(self, master, command, bg="#111", fg="#ddd", size=30):
        super().__init__(master, width=size, height=size, bg=bg, highlightthickness=0, cursor="hand2")
        self.fg, self.size, self.state = fg, size, None
        self.bind("<Button-1>", lambda e: command())
        self.show("pause")

    def show(self, state):
        if state == self.state:
            return
        self.state = state
        self.delete("all")
        s = self.size
        if state == "play":                    # a triangle pointing right
            self.create_polygon(s * 0.32, s * 0.22, s * 0.32, s * 0.78, s * 0.80, s * 0.50, fill=self.fg, outline="")
        else:                                  # two bars
            w = s * 0.16
            for x in (s * 0.28, s * 0.56):
                self.create_rectangle(x, s * 0.24, x + w, s * 0.76, fill=self.fg, outline="")


SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def speed_text(v):
    return ("%g" % v) + "\u00d7"                 # 0.5x, 1x, 2x


class PlayerWindow(tk.Toplevel):
    """A larger player in its own window: click the picture or press Space to play / pause, click the bar to jump,
    the speed button (or the - and + keys) to play slower or faster."""

    def __init__(self, root, path, title="", bg="#111", fg="#ddd", accent="#7c5cff", font=("Segoe UI", 9)):
        super().__init__(root)
        self.title(title or os.path.basename(path))
        self.configure(bg=bg)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1280, int(sw * 0.8)), min(800, int(sh * 0.75))
        self.geometry("%dx%d" % (w, h + 46))
        self.pic = tk.Label(self, bg="#000", fg=fg, text="loading...", cursor="hand2")
        self.pic.pack(fill="both", expand=True)
        bar = tk.Frame(self, bg=bg)
        bar.pack(fill="x")
        self.btn = IconButton(bar, lambda: self.player.toggle(), bg=bg, fg=fg)
        self.btn.pack(side="left", padx=8, pady=8)
        self.speed_btn = tk.Label(bar, text=speed_text(1.0), bg=bg, fg=fg, font=(font[0], font[1], "bold"),
                                  cursor="hand2", width=5)
        self.speed_btn.pack(side="right", padx=(0, 8))
        self.speed_btn.bind("<Button-1>", self._speed_menu)
        self.time = tk.Label(bar, text="", bg=bg, fg=fg, font=font)
        self.time.pack(side="right", padx=8)
        self.seek = SeekBar(bar, lambda f: self.player.seek(f * self.player.duration), fg=accent)
        self.seek.pack(side="left", fill="x", expand=True, padx=4)
        self.menu = tk.Menu(self, tearoff=0, bg="#1c1c1f", fg=fg, activebackground=accent, activeforeground="#fff")
        self.speed_var = tk.DoubleVar(value=1.0)
        for v in SPEEDS:
            self.menu.add_radiobutton(label=speed_text(v) + ("  (normal)" if v == 1.0 else ""), value=v,
                                      variable=self.speed_var, command=lambda v=v: self.set_speed(v))
        self.player = Player(self.pic, path, w, h, self._progress)
        self.pic.bind("<Button-1>", lambda e: self.player.toggle())
        self.bind("<space>", lambda e: self.player.toggle())
        for keys, step in ((("<minus>", "<KP_Subtract>", "<less>", "<comma>"), -1),
                           (("<plus>", "<equal>", "<KP_Add>", "<greater>", "<period>"), 1)):
            for k in keys:
                self.bind(k, lambda e, step=step: self.step_speed(step))
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(50, self.player.play)

    def _speed_menu(self, e):
        try:
            self.menu.tk_popup(e.x_root, e.y_root)
        finally:
            self.menu.grab_release()

    def set_speed(self, v):
        self.player.set_speed(v)
        self.speed_var.set(v)
        self.speed_btn.configure(text=speed_text(v))

    def step_speed(self, step):
        cur = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - self.player.speed))
        self.set_speed(SPEEDS[max(0, min(len(SPEEDS) - 1, cur + step))])

    def _progress(self, pos, dur, playing):
        self.btn.show("pause" if playing else "play")
        self.time.configure(text="%s / %s" % (clock(pos), clock(dur)))
        self.seek.set(pos / dur if dur else 0)

    def _close(self):
        self.player.close()
        self.destroy()
