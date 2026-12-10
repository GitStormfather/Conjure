#!/usr/bin/env python3
"""
video_player.py - plays a video inside a Tk window: picture and sound, pause, and jumping to any point.

Frames are decoded with PyAV on a background thread and shown on a Tk Label; the sound is decoded once into a WAV file
and played with Windows' own winsound, restarted from the right point after a pause or a jump. Without PyAV (or on a
system without winsound) available() is False and the caller opens the video in the system's player instead.
"""
import os, queue, tempfile, threading, time, wave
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


def available():
    return av is not None


class Player:
    """Shows one video on `label`, fitted inside (width, height). on_progress(position_s, duration_s, playing)."""

    def __init__(self, label, path, width, height, on_progress=None, sound=True):
        self.label, self.path, self.w, self.h = label, path, width, height
        self.on_progress = on_progress or (lambda *a: None)
        self.sound = sound and winsound is not None
        self.duration, self.pos, self.playing = 0.0, 0.0, False
        self.frames, self.gen, self.photo, self.after_id = queue.Queue(maxsize=24), 0, None, None
        self.wav, self.pcm, self.rate, self.channels = None, b"", 0, 2
        self.t0 = 0.0                       # wall-clock time that position 0 would have had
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
        with wave.open(path, "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(self.rate)
            w.writeframes(self.pcm[start:])
        self._stop_sound()
        self.wav = path
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)

    def _stop_sound(self):
        if winsound is not None:
            winsound.PlaySound(None, winsound.SND_PURGE)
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
        return max(0.0, time.time() - self.t0) if self.playing else self.pos

    def play(self, start=None):
        if self.closed:
            return
        start = self.pos if start is None else max(0.0, min(start, max(0.0, self.duration - 0.05)))
        if self.duration and start >= self.duration - 0.05:
            start = 0.0                                   # at the end: play again from the start
        self.gen += 1
        self.frames = queue.Queue(maxsize=24)
        self.pos, self.playing, self.t0 = start, True, time.time() - start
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


class PlayerWindow(tk.Toplevel):
    """A larger player in its own window: click the picture or press Space to play / pause, click the bar to jump."""

    def __init__(self, root, path, title="", bg="#111", fg="#ddd", accent="#7c5cff", font=("Segoe UI", 9)):
        super().__init__(root)
        self.title(title or os.path.basename(path))
        self.configure(bg=bg)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1280, int(sw * 0.8)), min(800, int(sh * 0.75))
        self.geometry("%dx%d" % (w, h + 44))
        self.pic = tk.Label(self, bg="#000", fg=fg, text="loading...", cursor="hand2")
        self.pic.pack(fill="both", expand=True)
        bar = tk.Frame(self, bg=bg)
        bar.pack(fill="x")
        self.btn = tk.Label(bar, text="Pause", bg=bg, fg=fg, font=font, cursor="hand2", width=6)
        self.btn.pack(side="left", padx=8, pady=8)
        self.time = tk.Label(bar, text="", bg=bg, fg=fg, font=font)
        self.time.pack(side="right", padx=8)
        self.seek = SeekBar(bar, lambda f: self.player.seek(f * self.player.duration), fg=accent)
        self.seek.pack(side="left", fill="x", expand=True, padx=4)
        self.player = Player(self.pic, path, w, h, self._progress)
        for wdg in (self.pic, self.btn):
            wdg.bind("<Button-1>", lambda e: self.player.toggle())
        self.bind("<space>", lambda e: self.player.toggle())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(50, self.player.play)

    def _progress(self, pos, dur, playing):
        self.btn.configure(text="Pause" if playing else "Play")
        self.time.configure(text="%s / %s" % (clock(pos), clock(dur)))
        self.seek.set(pos / dur if dur else 0)

    def _close(self):
        self.player.close()
        self.destroy()
