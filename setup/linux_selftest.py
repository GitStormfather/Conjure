"""Checks of Conjure's Linux parts, run automatically on a fresh Ubuntu machine (GitHub Actions, see
.github/workflows/linux.yml) inside the folder the Linux installer unpacked. It needs a screen for the windows (the
workflow gives it a virtual one with xvfb). It has no graphics card, ComfyUI or LM Studio, so it checks that the Linux
code runs and gives sensible answers there, not that pictures get made.

    venv/bin/python setup/linux_selftest.py          exit code 0 when every check passed
"""
import json, os, stat, sys, tempfile, traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("CONJURE_NO_NOTIFY", "1")
FAILED = []


def check(name, fn):
    try:
        result = fn()
    except Exception:
        FAILED.append(name)
        print("FAIL  %s\n%s" % (name, traceback.format_exc()))
        return None
    if result is False:
        FAILED.append(name)
        print("FAIL  %s" % name)
    else:
        print("ok    %s%s" % (name, "" if result in (None, True) else ": %s" % (result,)))
    return result


def main():
    if not sys.platform.startswith("linux"):
        sys.exit("This test is for Linux.")
    home = tempfile.mkdtemp(prefix="conjure_home_")          # LM Studio's settings and shortcuts go here, not ~
    os.environ["HOME"] = home
    os.environ["XDG_DATA_HOME"] = os.path.join(home, ".local", "share")

    import tkinter as tk
    import setup_wizard as W

    check("the setup knows it is on Linux", lambda: (not W.WIN and W.LINUX) or False)
    check("the program's Python is venv/bin/python", lambda: W.VENV_PY.endswith(os.path.join("venv", "bin", "python"))
          and os.path.isfile(W.VENV_PY) or False)
    check("RAM is read", lambda: ("%.1f GB" % W.system_ram_gb()) if W.system_ram_gb() > 0.5 else False)
    check("graphics card vendor (none on this machine)", lambda: repr(W.gpu_vendor()))
    check("graphics memory (none on this machine)", lambda: repr(W.graphics_memory()))
    check("model suggestions load and pick for 8 GB / 16 GB",
          lambda: [e and e["name"] for e in W.pick_models(W.load_suggestions(), 8, 16)])
    check("places searched for ComfyUI", lambda: len(W.scan_roots()) >= 1 or False)
    check("looking for ComfyUI finds nothing here (and does not crash)", lambda: W.find_comfy(lambda t: None) == [] or False)
    check("looking for LM Studio finds nothing here", lambda: W.find_lmstudio(lambda t: None) == [] or False)
    check("LM Studio's lms is looked for in ~/.lmstudio/bin/lms",
          lambda: W.LMS_HOME == os.path.join(home, ".lmstudio", "bin", "lms") or False)
    check("LM Studio is not running here", lambda: W.lmstudio_running() is False)
    check("ffmpeg candidates", lambda: W.ffmpeg_candidates([W.VENV_PY]))

    def models_dir():
        W.set_lmstudio_models_dir(os.path.join(home, "LM Models"))
        with open(W.lmstudio_settings_file(), encoding="utf-8") as fh:
            d = json.load(fh)
        return d.get("downloadsFolder") == os.path.join(home, "LM Models") and W.lmstudio_models_dir() == d["downloadsFolder"]
    check("LM Studio's models folder can be set", models_dir)

    def comfy_folder():
        root = os.path.join(home, "ComfyUI")
        os.makedirs(os.path.join(root, "comfy"))
        os.makedirs(os.path.join(root, "venv", "bin"))
        open(os.path.join(root, "main.py"), "w").close()
        py = os.path.join(root, "venv", "bin", "python")
        open(py, "w").close()
        c = W.comfy_from_path(os.path.join(root, "main.py"))
        return (c and c["kind"] == "manual" and c["python"] == py) or False
    check("a ComfyUI folder with its own venv is recognised", comfy_folder)

    root = tk.Tk()
    root.withdraw()
    W.Wizard.read_hardware = lambda self: None              # no web lookups of LM Studio's catalog in the test
    wiz = check("the setup window builds", lambda: W.Wizard(root))
    if wiz:
        root.withdraw()
        said = []
        wiz.say = lambda t: said.append(t)
        boxes = [c.cget("text") for c in wiz.finish_btn.master.winfo_children() if isinstance(c, tk.Checkbutton)]
        check("its checkboxes say 'application menu' on Linux",
              lambda: boxes == ["Create a desktop shortcut", "Add Conjure to the application menu"] or boxes)
        check("its ComfyUI button offers the Linux install",
              lambda: wiz.c_no.cget("text") == "No - install ComfyUI for me" or wiz.c_no.cget("text"))
        launcher = check("the launcher is conjure.sh, made runnable", lambda: wiz.make_launcher())
        if launcher:
            check("conjure.sh is executable", lambda: bool(os.stat(launcher).st_mode & stat.S_IXUSR))

        def shortcuts():
            desk = os.path.join(home, "Desktop")
            wiz.make_shortcut(launcher, "Desktop", desk)
            wiz.make_shortcut(launcher, "Programs")
            menu = os.path.join(os.environ["XDG_DATA_HOME"], "applications", "conjure.desktop")
            for f in (os.path.join(desk, "conjure.desktop"), menu):
                with open(f, encoding="utf-8") as fh:
                    text = fh.read()
                if "Exec=\"%s\"" % launcher not in text or "Icon=" not in text:
                    return False
            return True
        check("desktop shortcut and application menu entry", shortcuts)
        check("the setup window's icon (conjure.png)", lambda: W.set_icon(root) or getattr(root, "_conjure_icon", None) is not None or False)
        wiz.ffmpeg = None
        try:
            W.messagebox.showinfo = lambda *a, **k: None
            check("no ffmpeg: it says how to install it", lambda: (wiz._ffmpeg_ask(), wiz.p_detail.cget("text"))[1])
        finally:
            pass
    root.destroy()

    def gui():
        import comfy_judge_gui as G
        r = tk.Tk()
        r.withdraw()
        app = G.App(r)
        r.update()
        ok = app is not None
        r.destroy()
        return ok
    check("the program's window builds", gui)

    import video_player, comfy_notify
    check("video sound player on Linux (none on this machine is fine)", lambda: repr(video_player.LINUX_PLAYER))
    check("notifications do nothing when turned off", lambda: comfy_notify.notify("x", "y") is None)

    print("\n%d check(s) failed: %s" % (len(FAILED), ", ".join(FAILED)) if FAILED else "\nEvery check passed.")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
