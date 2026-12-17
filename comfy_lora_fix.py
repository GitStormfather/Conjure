"""Starts ComfyUI with Conjure's in-memory fixes, without changing any ComfyUI file.

Some ComfyUI versions keep only the last of several bypass LoRA loaders chained on one model: each one replaces the
LoRAs the loaders before it added (fixed upstream in ComfyUI pull request 18272, not yet released everywhere). Conjure
starts ComfyUI as

    python comfy_lora_fix.py <ComfyUI's main.py> [ComfyUI's own arguments]

and this file wraps the two functions involved as ComfyUI loads them, so every LoRA in the chain is applied and they
are taken out in reverse order. Each wrap is applied only when the loaded ComfyUI code still has the known fault, so a
ComfyUI that includes the fix runs exactly as it is. Nothing here touches files; closing ComfyUI ends the fix.

    python comfy_lora_fix.py --exec CODE     runs CODE with the fix in place (Conjure's check that it works)
    python comfy_lora_fix.py --skip lora ... leaves that fix out (--skip gguf and --skip open likewise)

The second fix is for the ComfyUI-GGUF node pack: its loader turns away any GGUF diffusion model whose model type is
not on its own fixed list, even a type ComfyUI itself supports (a newer model the pack has not listed yet). With the
fix, a type not on the list is handed on to ComfyUI's own model detection, which loads it if ComfyUI knows that model
and otherwise stops with its usual "could not detect the model type" error.

It also adds Conjure's browser add-on (the comfy_web folder) to ComfyUI's add-on folders in memory: with it,
Conjure's Workflow button opens the workflow that made a result in ComfyUI.

This file runs inside ComfyUI's own Python, so it imports nothing from Conjure.
"""
import functools
import importlib.abc
import inspect
import json
import os
import runpy
import sys
import time

STATUS_FILE = os.environ.get("CONJURE_LORA_FIX_STATUS") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "comfy_lora_fix_status.json")
APPLIED, NOT_NEEDED = [], []


def _source(f):
    try:
        return inspect.getsource(f).replace("'", '"')
    except Exception:
        return ""


def _held(patcher):
    try:
        return list(patcher.get_injections("bypass_lora") or []) if patcher is not None else []
    except Exception:
        return []


def fix_sd(sd):
    """Keep the LoRAs earlier bypass loaders added when the next one adds its own."""
    f = getattr(sd, "load_bypass_lora_for_models", None)
    if f is None or getattr(f, "_conjure_fix", False):
        return
    src = _source(f)
    if 'set_injections("bypass_lora"' not in src or "get_injections(" in src:
        NOT_NEEDED.append("load_bypass_lora_for_models")      # already fixed, or code this fix does not know
        return

    @functools.wraps(f)
    def load_bypass_lora_for_models(model, clip, *a, **k):
        before_model = _held(model)
        before_clip = _held(getattr(clip, "patcher", None)) if clip is not None else []
        new_model, new_clip = f(model, clip, *a, **k)
        for patcher, before in ((new_model, before_model),
                                (getattr(new_clip, "patcher", None) if new_clip is not None else None, before_clip)):
            if patcher is None or not before:
                continue
            now = _held(patcher)
            have = {id(i) for i in now}
            if all(id(b) in have for b in before):
                continue                                       # nothing was dropped (this loader added nothing)
            old = {id(b) for b in before}
            patcher.set_injections("bypass_lora", before + [i for i in now if id(i) not in old])
            patcher.is_injected = False
        return new_model, new_clip

    load_bypass_lora_for_models._conjure_fix = True
    sd.load_bypass_lora_for_models = load_bypass_lora_for_models
    APPLIED.append("load_bypass_lora_for_models")


def fix_model_patcher(mp):
    """Take injections out in the reverse of the order they went in (the last LoRA in comes out first)."""
    cls = getattr(mp, "ModelPatcher", None)
    f = getattr(cls, "eject_model", None)
    if f is None or getattr(f, "_conjure_fix", False):
        return
    src = _source(f)
    if "reversed(" in src or "self.injections.values()" not in src:
        NOT_NEEDED.append("eject_model")
        return

    @functools.wraps(f)
    def eject_model(self, *a, **k):
        held = self.injections
        try:
            self.injections = {key: list(reversed(v)) for key, v in reversed(list(held.items()))}
            return f(self, *a, **k)
        finally:
            self.injections = held

    eject_model._conjure_fix = True
    cls.eject_model = eject_model
    APPLIED.append("eject_model")


class _AnyImageType(set):
    """ComfyUI-GGUF's list of diffusion model types, which lets every type through (ComfyUI's own model detection
    decides), while keeping the listed ones for anything that reads the list."""

    def __contains__(self, arch):
        return True


def fix_gguf_loader(module):
    """ComfyUI-GGUF's loader module (found by what it holds, as custom node packs load under varying names)."""
    listed = getattr(module, "IMG_ARCH_LIST", None)
    if not isinstance(listed, set) or not callable(getattr(module, "gguf_sd_loader", None)):
        return False
    if "IMG_ARCH_LIST" not in _source(module.gguf_sd_loader) or isinstance(listed, _AnyImageType):
        NOT_NEEDED.append("gguf_model_types")
        return True
    module.IMG_ARCH_LIST = _AnyImageType(listed)
    APPLIED.append("gguf_model_types")
    print("[Conjure] GGUF diffusion models of types ComfyUI-GGUF does not list are left to ComfyUI's own detection")
    return True


FIXES = {"comfy.sd": fix_sd, "comfy.model_patcher": fix_model_patcher}
SKIP = set()


def _write_status():
    try:
        with open(STATUS_FILE, encoding="utf-8") as fh:
            known = json.load(fh)
    except (OSError, ValueError):
        known = {}
    known[str(os.getpid())] = {"applied": sorted(set(APPLIED)), "not_needed": sorted(set(NOT_NEEDED)),
                               "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    known = dict(sorted(known.items(), key=lambda kv: kv[1].get("when", ""))[-10:])
    try:
        with open(STATUS_FILE, "w", encoding="utf-8") as fh:
            json.dump(known, fh, indent=2)
    except OSError:
        pass


class _AfterImport(importlib.abc.MetaPathFinder):
    """Applies a fix to comfy.sd / comfy.model_patcher right after the module runs, before anything uses it."""

    def find_spec(self, name, path, target=None):
        fix = FIXES.get(name) if "lora" not in SKIP else None
        if fix is None and "gguf" not in SKIP and name.rsplit(".", 1)[-1] == "loader" and "comfy" not in name.split("."):
            fix = fix_gguf_loader                         # a custom node pack's "loader" module: fixed if it is GGUF's
        if fix is None and name == "nodes" and "open" not in SKIP:
            fix = add_web_dir                             # ComfyUI's own nodes.py, which holds its add-on folders
        if fix is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        run = getattr(loader, "exec_module", None)
        if run is None:
            return None

        def exec_module(module):
            run(module)
            try:
                if fix(module) is False:
                    return                                # another pack's loader: nothing to fix, nothing to note
            except Exception as e:
                print("[Conjure] could not apply its fix to %s: %s" % (name, e))
            _write_status()
            if APPLIED and name == "comfy.sd":
                print("[Conjure] chained bypass LoRAs fixed in memory: %s" % ", ".join(sorted(set(APPLIED))))

        loader.exec_module = exec_module
        return spec


WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comfy_web")


def add_web_dir(module):
    """Not a fix: adds Conjure's small browser add-on (comfy_web) to ComfyUI's add-on folders, so Conjure's Workflow
    button can open a result's workflow in ComfyUI."""
    dirs = getattr(module, "EXTENSION_WEB_DIRS", None)
    if not isinstance(dirs, dict):
        return False
    if os.path.isdir(WEB_DIR):
        dirs.setdefault("conjure", WEB_DIR)
        print("[Conjure] its Workflow button can open workflows here")
    return False                                          # nothing to note in the fix status


def install():
    # by name, not class: this file run a second time (as its own main.py) is a different class of the same name
    if not any(type(f).__name__ == "_AfterImport" for f in sys.meta_path):
        sys.meta_path.insert(0, _AfterImport())


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python comfy_lora_fix.py <ComfyUI main.py> [arguments] | --exec CODE")
    while len(sys.argv) > 2 and sys.argv[1] == "--skip":
        SKIP.add(sys.argv[2])
        del sys.argv[1:3]
    install()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here or not p]   # Conjure's own files stay out
    if sys.argv[1] == "--exec":
        sys.path.insert(0, os.getcwd())
        code = sys.argv[2] if len(sys.argv) > 2 else sys.stdin.read()
        sys.argv = [sys.argv[0]]
        exec(compile(code, "<conjure check>", "exec"), {"__name__": "__main__"})
        return
    main_py = os.path.abspath(sys.argv[1])
    while os.path.normcase(main_py) == os.path.normcase(os.path.abspath(__file__)) and len(sys.argv) > 2:
        del sys.argv[1]                                   # started through this file twice: run ComfyUI once
        main_py = os.path.abspath(sys.argv[1])
    sys.argv = [sys.argv[1]] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(main_py))
    runpy.run_path(main_py, run_name="__main__")


if __name__ == "__main__":
    main()
