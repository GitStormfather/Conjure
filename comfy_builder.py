#!/usr/bin/env python3
"""
comfy_builder.py - checks for ComfyUI API workflows: is every node installed, every required input set, every link
of the right type, every value one ComfyUI lists or within its range.

There are no built-in workflows or model recipes here. The builder agent (comfy_agent.py) builds every graph itself
from what ComfyUI reports (its nodes, their inputs and the installed files), ComfyUI's own example workflows, and
its own research; these functions only tell it what is wrong with a graph.
"""
import re

class BuildError(Exception):
    pass


# ----------------------------- /object_info helpers -------------------------
def _spec(info, cls, field):
    node = info.get(cls) or {}
    inputs = node.get("input", {})
    return (inputs.get("required") or {}).get(field) or (inputs.get("optional") or {}).get(field)


def options_of(info, cls, field):
    """Listed values for a combo input, or [] if the node/field is missing."""
    spec = _spec(info, cls, field)
    if not spec:
        return []
    if isinstance(spec[0], list):
        return list(spec[0])
    extra = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    return list(extra.get("options") or [])


def types_match(want, have):
    """Can an output of type have feed an input of type want? Wildcards ('*', match/any types of newer nodes) and
    unions ('FLOAT,INT') are honoured, as ComfyUI itself does."""
    want, have = str(want), str(have)
    if want == have or want == "COMBO":
        return True
    wild = lambda t: t == "*" or bool(re.search(r"MATCHTYPE|ANYTYPE|^ANY$|AUTOGROW", t, re.I))
    if wild(want) or wild(have):
        return True
    return bool(set(want.split(",")) & set(have.split(",")))


def _data_types(info):
    key = id(info)
    if _DATA.get("k") != key:
        _DATA.update(k=key, v={o for m in info.values() for o in (m.get("output") or []) if isinstance(o, str)})
    return _DATA["v"]


_DATA = {}


def fill_defaults(wf, info):
    """Give every missing required setting (a number, text, switch or list choice - not a link) the default ComfyUI
    lists for it. Example workflows saved by older or newer ComfyUI versions often lack a setting a node has now, and
    ComfyUI refuses the whole graph for it. Returns ["node.field", ...] that were filled."""
    out = []
    for nid, node in wf.items():
        spec = (info.get(node.get("class_type")) or {}).get("input", {}).get("required") or {}
        inputs = node.setdefault("inputs", {})
        for field, s in spec.items():
            if field in inputs or any(k.startswith(field + ".") for k in inputs) or not s:
                continue
            extra = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
            if isinstance(s[0], list):
                value = extra.get("default", s[0][0] if s[0] else None)
            elif s[0] == "COMBO":
                opts = extra.get("options") or []
                value = extra.get("default", opts[0] if opts else None)
            elif s[0] in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                value = extra.get("default", {"INT": 0, "FLOAT": 0.0, "STRING": "", "BOOLEAN": False}[s[0]])
            else:
                continue                         # a link (IMAGE, MODEL, ...) cannot be made up
            if value is None:
                continue
            inputs[field] = value
            out.append("%s.%s" % (nid, field))
    return out


def validate(wf, info):
    """List of problems found by checking the graph against /object_info (empty = ok)."""
    errs = []
    for nid, node in wf.items():
        cls = node.get("class_type")
        spec = info.get(cls)
        if not spec:
            errs.append("node %s: type %s is not installed" % (nid, cls)); continue
        inputs = node.get("inputs", {})
        for sec in ("required", "optional"):
            for field, s in (spec.get("input", {}).get(sec) or {}).items():
                if field not in inputs:
                    t = s[0] if s and isinstance(s[0], str) else "COMBO"
                    grows = any(k.startswith(field + ".") for k in inputs)          # dynamic inputs: values.a, format.codec
                    editor_only = t not in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO") and t not in _data_types(info) \
                        and "DYNAMIC" not in t.upper()
                    if sec == "required" and not grows and not editor_only:
                        errs.append("node %s (%s): missing input %s" % (nid, cls, field))
                    continue
                v = inputs[field]
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                    src = wf.get(v[0])
                    if src is None: errs.append("node %s.%s links to missing node %s" % (nid, field, v[0])); continue
                    outs = (info.get(src.get("class_type")) or {}).get("output", [])
                    if not isinstance(v[1], int) or v[1] >= len(outs):
                        errs.append("node %s.%s links to a missing output of node %s" % (nid, field, v[0])); continue
                    want = s[0] if isinstance(s[0], str) else "COMBO"
                    if not types_match(want, outs[v[1]]):
                        errs.append("node %s.%s wants %s but node %s gives %s" % (nid, field, want, v[0], outs[v[1]]))
                    continue
                opts = s[0] if isinstance(s[0], list) else (s[1].get("options") if len(s) > 1 and isinstance(s[1], dict) else None)
                if opts and all(isinstance(o, dict) for o in opts):      # dynamic combo: options carry their own inputs
                    opts = [o.get("key") for o in opts]
                if opts is not None and v not in opts:
                    errs.append("node %s.%s: %r is not a listed value" % (nid, field, v))
                extra = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if "min" in extra and v < extra["min"]: errs.append("node %s.%s below minimum" % (nid, field))
                    if "max" in extra and v > extra["max"]: errs.append("node %s.%s above maximum" % (nid, field))
    return errs
