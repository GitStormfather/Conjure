#!/usr/bin/env python3
"""
comfy_feedback.py - your corrections of the judge's scores.

The GUI's "Disagree" button saves what score you would have given a result and why. The judge reads the most
relevant of them before every verdict, so it learns what you count as a problem (or as fine). They live in
judge_feedback.json next to this file, on your computer only; delete an entry there (or the file) to take it back.
Standard library only.
"""
import json, os, time

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_feedback.json")


def load(path=None):
    path = path or FILE
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return [e for e in data if isinstance(e, dict) and e.get("why")] if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def parts_note(parts):
    """Your marks of the request's parts in words, for a correction saved without a note: "missing: ...; only partly
    there: ...; there: ..."."""
    out = []
    for mark, said in (("missing", "missing"), ("partly", "only partly there"), ("there", "there")):
        got = [k for k, v in (parts or {}).items() if v == mark]
        if got:
            out.append("%s: %s" % (said, ", ".join(got)))
    return "; ".join(out)


def marks_note(parts, kind="wrong"):
    """Your there / partly / missing marks in words: for "wrong" the parts you marked missing or only partly there,
    for "right" those you marked there; "" when you marked none of them."""
    want = (("missing", "missing"), ("partly", "only partly there")) if kind == "wrong" else (("there", "there"),)
    out = []
    for mark, said in want:
        got = [k for k, v in (parts or {}).items() if v == mark]
        if got:
            out.append("%s: %s" % (said, "; ".join(got)))
    return " | ".join(out)


def save_one(entry, path=None):
    """Add a correction, replacing an earlier one for the same result file."""
    path = path or FILE
    items = [e for e in load(path) if not (entry.get("file") and e.get("file") == entry.get("file"))]
    entry = dict(entry, when=time.strftime("%Y-%m-%d %H:%M"))
    items.append(entry)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return entry


def remove(file, path=None):
    path = path or FILE
    items = load(path)
    keep = [e for e in items if e.get("file") != file]
    if len(keep) != len(items):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(keep, f, indent=2, ensure_ascii=False)
    return len(items) - len(keep)


def for_file(file, path=None):
    path = path or FILE
    return next((e for e in load(path) if file and e.get("file") == file), None)


def pick(media, edit, limit=6, path=None, before=None):
    """The corrections most worth showing the judge: same kind of output (image/video, edit or not) first,
    newest first. before ("YYYY-MM-DD HH:MM"): only corrections saved earlier, so one run is judged by one standard."""
    items = [e for e in load(path) if not before or e.get("when", "") < before]
    items.sort(key=lambda e: (e.get("media") == media, bool(e.get("edit")) == bool(edit), e.get("when", "")), reverse=True)
    return items[:max(0, int(limit or 0))]


def _short(s, n):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n - 3] + "..."


def prompt_block(media, edit, limit=6, path=None, before=None):
    """Text for the judge's instructions, or "" when there are none: your scores, and the parts of the request you
    marked there / partly / missing (what you typed is not passed on; the marks need no reading). The judge's own old
    wording is left out: a small judge copies it word for word onto a new result instead of looking."""
    items = [e for e in pick(media, edit, 10 ** 6, path, before) if isinstance(e.get("parts"), dict) and e["parts"]]
    items = items[:max(0, int(limit or 0))]
    if not items:
        return ""
    num = lambda x: "%g" % x if isinstance(x, (int, float)) else None
    lines = []
    for e in items:
        ys = e.get("your_score")
        parts = [("%s for matching the request" % num(e["judge_match"])) if num(e.get("judge_match")) else "",
                 ("%s for picture quality" % num(e["judge_quality"])) if num(e.get("judge_quality")) else ""]
        judge = ", ".join(p for p in parts if p) or (num(e.get("judge_score")) or "?")
        lines.append('- request "%s"%s: the judge gave %s; the user says %s. The parts of the request as the user saw '
                     'them: %s' % (_short(e.get("request"), 120), " (an edit of the user's picture)" if e.get("edit") else "",
                                   judge, num(ys) or "a different score",
                                   "; ".join('"%s" %s' % (_short(k, 80), v) for k, v in e["parts"].items())))
    return ("\nTHE USER'S CORRECTIONS OF EARLIER SCORES. They are about OTHER results, not the ones in front of you; they "
            "show which parts of a request this user saw as there, only partly there or missing where the judge saw "
            "otherwise. Hold these results to the same standard, but judge only what you can see here - a result like "
            "one of those may well be better or worse in exactly that respect:\n"
            + "\n".join(lines))
