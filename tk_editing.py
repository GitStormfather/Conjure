#!/usr/bin/env python3
"""
tk_editing.py - the editing shortcuts people expect, for every text box and entry field of a Tk window.

Tk's own text fields lack several of the usual Windows shortcuts. install(root) adds, for multi-line text boxes and
single-line entry fields alike:
    Ctrl+Backspace / Ctrl+Delete   delete the word before / after the cursor (or the selection)
    Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z undo / redo
    Ctrl+A                         select all
    Ctrl+Left / Ctrl+Right         move a word (Shift as well: select a word)
    Ctrl+Home / Ctrl+End           start / end of the text
Cut, copy and paste (Ctrl+X/C/V) already work in Tk. Standard library only.
"""
import re
import tkinter as tk

ENTRY_CLASSES = ("Entry", "TEntry", "TCombobox", "TSpinbox")
# what one Ctrl+Backspace removes: a word and the spaces after it, or a run of punctuation, or just spaces
_BACK = re.compile(r"(\w+[^\S\n]*|[^\w\s]+[^\S\n]*|[^\S\n]+|\n)$")
_FWD = re.compile(r"^(\w+[^\S\n]*|[^\w\s]+[^\S\n]*|[^\S\n]+|\n)")   # Windows style: the word and the spaces after it


# ----------------------------------------------------------------- text boxes (tk.Text)
def _text_has_sel(w):
    return bool(w.tag_ranges("sel"))


def _text_editable(w):
    return str(w.cget("state")) != "disabled"


def _text_word_back(e):
    w = e.widget
    if not _text_editable(w):
        return "break"
    if _text_has_sel(w):
        w.delete("sel.first", "sel.last")
    else:
        before = w.get("1.0", "insert")
        m = _BACK.search(before)
        if m:
            w.edit_separator()
            w.delete("insert -%dc" % len(m.group(0)), "insert")
    w.edit_separator()
    w.see("insert")
    return "break"


def _text_word_fwd(e):
    w = e.widget
    if not _text_editable(w):
        return "break"
    if _text_has_sel(w):
        w.delete("sel.first", "sel.last")
    else:
        after = w.get("insert", "end -1c")
        m = _FWD.search(after)
        if m:
            w.edit_separator()
            w.delete("insert", "insert +%dc" % len(m.group(0)))
    w.edit_separator()
    return "break"


def _text_undo(e):
    try:
        if _text_editable(e.widget):
            e.widget.edit_undo()
    except tk.TclError:
        pass                                    # nothing left to undo
    return "break"


def _text_redo(e):
    try:
        if _text_editable(e.widget):
            e.widget.edit_redo()
    except tk.TclError:
        pass
    return "break"


def _text_select_all(e):
    w = e.widget
    w.tag_add("sel", "1.0", "end -1c")
    w.mark_set("insert", "end -1c")
    return "break"


def _text_word_move(e, forward, select):
    w = e.widget
    if forward:
        m = _FWD.search(w.get("insert", "end -1c"))
        target = "insert +%dc" % len(m.group(0)) if m else "end -1c"
    else:
        m = _BACK.search(w.get("1.0", "insert"))
        target = "insert -%dc" % len(m.group(0)) if m else "1.0"
    target = w.index(target)
    if select:
        anchor = w.index("tk::anchor1") if "tk::anchor1" in w.mark_names() else None
        if not _text_has_sel(w) or anchor is None:
            w.mark_set("tk::anchor1", "insert")
            anchor = w.index("insert")
        w.tag_remove("sel", "1.0", "end")
        a, b = sorted((anchor, target), key=lambda i: tuple(map(int, i.split("."))))
        w.tag_add("sel", a, b)
    else:
        w.tag_remove("sel", "1.0", "end")
    w.mark_set("insert", target)
    w.see("insert")
    return "break"


def _typed(e):
    """A typing burst becomes one undo step: a separator at each word boundary."""
    if e.char and not e.char.isalnum():
        try:
            e.widget.edit_separator()
        except tk.TclError:
            pass


# ----------------------------------------------------------------- entry fields
_HISTORY = {}      # entry widget path -> {"undo": [...], "redo": [...], "last": value}


def _entry_state(w):
    h = _HISTORY.setdefault(str(w), {"undo": [], "redo": [], "last": w.get()})
    return h


def _entry_snapshot(e):
    """Remember the value before a change (called on every key press and paste)."""
    w = e.widget
    try:
        h = _entry_state(w)
        v = w.get()
        if not h["undo"] or h["undo"][-1] != v:
            h["undo"].append(v)
            del h["undo"][:-100]
            h["redo"].clear()
    except tk.TclError:
        pass


def _entry_set(w, value):
    w.delete(0, "end")
    w.insert(0, value)
    w.icursor("end")


def _entry_editable(w):
    try:
        return str(w.cget("state")) not in ("disabled", "readonly")
    except tk.TclError:
        return True


def _entry_undo(e):
    w = e.widget
    if not _entry_editable(w):
        return "break"
    h = _entry_state(w)
    cur = w.get()
    while h["undo"] and h["undo"][-1] == cur:
        h["undo"].pop()
    if h["undo"]:
        h["redo"].append(cur)
        _entry_set(w, h["undo"].pop())
    return "break"


def _entry_redo(e):
    w = e.widget
    if not _entry_editable(w):
        return "break"
    h = _entry_state(w)
    if h["redo"]:
        h["undo"].append(w.get())
        _entry_set(w, h["redo"].pop())
    return "break"


def _entry_word_back(e):
    w = e.widget
    if not _entry_editable(w):
        return "break"
    _entry_snapshot(e)
    if w.selection_present():
        w.delete("sel.first", "sel.last")
        return "break"
    i = w.index("insert")
    m = _BACK.search(w.get()[:i])
    if m:
        w.delete(i - len(m.group(0)), i)
    return "break"


def _entry_word_fwd(e):
    w = e.widget
    if not _entry_editable(w):
        return "break"
    _entry_snapshot(e)
    if w.selection_present():
        w.delete("sel.first", "sel.last")
        return "break"
    i = w.index("insert")
    m = _FWD.search(w.get()[i:])
    if m:
        w.delete(i, i + len(m.group(0)))
    return "break"


def _entry_select_all(e):
    e.widget.selection_range(0, "end")
    e.widget.icursor("end")
    return "break"


# ----------------------------------------------------------------- install
def install(root):
    """Add the shortcuts to every Text and entry field of this Tk application (also ones made later)."""
    for seq, fn in (("<Control-BackSpace>", _text_word_back), ("<Control-Delete>", _text_word_fwd),
                    ("<Control-z>", _text_undo), ("<Control-Z>", _text_redo), ("<Control-y>", _text_redo),
                    ("<Control-Shift-z>", _text_redo), ("<Control-a>", _text_select_all),
                    ("<Control-Left>", lambda e: _text_word_move(e, False, False)),
                    ("<Control-Right>", lambda e: _text_word_move(e, True, False)),
                    ("<Control-Shift-Left>", lambda e: _text_word_move(e, False, True)),
                    ("<Control-Shift-Right>", lambda e: _text_word_move(e, True, True)),
                    ("<KeyPress>", _typed)):
        root.bind_class("Text", seq, fn, add="+" if seq == "<KeyPress>" else None)
    for cls in ENTRY_CLASSES:
        root.bind_class(cls, "<KeyPress>", _entry_snapshot, add="+")
        root.bind_class(cls, "<<Paste>>", _entry_snapshot, add="+")
        root.bind_class(cls, "<<Cut>>", _entry_snapshot, add="+")
        for seq, fn in (("<Control-BackSpace>", _entry_word_back), ("<Control-Delete>", _entry_word_fwd),
                        ("<Control-z>", _entry_undo), ("<Control-Z>", _entry_redo), ("<Control-y>", _entry_redo),
                        ("<Control-Shift-z>", _entry_redo), ("<Control-a>", _entry_select_all)):
            root.bind_class(cls, seq, fn)


def make_undoable(text_widget):
    """Switch on a Text widget's undo history (Tk keeps none unless asked)."""
    text_widget.configure(undo=True, maxundo=-1, autoseparators=True)
    return text_widget
