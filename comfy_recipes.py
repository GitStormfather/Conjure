#!/usr/bin/env python3
"""
comfy_recipes.py - the recipes Conjure learns for itself.

Conjure ships with no built-in workflows. The builder (comfy_agent.py) wires every graph from what ComfyUI reports,
ComfyUI's own example workflows and what it reads online. What works is kept here, in recipes.json, so the next
request for the same model and job starts from a graph that is known to work:

  - a run that reaches the pass score saves its graph as the recipe for that model and job
    ("edit a picture with qwen-image-edit-2511", "make an image with prefectPonyXL_v6");
  - every later run that starts from a recipe adds to its record (wins, losses, scores, what the judge kept missing);
  - Disagree on a result takes back the win of the recipe that made it;
  - a recipe that keeps missing is marked weak: the builder is told what it lacked and changes it, and a better graph
    that passes replaces it (the old version is kept in its history, with the reason it was retired);
  - how to wire a model nobody has a working graph for yet, as read online, is kept under "wiring" for that model
    until a run turns it into a real recipe.

Standard library only. The file is yours: delete an entry to forget it, or set "locked": true to keep it unchanged.
"""
import copy, json, os, re, time

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "recipes.json")


def picture_guides(g):
    """True when the loaded picture reaches the model's conditioning (a text encoder or reference node that reads the
    picture: an edit model), not only a sampler's starting latent (plain image-to-image). Followed through the graph's
    links by what each node's output is used as - a node whose output goes into a positive / negative / conditioning
    input makes conditioning - so it works for any node names."""
    users = {}
    for nid, n in g.items():
        for k, v in (n.get("inputs") or {}).items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                users.setdefault(str(v[0]), []).append((str(nid), k))
    makes_cond = {src for src, us in users.items() if any(k in ("positive", "negative", "conditioning") for _u, k in us)}
    sampler = lambda n: any(k in (n.get("inputs") or {}) for k in ("positive", "guider", "sigmas"))
    todo = [str(nid) for nid, n in g.items() if re.search(r"^LoadImage", n.get("class_type", ""))]
    seen = set(todo)
    while todo:
        for u, _k in users.get(todo.pop(), []):
            if u in seen:
                continue
            seen.add(u)
            if sampler(g[u]) or re.search(r"Save|Preview", g[u].get("class_type", "")):
                continue                    # the image-to-image start, or the end of the graph
            if u in makes_cond:
                return True
            todo.append(u)
    return False


FILE_RE = re.compile(r"\.(safetensors|ckpt|pt|pth|gguf|bin|sft)$", re.I)
KEEP_SCORES = 12
KEEP_HISTORY = 3


# ----------------------------------------------------------------- the file
def load(path=None):
    try:
        with open(path or FILE, encoding="utf-8") as f:
            book = json.load(f)
        if isinstance(book, dict):
            book.setdefault("recipes", {})
            book.setdefault("wiring", {})
            return book
    except (OSError, ValueError):
        pass
    return {"recipes": {}, "wiring": {}}


def save(book, path=None):
    path = path or FILE
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(book, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


# ----------------------------------------------------------------- what a graph is
def _links(n):
    return [v for v in (n.get("inputs") or {}).values() if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int)]


def main_model(g):
    """The base model file of a graph (its diffusion model / checkpoint), or "": the first file the builder counts as
    one (comfy_agent.main_models: a model loader of any node pack whose output reaches the sampling)."""
    import comfy_agent              # here: comfy_agent imports this module
    found = comfy_agent.main_models(g)
    return found[0] if found else ""


def task_of(g):
    """The job a graph does: 'edit a picture', 'image from a picture', 'image', 'video from a picture' or 'video'."""
    classes = [n.get("class_type", "") for n in g.values()]
    video = any(re.search(r"Video|VHS_|Animated|WebM|SaveWEBM|CreateVideo", c) for c in classes if re.search(r"Save|Combine|Create", c))
    used = {str(v[0]) for n in g.values() for v in _links(n)}
    picture = any(re.search(r"^LoadImage", n.get("class_type", "")) and str(nid) in used for nid, n in g.items())
    if video:
        return "video from a picture" if picture else "video"
    if picture and picture_guides(g):
        return "edit a picture"
    return "image from a picture" if picture else "image"


def key_of(g):
    m = main_model(g)
    return ("%s | %s" % (task_of(g), m)) if m else ""


def shape(g):
    """What the graph is made of, ignoring prompt text, seeds and node ids: two graphs with the same shape are the
    same recipe."""
    parts = []
    for n in in_use(g).values():
        ins = n.get("inputs") or {}
        files = sorted(str(v) for v in ins.values() if isinstance(v, str) and FILE_RE.search(v))
        parts.append(n.get("class_type", "") + ("(" + ",".join(files) + ")" if files else ""))
    return sorted(parts)


def settings_of(g):
    """The sampler settings of a graph (steps, cfg, sampler, scheduler, denoise, shift)."""
    out = {}
    for nid, n in g.items():
        for k, v in (n.get("inputs") or {}).items():
            if k in ("steps", "cfg", "sampler_name", "scheduler", "denoise", "shift", "guidance") and not isinstance(v, list):
                out["%s.%s" % (n.get("class_type"), k)] = v
    return out


OUTPUT_CLASS = re.compile(r"Save|VideoCombine|Output", re.I)


def in_use(g):
    """The graph without nodes that feed no saved output (ComfyUI never runs those, so their files do not matter)."""
    keep, stack = set(), [k for k, n in g.items() if OUTPUT_CLASS.search(n.get("class_type", ""))]
    if not stack:
        return g
    while stack:
        k = str(stack.pop())
        if k in keep or k not in g:
            continue
        keep.add(k)
        stack += [str(v[0]) for v in _links(g[k])]
    return {k: n for k, n in g.items() if k in keep}


def _clean(g):
    """A copy safe to keep: only the nodes that make the output, and not the user's own picture and prompt (the builder
    writes new ones each run)."""
    g = copy.deepcopy(in_use(g))
    for n in g.values():
        ins = n.get("inputs") or {}
        for k, v in list(ins.items()):
            if re.search(r"^LoadImage", n.get("class_type", "")) and k == "image" and isinstance(v, str):
                ins[k] = "your_picture.png"
            elif k in ("text", "prompt", "text_g", "text_l", "positive_prompt") and isinstance(v, str):
                ins[k] = "(prompt)"
            elif k in ("seed", "noise_seed") and isinstance(v, int):
                ins[k] = 0
    return g


# ----------------------------------------------------------------- health
def status(rec):
    """'good', 'new' (one win so far) or 'weak' (keeps missing, or the user disagreed with its results)."""
    wins, losses = rec.get("wins", 0), rec.get("losses", 0)
    recent = rec.get("results", [])[-4:]
    if rec.get("disagreed", 0) and rec.get("disagreed", 0) * 2 >= max(wins, 1):
        return "weak"
    if losses >= 2 and (wins == 0 or losses > wins * 2 or (len(recent) >= 3 and not any(recent))):
        return "weak"
    return "new" if wins <= 1 else "good"


def describe(rec):
    """One line for the builder: what the recipe is, how it has done, what it lacked."""
    sc = rec.get("scores") or []
    line = "%s with %s - %s: %d pass(es), %d miss(es)%s%s" % (
        rec["task"], rec["model"], status(rec).upper(), rec.get("wins", 0), rec.get("losses", 0),
        (", average score %.1f" % (sum(sc) / len(sc))) if sc else "",
        (", the user disagreed with %d result(s)" % rec["disagreed"]) if rec.get("disagreed") else "")
    # what you typed about a result, kept in older records, is not passed on: your marks are
    kept = [p for p in rec.get("problems") or [] if not str(p).startswith("the user says this was WRONG")]
    if kept:
        line += ". Kept missing: " + "; ".join(kept[-5:])
    return line


_QUOTED = re.compile(r'"([^"\n]{2,600})"|\u201c([^\u201d\n]{2,600})\u201d')
SAME_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["differences"], "properties": {
    "differences": {"type": "array", "items": {"type": "string", "maxLength": 200}}}}


def same_request(a, b, ask=None):
    """Whether two requests ask for the same thing. The same text (a saved note keeps only the start of a long one),
    or the same words in another order or with other punctuation, is the same. Different quoted words (what is said,
    a sign's text) or few words in common is not. Anything else - a few words changed, which can be a synonym or a
    different subject (cats for dogs, two for three) - is asked of the loaded model (ask: ask_schema), which lists
    what they ask for differently; without it, or with no answer, they are taken as different."""
    a, b = (" ".join(str(x or "").lower().split()) for x in (a, b))
    short, long_ = sorted((a, b), key=len)
    if not short:
        return False
    if short == long_ or (len(short) >= 20 and long_.startswith(short)):
        return True
    words = lambda t: re.findall(r"[^\W_]+", t)
    quotes = lambda t: [words(x or y) for x, y in _QUOTED.findall(t)]
    if quotes(a) != quotes(b):
        return False
    wa, wb = set(words(a)), set(words(b))
    if wa == wb:
        return True
    if len(wa & wb) < 0.5 * len(wa | wb) or not ask:
        return False
    r = ask("Two requests for a picture or video:\nA: %s\nB: %s\n\nList every difference in what they ask for: a "
            "subject, a number of them, a colour, size, place, action, style, or words to be said that one asks for "
            "and the other does not, or asks for differently. A difference only in wording (another word for the same "
            "thing, another word order) is not one. An empty list if they ask for the same thing. JSON "
            "{\"differences\": [...]}" % (a, b), SAME_SCHEMA, 0)
    return isinstance(r, dict) and isinstance(r.get("differences"), list) and not r["differences"]


def passed_request(task, models, goal, book=None, ask=None):
    """The models whose recipe for this job passed this same request in an earlier run (ask: see same_request)."""
    book = book or load()
    out = []
    for m in models:
        for r in ((book["recipes"].get("%s | %s" % (task, m)) or {}).get("runs") or []):
            if not r.get("passed") or r.get("disagreed"):    # a pass you scored below the mark is no pass
                continue
            try:
                with open(os.path.join(HERE, "runs", r["run"], "results.json"), encoding="utf-8") as fh:
                    asked = str(json.load(fh).get("prompt") or "")
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if same_request(asked, goal, ask):
                out.append(m)
                break
    return out


PASS_MARK = None          # the run's pass score (set by the run): a score of yours below it is a fail


def _task_of_run(d):
    """The job a run's results.json says it did (see task_of)."""
    picture = bool(d.get("start_image"))
    if str(d.get("media") or "").lower() == "video":
        return "video from a picture" if picture else "video"
    if picture:
        return "edit a picture" if d.get("edit") else "image from a picture"
    return "image"


def your_verdicts(task, goal, ask=None, runs_dir=None):
    """{model: {run: passed}} from the scores you gave results of this same request and job, in every run - one
    you stopped too, which never updates a recipe. A run passed for a model when you scored one of its results at
    or above the pass mark, and failed when you scored some and none reached it."""
    out = {}
    if PASS_MARK is None:
        return out
    runs_dir = runs_dir or os.path.join(HERE, "runs")
    try:
        names = sorted(os.listdir(runs_dir))
    except OSError:
        return out
    for run in names:
        try:
            with open(os.path.join(runs_dir, run, "results.json"), encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        scored = []
        for c in d.get("candidates") or []:
            try:
                scored.append((c, float(c["user_score"])))
            except (KeyError, TypeError, ValueError):
                pass
        if not scored or _task_of_run(d) != task or not same_request(str(d.get("prompt") or ""), goal, ask):
            continue
        for c, ys in scored:
            try:
                with open(os.path.join(runs_dir, run, str(c.get("graph") or "")), encoding="utf-8") as fh:
                    m = os.path.basename(str(main_model(json.load(fh)) or "").replace("\\", "/"))
            except (OSError, ValueError, AttributeError):
                continue
            if m:
                got = out.setdefault(m, {})
                got[run] = got.get(run, False) or ys >= PASS_MARK
    return out


def failed_request(task, models, goal, book=None, ask=None):
    """{model: how many earlier runs of this same request it failed}, for the models that never passed it: another
    model should get its turn first. A pass you scored below the mark is a fail, and so is a run you stopped where
    you scored its results below the mark (your_verdicts); a result you scored at the mark is a pass."""
    book = book or load()
    try:
        yours = your_verdicts(task, goal, ask)
    except Exception:
        yours = {}
    out = {}
    for m in models:
        verdict = {}                                   # run: passed
        for r in ((book["recipes"].get("%s | %s" % (task, m)) or {}).get("runs") or []):
            try:
                with open(os.path.join(HERE, "runs", r["run"], "results.json"), encoding="utf-8") as fh:
                    asked = str(json.load(fh).get("prompt") or "")
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if same_request(asked, goal, ask):
                verdict[r["run"]] = verdict.get(r["run"], False) or bool(r.get("passed") and not r.get("disagreed"))
        verdict.update(yours.get(os.path.basename(m.replace("\\", "/")), {}))   # your own scores decide a run
        fails = [run for run, ok in verdict.items() if not ok]
        if fails and not any(verdict.values()):
            out[m] = len(fails)
    return out


def never_missed(task, models, book=None):
    """The models whose recipe for this job passed here and never missed (a pass you scored below the mark, or
    disagreed with, is a miss), most passes first: the builder is pointed at one of them before an untried model."""
    book = book or load()
    out = []
    for m in models:
        rec = book["recipes"].get("%s | %s" % (task, m)) or {}
        runs = rec.get("runs") or []
        passes = sum(1 for r in runs if r.get("passed") and not r.get("disagreed"))
        if passes and passes == len(runs) and not rec.get("losses"):
            out.append((passes, m))
    return [m for _n, m in sorted(out, key=lambda t: -t[0])]


def track_records(task, models, book=None):
    """{model: how its recipe for this job has done on this PC, with the requests it passed}, for the models that
    have one: the builder weighs a model that already passed a similar request above one never tried."""
    book = book or load()
    out = {}
    for m in models:
        rec = (book["recipes"].get("%s | %s" % (task, m)) or {})
        if not rec.get("wins") and not rec.get("losses"):
            continue
        passed = []
        for r in rec.get("runs") or []:
            try:
                with open(os.path.join(HERE, "runs", r["run"], "results.json"), encoding="utf-8") as fh:
                    asked = str(json.load(fh).get("prompt") or "")
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if r.get("passed") and not r.get("disagreed") and asked and asked not in passed:
                passed.append(asked)
        out[m] = "%d pass(es), %d miss(es)%s" % (rec.get("wins", 0), rec.get("losses", 0), (
            "; passed: " + " | ".join('"%s"' % p[:140] for p in passed[-3:])) if passed else "")
    return out


def examples(book=None):
    """{name: graph} of the recipes, healthy ones first, for the builder to start from."""
    book = book or load()
    out = {}
    order = {"good": 0, "new": 1, "weak": 2}
    for k, rec in sorted(book["recipes"].items(), key=lambda kv: (order.get(status(kv[1]), 3), -kv[1].get("wins", 0))):
        if rec.get("graph"):
            out["learned: %s (%s)" % (k, status(rec))] = copy.deepcopy(in_use(rec["graph"]))
    return out


def recipe_for(g, book=None):
    """(key, record) of the recipe a graph was started from (same model and job), or (None, None)."""
    book = book or load()
    k = key_of(g)
    return (k, book["recipes"][k]) if k in book["recipes"] else (None, None)


def advice(book, model):
    """What the builder should know about this model's recipes and wiring notes, or ""."""
    lines = []
    for k, rec in book["recipes"].items():
        if rec.get("model") == model:
            line = "LEARNED RECIPE " + describe(rec)
            if status(rec) == "weak":
                line += (". This recipe is NOT good enough: do not copy it unchanged. Change what causes those misses "
                         "(another sampler setting, an added stage, a LoRA, or a different model) and keep the rest.")
            lines.append(line)
    w = book["wiring"].get(model)
    if w and w.get("notes"):
        lines.append("HOW THIS MODEL IS WIRED (read online%s; not yet proven here): %s" % (
            (" from " + ", ".join(w.get("sources", [])[:2])) if w.get("sources") else "", w["notes"]))
    return "\n".join(lines)


# ----------------------------------------------------------------- learning
def record_run(graph, best_score, passed, run_dir, problems=(), log=print, path=None):
    """After a run: credit or debit the recipe of this model and job; save a passing graph as the recipe, or as its
    new version when the old one was weak or this graph is better. Returns a short note, or ""."""
    if not graph:
        return ""
    k = key_of(graph)
    if not k:
        return ""
    book = load(path)
    rec = book["recipes"].get(k)
    run = os.path.basename(os.path.normpath(run_dir or ""))
    problems = [str(p)[:120] for p in problems or [] if str(p).strip()][:4]
    if rec and rec.get("locked"):
        return ""
    note = ""
    same = rec is not None and shape(rec.get("graph") or {}) == shape(graph)
    if rec is not None and not passed and not same:
        return ""        # a different workflow failed: that says nothing against this recipe
    if rec is None:
        if not passed:
            return ""
        rec = {"task": task_of(graph), "model": main_model(graph), "version": 1, "source": "run",
               "graph": _clean(graph), "settings": settings_of(graph), "wins": 0, "losses": 0, "disagreed": 0,
               "scores": [], "results": [], "problems": [], "runs": [], "history": [], "made": time.strftime("%Y-%m-%d")}
        book["recipes"][k] = rec
        note = "saved this workflow as the recipe for %s (it passed)" % k
    elif passed and (not same or settings_of(graph) != rec.get("settings")):
        old_avg = (sum(rec["scores"]) / len(rec["scores"])) if rec.get("scores") else 0
        if status(rec) == "weak" or best_score > old_avg:
            why = ("it was weak (%s)" % describe(rec)) if status(rec) == "weak" else \
                  ("a changed workflow scored %.1f, above its average %.1f" % (best_score, old_avg))
            rec["history"] = (rec.get("history") or [])[-(KEEP_HISTORY - 1):] + [{
                "version": rec.get("version", 1), "graph": rec.get("graph"), "settings": rec.get("settings"),
                "wins": rec.get("wins", 0), "losses": rec.get("losses", 0), "retired": time.strftime("%Y-%m-%d"),
                "because": why}]
            rec.update(version=rec.get("version", 1) + 1, graph=_clean(graph), settings=settings_of(graph),
                       wins=0, losses=0, disagreed=0, scores=[], results=[], problems=[])
            note = "recipe %s revised to version %d: %s" % (k, rec["version"], why)
    if passed:
        rec["wins"] = rec.get("wins", 0) + 1
    else:
        rec["losses"] = rec.get("losses", 0) + 1
        rec["problems"] = (rec.get("problems") or []) + [p for p in problems if p not in (rec.get("problems") or [])]
        rec["problems"] = rec["problems"][-8:]
    rec["scores"] = ((rec.get("scores") or []) + [round(float(best_score or 0), 1)])[-KEEP_SCORES:]
    rec["results"] = ((rec.get("results") or []) + [bool(passed)])[-KEEP_SCORES:]
    rec["runs"] = ((rec.get("runs") or []) + [{"run": run, "passed": bool(passed), "score": best_score}])[-KEEP_SCORES:]
    rec["used"] = time.strftime("%Y-%m-%d")
    if not note and not passed and status(rec) == "weak":
        note = "recipe %s is now marked weak: %s" % (k, describe(rec))
    if rec.get("model") in book["wiring"] and passed:
        book["wiring"][rec["model"]]["proven"] = True
    save(book, path)
    if note and log:
        log("  " + note)
    return note


def disagree(run_dir, path=None):
    """The user disagreed with a result of this run: the recipe credited by it loses that win."""
    run = os.path.basename(os.path.normpath(run_dir or ""))
    book = load(path)
    changed = False
    for rec in book["recipes"].values():
        for r in rec.get("runs") or []:
            if r.get("run") == run and r.get("passed") and not r.get("disagreed"):
                r["disagreed"] = True
                rec["disagreed"] = rec.get("disagreed", 0) + 1
                rec["wins"] = max(0, rec.get("wins", 0) - 1)
                rec["losses"] = rec.get("losses", 0) + 1
                changed = True
    if changed:
        save(book, path)
    return changed


def undisagree(run_dir, path=None):
    """The user removed their correction: give the win back."""
    run = os.path.basename(os.path.normpath(run_dir or ""))
    book = load(path)
    changed = False
    for rec in book["recipes"].values():
        for r in rec.get("runs") or []:
            if r.get("run") == run and r.get("disagreed"):
                r["disagreed"] = False
                rec["disagreed"] = max(0, rec.get("disagreed", 0) - 1)
                rec["wins"] = rec.get("wins", 0) + 1
                rec["losses"] = max(0, rec.get("losses", 0) - 1)
                changed = True
    if changed:
        save(book, path)
    return changed


def remember_wiring(model, notes, sources=(), path=None):
    book = load(path)
    book["wiring"][model] = {"notes": str(notes)[:1500], "sources": list(sources)[:4],
                             "found": time.strftime("%Y-%m-%d"), "proven": False}
    save(book, path)


def wiring(model, path=None):
    return (load(path)["wiring"].get(model) or {}).get("notes", "")


# ----------------------------------------------------------------- how long each model takes on this PC
KEEP_TIMES = 8


def note_time(model, task, seconds, path=None):
    """Remember how many seconds one output of this model took for this task on this PC (the last few runs)."""
    if not model or not seconds or seconds <= 0:
        return
    book = load(path)
    t = book.setdefault("timings", {}).setdefault(task, {}).setdefault(model, [])
    t.append(round(float(seconds), 1))
    del t[:-KEEP_TIMES]
    save(book, path)


def timings(task, book=None):
    """{model: typical seconds per output} measured on this PC for a task (median of the last runs)."""
    book = book or load()
    out = {}
    for model, t in ((book.get("timings") or {}).get(task) or {}).items():
        if t:
            s = sorted(t)
            out[model] = s[len(s) // 2]
    return out


def proven(task, book=None):
    """Models with a recipe for this task that has passed and is not weak (the user did not disagree with it)."""
    book = book or load()
    return {r.get("model") for r in book.get("recipes", {}).values()
            if r.get("task") == task and r.get("wins", 0) >= 1 and status(r) != "weak" and r.get("model")}


# ----------------------------------------------------------------- speed LoRAs that cost too much quality
def forget_outcomes(name, unreliable, path=None):
    """Once (remembered under name): for each recipe where unreliable(recipe) is true, forget how its results did
    (passes, misses, scores, what kept missing, the user's disagreements) and keep its graph, so it is judged afresh.
    Returns the keys of the recipes reset."""
    book = load(path)
    done = book.setdefault("forgotten", {})
    if name in done:
        return []
    reset = []
    for key, rec in (book.get("recipes") or {}).items():
        if unreliable(rec):
            rec.update(wins=0, losses=0, disagreed=0, scores=[], results=[], problems=[], runs=[])
            reset.append(key)
    done[name] = {"when": time.strftime("%Y-%m-%d"), "reset": reset}
    save(book, path)
    return reset


def forget_lora_tests(name, unreliable, path=None):
    """Once (remembered under name): drop the LoRA test verdicts (bad_speed_loras, good_loras) for which
    unreliable(model, lora, entry) is true, so those LoRAs are tested again. Returns how many were dropped."""
    book = load(path)
    done = book.setdefault("forgotten", {})
    if name in done:
        return 0
    n = 0
    for key in ("bad_speed_loras", "good_loras"):
        for model, loras in list((book.get(key) or {}).items()):
            for lora in [l for l, e in (loras or {}).items() if unreliable(model, l, e or {})]:
                del loras[lora]
                n += 1
            if not loras:
                book[key].pop(model, None)
    done[name] = {"when": time.strftime("%Y-%m-%d"), "dropped": n}
    save(book, path)
    return n


def bad_speed_lora(model, lora, quality, path=None):
    """Remember that this LoRA (a speed LoRA or any other) made this model's pictures clearly worse."""
    book = load(path)
    book.setdefault("bad_speed_loras", {}).setdefault(model, {})[lora] = {
        "quality": round(float(quality), 1), "when": time.strftime("%Y-%m-%d")}
    save(book, path)


def bad_speed_loras(model, path=None):
    """{lora: {quality, when}} of LoRAs (speed or not) that lowered this model's picture quality before."""
    return dict((load(path).get("bad_speed_loras") or {}).get(model) or {})


def good_lora(model, lora, path=None):
    """Remember that taking this LoRA out of this model's graph made the same seed worse: it helps."""
    book = load(path)
    book.setdefault("good_loras", {}).setdefault(model, {})[lora] = {"when": time.strftime("%Y-%m-%d")}
    (book.get("bad_speed_loras") or {}).get(model, {}).pop(lora, None)
    save(book, path)


def lora_tested(model, lora, path=None):
    """True when a same-seed test already showed whether this LoRA helps or harms this model."""
    book = load(path)
    return lora in ((book.get("good_loras") or {}).get(model) or {}) or lora in ((book.get("bad_speed_loras") or {}).get(model) or {})
