#!/bin/sh
# Conjure setup for Linux (not tested yet): finds a Python 3.10 or newer with tkinter and venv, makes the program's own
# environment (venv) on top of it, then opens the setup window - the same window as on Windows.
# --no-window: only make the environment, do not open the setup window (used by the automatic Linux test)
cd "$(dirname "$0")" || exit 1
APP="$(pwd)"
NO_WINDOW=0
[ "$1" = "--no-window" ] && NO_WINDOW=1
VENV_PY="$APP/venv/bin/python"

# prints: usable(1/0) score executable why-not. 3.10-3.13 come first (every library Conjure uses has been made for
# them for a long time); a newer one is used when it is all there is.
probe='import sys, importlib.util as u
v = sys.version_info[:2]
why = ("Python %d.%d is too old" % v) if v < (3, 10) else "no tkinter" if u.find_spec("tkinter") is None \
    else "no venv" if u.find_spec("venv") is None else ""
have = sum(u.find_spec(m) is not None for m in ("torch", "transformers", "faster_whisper", "av", "numpy", "PIL", "ddgs"))
print("%d %d %s %s" % (not why, have + (100 if v <= (3, 13) else 0), sys.executable, why.replace(" ", "_") or "-"))'

usable() { [ -x "$1" ] && "$1" -I -c "$probe" 2>/dev/null | grep -q '^1 '; }

if [ -x "$VENV_PY" ] && usable "$VENV_PY"; then
    echo "The program's Python environment is already here: $APP/venv"
else
    [ -d "$APP/venv" ] && { echo "The venv folder is not usable - making it again."; rm -rf "$APP/venv"; }
    echo "Looking for Python on this computer..."
    best=""; best_have=-1; rejected=""
    for c in python3.13 python3.12 python3.11 python3.10 python3 python3.14 python3.15; do
        p="$(command -v "$c" 2>/dev/null)" || continue
        out="$("$p" -I -c "$probe" 2>/dev/null)" || { rejected="$rejected
  $p: does not run"; continue; }
        set -- $out
        [ "$1" = "1" ] || { rejected="$rejected
  $p: $(echo "$4" | tr _ ' ')"; continue; }
        if [ "$2" -gt "$best_have" ]; then best="$3"; best_have="$2"; fi
    done
    [ -n "$best" ] && best_have=$((best_have % 100))
    if [ -z "$best" ]; then
        echo
        echo "No usable Python (3.10 or newer, with tkinter and venv) was found.$rejected"
        if command -v apt-get >/dev/null 2>&1; then echo "Install it with:  sudo apt install python3 python3-tk python3-venv"
        elif command -v dnf >/dev/null 2>&1; then echo "Install it with:  sudo dnf install python3 python3-tkinter"
        elif command -v pacman >/dev/null 2>&1; then echo "Install it with:  sudo pacman -S python tk"
        elif command -v zypper >/dev/null 2>&1; then echo "Install it with:  sudo zypper install python3 python3-tk"
        else echo "Install Python 3.10 or newer with tkinter from your system's package manager."; fi
        echo "Then run ./setup.sh again."
        exit 1
    fi
    echo "Using $best ($best_have of 7 libraries already installed - those are used as they are)."
    echo "Making the program's environment in $APP/venv ..."
    "$best" -m venv --system-site-packages "$APP/venv" || { echo "Could not make the venv folder with $best."; exit 1; }
fi
[ "$NO_WINDOW" = 1 ] && { echo "The environment is ready: $APP/venv"; exit 0; }
echo "Opening the setup window..."
exec "$VENV_PY" "$APP/setup_wizard.py"
