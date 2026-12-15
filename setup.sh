#!/bin/sh
# Conjure setup for Linux (not tested yet): finds a Python 3.10 or newer with tkinter and venv, makes the program's own
# environment (venv) on top of it, then opens the setup window - the same window as on Windows.
# --no-window: only make the environment, do not open the setup window (used by the automatic Linux test)
cd "$(dirname "$0")" || exit 1
APP="$(pwd)"
NO_WINDOW=0
[ "$1" = "--no-window" ] && NO_WINDOW=1
VENV_PY="$APP/venv/bin/python"

# prints: usable(1/0) score why-not executable (the executable last: its path may have spaces). 3.10-3.13 come first (every library Conjure uses has been made for
# them for a long time); a newer one is used when it is all there is. _tkinter is checked, not only tkinter: some
# Pythons (Homebrew's python@3.x) have the tkinter package but not the part that talks to Tk.
probe='import sys, importlib.util as u
v = sys.version_info[:2]
why = ("Python %d.%d is too old" % v) if v < (3, 10) else "no tkinter" if u.find_spec("_tkinter") is None \
    else "no venv" if u.find_spec("venv") is None else ""
have = sum(u.find_spec(m) is not None for m in ("torch", "transformers", "faster_whisper", "av", "numpy", "PIL", "ddgs"))
print("%d %d %s %s" % (not why, have + (100 if v <= (3, 13) else 0), why.replace(" ", "_") or "-", sys.executable))'

usable() { [ -x "$1" ] && "$1" -I -c "$probe" 2>/dev/null | grep -q '^1 '; }

# Is this Python's Tk built with Xft (scalable fonts)? Without it Tk has only the X server's few bitmap fonts, and on a
# high-resolution screen the windows' text is microscopic. uv's Pythons are built that way. It needs a screen to tell.
xft_probe='import tkinter
r = tkinter.Tk()
try:
    print(r.tk.call("::tk::pkgconfig", "get", "fontsystem"))
except tkinter.TclError:
    import tkinter.font
    print("xft" if len(tkinter.font.families()) > 8 else "x11")
r.destroy()'
can_check_fonts() { [ -n "$DISPLAY" ]; }
has_xft() { can_check_fonts && timeout 20 "$1" -I -c "$xft_probe" 2>/dev/null | grep -q '^xft'; }

# Pythons on PATH, then the places uv and Homebrew keep theirs (atomic systems such as Fedora Silverblue, Bluefin and
# Bazzite cannot add tkinter to the system's Python, so a Homebrew or uv Python is the usual way there).
candidates() {
    for c in python3.13 python3.12 python3.11 python3.10 python3 python3.14 python3.15; do
        command -v "$c" 2>/dev/null
    done
    UV_DIR="${UV_PYTHON_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/python}"
    for v in 3.13 3.12 3.11 3.10 3.14; do
        for p in "$HOME/.local/bin/python$v" "$UV_DIR"/cpython-$v*/bin/python$v \
                 /home/linuxbrew/.linuxbrew/bin/python$v /home/linuxbrew/.linuxbrew/opt/python@$v/bin/python$v; do
            [ -x "$p" ] && echo "$p"
        done
    done
}

# sets best (the Python to use), best_have (how many of Conjure's libraries it has) and best_xft (1/0); a Python whose
# Tk has scalable fonts comes before every one that has not
find_python() {
    best=""; best_have=-1; best_xft=0; rejected=""
    # one candidate per line: a path may have spaces (a home folder named "jo doe")
    old_ifs=$IFS; IFS='
'
    for p in $(candidates | awk '!seen[$0]++'); do
        IFS=$old_ifs
        out="$("$p" -I -c "$probe" 2>/dev/null)" || { rejected="$rejected
  $p: does not run"; continue; }
        set -- $out
        [ "$1" = "1" ] || { rejected="$rejected
  $p: $(echo "$3" | tr _ ' ')"; continue; }
        x=0; has_xft "$p" && x=1
        score=$(($2 + 200 * x))
        if [ "$score" -gt "$best_have" ]; then best="$p"; best_have="$score"; best_xft=$x; fi
    done
    IFS=$old_ifs
    [ -n "$best" ] && best_have=$((best_have % 100))
}

# Homebrew's Python with tkinter has scalable fonts: offer it when the best Python found has none (or there is none)
offer_brew_python() {
    command -v brew >/dev/null 2>&1 && [ -t 0 ] || return 0
    echo
    if [ -z "$best" ]; then echo "No usable Python (3.10 or newer, with tkinter and venv) was found.$rejected"
    else echo "$best can open windows, but its Tk has no scalable fonts: the text would be tiny on a sharp screen."; fi
    printf "Install Homebrew's Python 3.13 with tkinter (brew install python-tk@3.13, no sudo)? [Y/n] "
    read -r yn || yn=n
    case "$yn" in [nN]*) ;; *) brew install python-tk@3.13 && find_python ;; esac
}

fonts_note() {
    [ "$best_xft" = 0 ] && can_check_fonts && echo "Note: $best has no scalable fonts, so the text may be tiny on a sharp" \
        "screen. For readable text: brew install python-tk@3.13 and run ./setup.sh again."
}

keep=0; rebuild=0
if [ -x "$VENV_PY" ] && usable "$VENV_PY"; then
    keep=1
    # made earlier on a Python without scalable fonts: offer to make it again on one that has them, if there is one now.
    # It works as it is, so it is only replaced when the user says yes (the libraries in it are installed again).
    if can_check_fonts && ! has_xft "$VENV_PY"; then
        find_python
        [ "$best_xft" = 1 ] || offer_brew_python
        if [ "$best_xft" = 1 ] && [ -t 0 ]; then
            echo
            echo "The program's environment uses a Python without scalable fonts (tiny text on a sharp screen)."
            printf "Make it again on %s? The libraries in it are installed again (the sound libraries are about 3 GB; the old environment is kept until the new one is made). [Y/n] " "$best"
            read -r yn || yn=n
            case "$yn" in [nN]*) ;; *) keep=0; rebuild=1 ;; esac
        elif [ "$best_xft" = 1 ]; then
            echo "Note: $best has scalable fonts; run ./setup.sh in a terminal to make the environment again on it."
        fi
    fi
fi
if [ "$keep" = 1 ]; then
    echo "The program's Python environment is already here: $APP/venv"
else
    [ "$rebuild" = 0 ] && [ -d "$APP/venv" ] && { echo "The venv folder is not usable - making it again."; rm -rf "$APP/venv"; }
    if [ -z "$best" ]; then
        echo "Looking for Python on this computer..."
        find_python
        { [ -z "$best" ] || { [ "$best_xft" = 0 ] && can_check_fonts; }; } && offer_brew_python
    fi
    # None usable, but uv is here: it can fetch a complete Python (tkinter included) into your home folder, no sudo.
    # Its Tk has no scalable fonts, so Homebrew's is offered first.
    if [ -z "$best" ] && command -v uv >/dev/null 2>&1 && [ -t 0 ]; then
        echo
        echo "No usable Python (3.10 or newer, with tkinter and venv) was found.$rejected"
        printf "Let uv download Python 3.12 into your home folder (about 40 MB, no sudo)? [Y/n] "
        read -r yn || yn=n
        case "$yn" in [nN]*) ;; *) uv python install 3.12 && find_python ;; esac
    fi
    if [ -z "$best" ]; then
        echo
        echo "No usable Python (3.10 or newer, with tkinter and venv) was found.$rejected"
        if [ -e /run/ostree-booted ]; then        # atomic Fedora (Silverblue, Bluefin, Bazzite...): /usr is read-only
            if command -v brew >/dev/null 2>&1; then echo "Install one with:  brew install python-tk@3.13"
            else echo "Install Homebrew (https://brew.sh), then:  brew install python-tk@3.13"; fi
        elif command -v apt-get >/dev/null 2>&1; then echo "Install it with:  sudo apt install python3 python3-tk python3-venv"
        elif command -v dnf >/dev/null 2>&1; then echo "Install it with:  sudo dnf install python3 python3-tkinter"
        elif command -v pacman >/dev/null 2>&1; then echo "Install it with:  sudo pacman -S python tk"
        elif command -v zypper >/dev/null 2>&1; then echo "Install it with:  sudo zypper install python3 python3-tk"
        else echo "Install Python 3.10 or newer with tkinter from your system's package manager."; fi
        echo "Then run ./setup.sh again."
        exit 1
    fi
    echo "Using $best ($best_have of 7 libraries already installed - those are used as they are)."
    fonts_note
    echo "Making the program's environment in $APP/venv ..."
    if [ "$rebuild" = 1 ]; then
        # the working environment moves aside and comes back if the new one cannot be made
        rm -rf "$APP/venv.old" && mv "$APP/venv" "$APP/venv.old" || { echo "Could not move the old environment aside - kept it."; rebuild=0; kept_old=1; }
    fi
    if [ "${kept_old:-0}" = 1 ]; then
        echo "Kept the environment you had: $APP/venv"
    elif "$best" -m venv --system-site-packages "$APP/venv"; then
        [ "$rebuild" = 1 ] && echo "The previous environment is in $APP/venv.old. Once Conjure works, delete it; to go back:" \
            "rm -rf venv && mv venv.old venv"
    elif [ "$rebuild" = 1 ]; then
        rm -rf "$APP/venv"; mv "$APP/venv.old" "$APP/venv"
        echo "Could not make the new environment with $best - kept the one you had."
    else
        echo "Could not make the venv folder with $best."; exit 1
    fi
fi
[ "$NO_WINDOW" = 1 ] && { echo "The environment is ready: $APP/venv"; exit 0; }
echo "Opening the setup window..."
exec "$VENV_PY" "$APP/setup_wizard.py"
