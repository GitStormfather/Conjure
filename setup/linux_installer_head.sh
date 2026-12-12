#!/bin/sh
# Conjure installer for Linux (not tested yet). Unpacks Conjure into a folder you choose, then starts its setup.
#   sh conjure-linux-install.sh                  asks for the folder (default ~/Conjure)
#   sh conjure-linux-install.sh --folder DIR     uses DIR
#   sh conjure-linux-install.sh --extract DIR    only unpacks into DIR
set -e
MODE=install; DEST=""
while [ $# -gt 0 ]; do
    case "$1" in
        --folder) DEST="$2"; shift 2 ;;
        --extract) DEST="$2"; MODE=extract; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done
echo "Conjure installer"
echo "================="
echo "Conjure's own files take under 5 MB. Its setup then finds what you already have (ComfyUI, LM Studio, Python,"
echo "AI models) and only downloads what is missing, asking first: from nothing, plan for 25-60 GB."
echo
if [ -z "$DEST" ]; then
    printf "Folder for Conjure [%s]: " "$HOME/Conjure"
    read -r DEST || true
    [ -n "$DEST" ] || DEST="$HOME/Conjure"
fi
case "$DEST" in "~"*) DEST="$HOME${DEST#\~}" ;; esac
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
FREE_KB=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
echo "Free space there: $((FREE_KB / 1024 / 1024)) GB"
LINE=$(awk '/^__CONJURE_ARCHIVE__$/ {print NR + 1; exit 0}' "$0")
tail -n +"$LINE" "$0" | tar -xz -C "$DEST"
chmod +x "$DEST"/*.sh 2>/dev/null || true
echo "Conjure is unpacked in $DEST"
[ "$MODE" = extract ] && exit 0
echo "Starting the setup..."
exec "$DEST/setup.sh"
__CONJURE_ARCHIVE__
