#!/bin/sh
# Conjure from the command line (Linux, not tested yet): the same options as Conjure_CLI.bat.
cd "$(dirname "$0")" || exit 1
if [ ! -x venv/bin/python ]; then echo "Run ./setup.sh first."; exit 1; fi
exec venv/bin/python comfy_judge_loop.py "$@"
