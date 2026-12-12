#!/bin/sh
# Opens Conjure (Linux, not tested yet). Runs the setup first if it has not been done.
cd "$(dirname "$0")" || exit 1
if [ ! -x venv/bin/python ] || [ ! -f comfy_judge_settings.py ]; then
    echo "First run: starting the setup..."
    exec ./setup.sh
fi
exec venv/bin/python comfy_judge_gui.py "$@"
